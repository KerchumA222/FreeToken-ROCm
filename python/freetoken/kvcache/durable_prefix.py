"""Opt-in disk storage for text-only QSA prefixes: registered ones (``seeds.json``) and, under
``FT_DURABLE_PREFIX_LEARN``, ones learned from traffic (``learned.json``).

Learning: a long prompt that matches no prefix is kept for comparison. When a later prompt from a different
conversation shares at least ``FT_DURABLE_PREFIX_LEARN_MIN`` leading tokens with it (a harness's system prompt and
tools), that page-aligned prefix is registered and saved by an internal one-token request once the server is idle.
A registered prefix whose file is missing (a new fingerprint, an eviction) is saved the same way on its next match.
The disk quota evicts the least recently used snapshots; learned prefixes never expire by age unless
``FT_DURABLE_PREFIX_LEARN_TTL_DAYS`` is set."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import fields
from pathlib import Path
import re
import struct
import tempfile
import time
from collections import deque

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from freetoken.kvcache.qsa_pool import QSAKVCache
from freetoken.utils import init_logger

logger = init_logger(__name__)


def token_digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def _checksum(tensors):
    digest = hashlib.sha256()
    for name in sorted(tensors):
        digest.update(name.encode())
        digest.update(memoryview(tensors[name].view(torch.uint8).numpy()))
    return digest.hexdigest()


def _checkpoint_files(path):
    path = Path(path).resolve(strict=True)
    if path.suffix != ".gguf":
        raise ValueError("durable prefixes require local GGUF checkpoints")
    match = re.fullmatch(r"(.*)-\d{5}-of-(\d{5})\.gguf", path.name)
    if match:
        stem, total = match.groups()
        files = [path.with_name(f"{stem}-{i:05d}-of-{total}.gguf") for i in range(1, int(total) + 1)]
    else:
        files = [path]
    return [(str(p), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for p in files for s in [p.stat()]]


def open_durable_prefixes(engine, cache, config):
    path = os.getenv("FT_DURABLE_PREFIX_DIR")
    if not path:
        return None
    from freetoken.engine.config import in_tree_mtp

    if (not cache.is_hybrid or not isinstance(engine.kv_cache, QSAKVCache) or config.use_dummy_weight
            or config.tp_info.size != 1 or engine.spec is not None
            or config.speculative_algorithm not in (None, "mtp")
            or (in_tree_mtp(config) and
                (engine.mtp is None or config.speculative_draft_device == "cpu"))):
        raise ValueError("durable prefixes require single-GPU hybrid QSA serving with optional GPU MTP")
    root = Path(path)
    revision = os.getenv("FT_DURABLE_PREFIX_REVISION")
    if not revision:
        raise ValueError("set FT_DURABLE_PREFIX_REVISION for this model and prefill build")
    checkpoints = _checkpoint_files(config.model_path)
    if engine.mtp is not None:
        checkpoints.extend(_checkpoint_files(engine.mtp.source.path))
    # This also fingerprints opt-in prefill paths and routing/quantization settings.
    env = sorted((k, v) for k, v in os.environ.items()
                 if k.startswith(("FT_", "FREETOKEN_"))
                 and not k.startswith(("FT_DURABLE_PREFIX_", "FT_ROUTE_BIAS", "FT_ROUTE_SKIP")))
    props = torch.cuda.get_device_properties(engine.device)
    hardware = (props.name, getattr(props, "gcnArchName", None), torch.__version__, torch.version.hip, torch.version.cuda)
    from freetoken.scheduler.config import SchedulerConfig

    # Auto-budgeting adjusts these capacities from free VRAM on each launch. Restores allocate new locations.
    settings = [(f.name, getattr(config, f.name)) for f in fields(SchedulerConfig)
                if not f.name.startswith("_") and f.name not in ("num_page_override", "moe_cache_size")]
    # a multimodal server stores M-RoPE positions with every page (an extra tensor a text-only store lacks): its own store;
    # text-only keys stay as they were
    mrope = ("mrope",) if getattr(engine.kv_cache, "_rope_positions", None) is not None else ()
    key = hashlib.sha256(repr((2, revision, checkpoints, settings, env, hardware,
                              cache.radix_lookahead) + mrope).encode()).hexdigest()
    plan = getattr(getattr(config.model_config, "qwen4_args", None), "loop", None)
    virtual = tuple(range(plan.base, plan.base + plan.num_virtual)) if plan is not None else ()
    learn = os.getenv("FT_DURABLE_PREFIX_LEARN", "0") != "0"
    return DurablePrefixes(root, key, cache, engine.kv_cache, int(os.getenv("FT_DURABLE_PREFIX_MAX_BYTES", str(4 << 30))),
                           virtual_ids=virtual,
                           learn_min=int(os.getenv("FT_DURABLE_PREFIX_LEARN_MIN", "8192")) if learn else 0,
                           learn_max=int(os.getenv("FT_DURABLE_PREFIX_LEARN_MAX", "16")),
                           learn_ttl_days=float(os.getenv("FT_DURABLE_PREFIX_LEARN_TTL_DAYS", "0")))


# A longer prompt holding all but this many tokens of a remembered one continues its conversation (the chat template
# re-renders the previous turn's last few tokens), so it teaches nothing about a harness prefix. Two first turns of
# one harness are the same length or close to it and part at the working directory or the user's message.
SAME_CONVERSATION_SLACK = 16
RECENT_MISSES = 8
TOUCH_INTERVAL = 60.0


class DurablePrefixes:
    def __init__(self, root, fingerprint, cache, kv_pool, max_bytes, virtual_ids=(), learn_min=0, learn_max=16,
                 learn_ttl_days=0.0, same_conversation_slack=SAME_CONVERSATION_SLACK):
        self.root = Path(root)
        # a looped model's cache-only layer ids (LoopPlan); seeds are one-pass requests and never write them
        self.virtual_ids = tuple(virtual_ids)
        self.directory = self.root / fingerprint
        self.cache, self.kv_pool = cache, kv_pool
        self.max_bytes = max_bytes
        if max_bytes <= 0:
            raise ValueError("FT_DURABLE_PREFIX_MAX_BYTES must be positive")
        self.learn_min, self.learn_max, self.learn_ttl = learn_min, learn_max, learn_ttl_days * 86400
        self.slack = same_conversation_slack
        if learn_min and learn_min < cache.page_size + 1:
            raise ValueError("FT_DURABLE_PREFIX_LEARN_MIN must exceed one page")
        self.learned_path = self.root / "learned.json"
        self.seeds, self.namespaces = {}, {}
        self.lengths = []
        seeds_path = self.root / "seeds.json"
        declarations = json.loads(seeds_path.read_text()) if seeds_path.exists() or not learn_min else []
        for entry in declarations:
            self._check(entry)
        self.learned = {}
        if learn_min:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self._writer_lock():
                self.learned = self._prune_learned(self._read_learned())
                self._write_learned()
        for entry in [*declarations, *self.learned.values()]:
            self._register(entry["tokens"], entry["sha256"])
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.failed = set()
        self.recent = deque(maxlen=RECENT_MISSES)  # long prompts that matched nothing, CPU id tensors
        self.pending = deque()  # (digest, ids) prefixes to save by an internal request
        self.queued = set()  # digests queued this run, so a failing or evicted save is not retried in a loop
        self.touched = {}

    def _check(self, entry):
        tokens, digest = entry["tokens"], entry["sha256"]
        if (type(tokens) is not int or tokens < self.cache.page_size + 1 or (tokens - 1) % self.cache.page_size
                or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise ValueError("invalid durable prefix registration")

    def _register(self, tokens, digest):
        if tokens not in self.seeds:
            self.seeds[tokens] = set()
            self.lengths = sorted(self.seeds, reverse=True)
        self.seeds[tokens].add(digest)
        # appended, never renumbered: live radix branches keep their namespace
        self.namespaces.setdefault(digest, -(len(self.namespaces) + 1))

    def _writer_lock(self):
        return _Lock(self.root / ".writer.lock")

    def _read_learned(self):
        try:
            entries = json.loads(self.learned_path.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable %s: %s", self.learned_path, exc)
            return {}
        learned = {}
        for entry in entries:
            try:
                self._check(entry)
            except (KeyError, TypeError, ValueError):
                continue
            learned[entry["sha256"]] = entry
        return learned

    def _write_learned(self):
        with tempfile.NamedTemporaryFile("w", dir=self.root, delete=False) as tmp:
            json.dump(sorted(self.learned.values(), key=lambda e: e["created"]), tmp, indent=1)
            tmp.write("\n")
        os.replace(tmp.name, self.learned_path)

    def _last_used(self, entry):
        """When a learned prefix was created or last restored (its snapshots' mtimes, any fingerprint)."""
        files = self.root.glob(f"*/{entry['sha256']}.safetensors")
        return max([entry.get("created", 0), *(f.stat().st_mtime for f in files)])

    def _prune_learned(self, learned):
        """Under FT_DURABLE_PREFIX_LEARN_TTL_DAYS (default 0: never), drop learned prefixes unused for that long, with
        their snapshots. Without it, learned prefixes leave only by the count cap (least recently used first) or as
        snapshot files through the disk quota's LRU eviction."""
        if self.learn_ttl <= 0:
            return learned
        now = time.time()
        kept = {}
        for digest, entry in learned.items():
            files = list(self.root.glob(f"*/{digest}.safetensors"))
            if now - self._last_used(entry) <= self.learn_ttl:
                kept[digest] = entry
                continue
            for f in files:
                f.unlink(missing_ok=True)
            logger.info("Dropped learned durable prefix %s (%d tokens): unused", digest[:12], entry["tokens"])
        return kept

    def _touch(self, path):
        now = time.monotonic()
        if now - self.touched.get(path, -TOUCH_INTERVAL) < TOUCH_INTERVAL:
            return
        self.touched[path] = now
        try:
            os.utime(path)
        except OSError:
            pass

    def _queue(self, digest, ids):
        if digest in self.queued:
            return
        self.queued.add(digest)
        self.pending.append((digest, ids.clone()))

    def take_pending(self):
        """The next prefix to save, as input ids for a one-token request, or None."""
        while self.pending:
            digest, ids = self.pending.popleft()
            path = self.directory / (digest + ".safetensors")
            if not path.exists() and path not in self.failed and digest in self.namespaces:
                logger.info("Saving durable prefix with %d tokens in the background", len(ids) - 1)
                return ids
        return None

    def _observe(self, ids):
        """Remember a long prompt that matched no prefix; learn the prefix it shares with another conversation."""
        n = len(ids)
        if not self.learn_min or n < self.learn_min:
            return
        for i, old in enumerate(self.recent):
            m = min(len(old), n)
            diff = (old[:m] != ids[:m]).nonzero()
            common = m if diff.numel() == 0 else int(diff[0])
            if common == n or (n > len(old) and common >= len(old) - self.slack):
                del self.recent[i]  # the same conversation, later (or retried): keep the newest
                break
            if common < self.learn_min:
                continue
            tokens = (common - 1) // self.cache.page_size * self.cache.page_size + 1
            if tokens < self.learn_min:
                continue
            self._learn(ids[:tokens])
            break
        self.recent.append(ids.clone())

    def _learn(self, prefix):
        tokens, digest = len(prefix), token_digest(prefix.tolist())
        if digest in self.seeds.get(tokens, ()):
            return
        try:
            with self._writer_lock():
                learned = self._read_learned()  # another server may share the directory
                learned[digest] = dict(tokens=tokens, sha256=digest, created=time.time())
                if len(learned) > self.learn_max:
                    others = [e for e in learned.values() if e["sha256"] != digest]  # never the new one
                    for old in sorted(others, key=self._last_used)[:len(learned) - self.learn_max]:
                        del learned[old["sha256"]]
                self.learned = learned
                self._write_learned()
        except OSError as exc:
            logger.warning("Could not record learned durable prefix: %s", exc)
            return
        self._register(tokens, digest)
        logger.info("Learned durable prefix %s with %d tokens", digest[:12], tokens - 1)
        self._queue(digest, prefix)

    def _evict(self, needed, keep):
        """Delete least recently used snapshots (every fingerprint) until ``needed`` more bytes fit; returns bytes used."""
        files = []
        for f in self.root.glob("*/*.safetensors"):
            try:
                st = f.stat()
            except FileNotFoundError:
                continue
            files.append((st.st_mtime, st.st_size, f))
        used = sum(size for _, size, _ in files)
        # registrations stay: an evicted prefix is saved again on its next match (learned ones leave by the count cap, or a TTL if one is set)
        for _, size, f in sorted(files, key=lambda x: x[0]):
            if used + needed <= self.max_bytes:
                break
            if f == keep:
                continue
            f.unlink(missing_ok=True)
            used -= size
            logger.info("Evicted durable prefix %s (%s, %.0f MiB)", f.stem[:12], f.parent.name[:12], size / 2**20)
        return used

    def _page_buffers(self):
        # Resolve on use because rebuild replaces storage in place.
        pool = self.kv_pool
        buffers = {name: tensor for name, tensor in (
            ("k", pool._k_buffer), ("v", pool._v_buffer), ("k_scale", pool._k_scale),
            ("v_scale", pool._v_scale), ("v_zero", pool._v_zero)) if tensor is not None}
        groups = self.cache.page_size // pool.index_ratio
        index = pool._cmp_k_buffer[:, :pool.cmp_scratch_base]
        buffers["qsa_index"] = index.unflatten(1, (-1, groups))
        if pool._rope_positions is not None:
            # The page transfer uses dimension 1 for every buffer.
            buffers["rope_positions"] = pool._rope_positions.view(1, -1, self.cache.page_size, 3)
        return buffers

    def _state_buffers(self):
        pool = self.cache.linear_state_pool
        return {"conv": pool.conv_states, "recurrent": pool.recurrent_states,
                **{"slot." + name: tensor for name, tensor in pool.slot_states.items()}}

    def _match(self, ids, tokens):
        digest = token_digest(ids[:tokens].tolist())
        if digest in self.seeds[tokens]:
            return self.directory / (digest + ".safetensors")
        return None

    def save_seed(self, req):
        tokens = req.prompt_len
        if not req.durable_seed or req.aborted or req.mm_items:
            return False
        path = self._match(req.input_ids, tokens)
        if path is None or path in self.failed:
            return False
        if path.exists():
            return True
        if req.mamba_last_track_seqlen != tokens - 1 or req.mamba_ping_pong is None:
            logger.warning("Durable prefix seed did not produce a snapshot at %d tokens", tokens - 1)
            return False
        # Export the request's own pages before any radix insertion can deduplicate them.
        indices = self.cache.page_table[req.table_idx, :tokens - 1]
        pages = indices[::self.cache.page_size].long() // self.cache.page_size
        slot = req.mamba_ping_pong[1 - req.mamba_next_track_idx]
        page, state = self._page_buffers(), self._state_buffers()
        size = sum(t.nbytes // t.shape[1] for t in page.values()) * len(pages)
        size += sum(t.nbytes // t.shape[1] for t in state.values()) + 65536
        temp_path = None
        try:
            with self._writer_lock():
                if path.exists():
                    return True
                used = self._evict(size, keep=path)
                if used + size > self.max_bytes:
                    logger.warning("Durable prefix disk quota reached")
                    return False
                if getattr(self.kv_pool, "tier", None) is not None and torch.cuda.is_available():
                    torch.cuda.synchronize()  # the host-RAM K/V tier's write-through copies must land before the host pages are read
                payload = {"page." + name: t.index_select(1, pages.to(t.device)).cpu().contiguous() for name, t in page.items()}
                payload.update({"state." + name: t[:, slot].cpu().contiguous() for name, t in state.items()})
                self._clear_virtual(payload)
                with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                    temp_path = Path(tmp.name)
                save_file(payload, temp_path, metadata={"key": path.stem, "checksum": _checksum(payload)})
                if used + temp_path.stat().st_size > self.max_bytes:
                    logger.warning("Durable prefix disk quota reached")
                    return False
                with temp_path.open("rb") as f:
                    os.fsync(f.fileno())
                os.replace(temp_path, path)
                fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            logger.info("Saved durable prefix with %d tokens", tokens - 1)
            return True
        except (OSError, RuntimeError, ValueError, SafetensorError) as exc:
            logger.warning("Could not save durable prefix: %s", exc)
            self.failed.add(path)
            return False
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def _clear_virtual(self, payload):
        """Zero the loop passes' rows: a seed runs one pass, so its recycled pages and snapshot slot may still hold an
        earlier looped request's rows there, which must not end up in the file."""
        if not self.virtual_ids:
            return
        layer_map = self.kv_pool._layer_map
        if layer_map is None:
            kv_rows = list(self.virtual_ids)
        else:
            kv_rows = [layer_map[i] for i in self.virtual_ids if i < len(layer_map) and layer_map[i] >= 0]
        pool = self.cache.linear_state_pool
        state_rows = [pool.local_index(i) for i in self.virtual_ids if pool.is_linear_layer(i)]
        for name, tensor in payload.items():
            if name == "page.rope_positions" or name.startswith("state.slot."):
                continue  # not per layer
            rows = state_rows if name.startswith("state.") else kv_rows
            if rows:
                assert max(rows) < tensor.shape[0], (name, max(rows), tensor.shape)
                tensor[rows] = 0

    def match(self, req, limit):
        """Resolve exact seed admission or a hit in the registered prefix's own radix branch."""
        ids = req.input_ids
        req.durable_seed, req.durable_namespace = False, None
        for tokens in self.lengths:
            if tokens > len(ids) or tokens - 1 > limit:
                continue
            path = self._match(ids, tokens)
            if path is None or path in self.failed:
                continue
            namespace = self.namespaces[path.stem]
            if not path.is_file():
                if tokens == len(ids) and req.output_len == 1:
                    req.durable_seed, req.durable_namespace = True, namespace
                    return self.cache.prefix_cache.match_prefix(ids[:0])
                self._queue(path.stem, ids[:tokens])  # registered but not saved under this fingerprint yet
                continue
            keys = self.cache._keys(ids, limit, namespace=namespace)
            hit = self.cache.match_hybrid(keys)
            if hit.cached_len < tokens - 1:
                try:
                    if not self._restore_file(path, keys[:tokens - 1]):
                        continue
                except (OSError, RuntimeError, ValueError, SafetensorError) as exc:
                    logger.warning("Could not restore durable prefix: %s", exc)
                    self.failed.add(path)
                    continue
                hit = self.cache.match_hybrid(keys)
            self._touch(path)
            req.durable_namespace = namespace
            return hit
        if self.learn_min and req.output_len != 1:  # not a primer
            self._observe(ids)
        return None

    def _restore_file(self, path, keys):
        cache = self.cache
        page, state = self._page_buffers(), self._state_buffers()
        needed = len(keys) // cache.page_size
        if len(keys) > cache.available_size or cache.mamba_available_size < 4:
            return False
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("key") != path.stem:
                raise ValueError("invalid prefix key")
            names = {"page." + n for n in page} | {"state." + n for n in state}
            if set(f.keys()) != names:
                raise ValueError("invalid prefix tensor set")
            payload = {name: f.get_tensor(name) for name in names}
            for prefix, buffers in (("page", page), ("state", state)):
                for name, target in buffers.items():
                    shape = target.shape[:1] + ((needed,) if prefix == "page" else ()) + target.shape[2:]
                    source = payload[prefix + "." + name]
                    if source.shape != shape or source.dtype != target.dtype:
                        raise ValueError(f"invalid prefix tensor layout for {name}")
            if meta.get("checksum") != _checksum(payload):
                raise ValueError("invalid prefix checksum")

            cache.ensure_mamba_slots(4)
            slots = cache._allocate(needed)
            indices = (slots[:, None] + torch.arange(cache.page_size, dtype=slots.dtype, device=slots.device)).flatten()
            slot, = cache.linear_state_pool.alloc(1)
            try:
                pages = slots.long() // cache.page_size
                for name, target in page.items():
                    target.index_copy_(1, pages.to(target.device), payload["page." + name].to(target.device))
                tier = getattr(self.kv_pool, "tier", None)
                if tier is not None:
                    tier.invalidate_pages(pages)  # host K/V rewritten outside the GPU cache: drop stale cached copies
                for name, target in state.items():
                    target[:, slot].copy_(payload["state." + name])
                if cache.device.type == "cuda":
                    torch.cuda.current_stream(cache.device).synchronize()
                shared, already = cache.prefix_cache.insert(keys, indices, slot)
            except Exception:
                cache.linear_state_pool.free(slot)
                cache._free(indices)
                raise
            cache._free(indices[:shared])
            if already:
                cache.linear_state_pool.free(slot)
        logger.info("Restored durable prefix with %d tokens", len(keys))
        return True


class _Lock:
    """The writer lock every server sharing the directory takes before changing it."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.file = self.path.open("ab")
        fcntl.flock(self.file, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        self.file.close()

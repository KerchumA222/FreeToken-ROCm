import pytest
import torch

from freetoken.moe.gpu_prefetch import prefetch_plan

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

LAYERS, EXPERTS = 3, 32


def _reference(ids, host, slot_of_id, id_of_slot, usage, step, id_base):
    step += 1
    usage = usage.copy()
    protected = {s for s, u in enumerate(usage) if u >= step - 1}
    src, dst = [], []
    for e in ids:
        g = slot_of_id[id_base + e]
        if g >= 0:
            usage[g] = step
            protected.add(g)
        elif host[e] >= 0:
            free = [s for s in range(len(usage)) if s not in protected]
            if not free:
                continue
            victim = min(free, key=lambda s: (usage[s], s))
            if id_of_slot[victim] >= 0:
                slot_of_id[id_of_slot[victim]] = -1
            id_of_slot[victim] = id_base + e
            slot_of_id[id_base + e] = victim
            usage[victim] = step
            protected.add(victim)
            src.append(int(host[e]))
            dst.append(victim)
    return src, dst, step


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("cached", [8, 30, 100])
def test_prefetch_plan_matches_the_reference(seed, cached):
    g = torch.Generator().manual_seed(seed)
    k = 1 + seed % 6
    slot_of_id = torch.full((LAYERS * EXPERTS,), -1, dtype=torch.int32)
    id_of_slot = torch.full((cached,), -1, dtype=torch.int32)
    owners = torch.randperm(LAYERS * EXPERTS, generator=g)[: cached - 2]
    for slot, owner in enumerate(owners.tolist()):
        id_of_slot[slot] = owner
        slot_of_id[owner] = slot
    usage = torch.randperm(cached * 3, generator=g)[:cached].to(torch.int64) + 1
    ids = torch.randint(0, EXPERTS, (k,), generator=g, dtype=torch.int32)
    host = torch.where(torch.rand(EXPERTS, generator=g) < 0.7, torch.randint(0, 500, (EXPERTS,), generator=g), -1).to(torch.int32)
    step = torch.tensor(int(usage.max()), dtype=torch.int64)
    id_base = EXPERTS

    src_ref, dst_ref, step_ref = _reference(ids.tolist(), host.tolist(), slot_of_id.numpy().copy(), id_of_slot.numpy().copy(), usage.numpy().copy(), int(step), id_base)
    want_slot_of_id = slot_of_id.numpy().copy()
    want_id_of_slot = id_of_slot.numpy().copy()
    _reference(ids.tolist(), host.tolist(), want_slot_of_id, want_id_of_slot, usage.numpy().copy(), int(step), id_base)

    dev = torch.device("cuda")
    src, dst = torch.zeros(k, dtype=torch.int32, device=dev), torch.zeros(k, dtype=torch.int32, device=dev)
    num = torch.zeros(1, dtype=torch.int64, device=dev)
    maps = [t.to(dev) for t in (slot_of_id, id_of_slot, usage)]
    step_dev = step.to(dev)
    stats = torch.zeros(4, dtype=torch.int64, device=dev)
    prefetch_plan(ids.to(dev), host.to(dev), maps[0], maps[1], maps[2], step_dev, src, dst, num, id_base, stats)

    n = int(num.item())
    assert n == len(src_ref)
    assert src[:n].tolist() == src_ref
    assert dst[:n].tolist() == dst_ref
    assert int(step_dev.item()) == step_ref
    assert maps[0].cpu().numpy().tolist() == want_slot_of_id.tolist()
    assert maps[1].cpu().numpy().tolist() == want_id_of_slot.tolist()


def test_prefetch_plan_never_installs_an_expert_the_host_lacks():
    dev = torch.device("cuda")
    slot_of_id = torch.full((EXPERTS,), -1, dtype=torch.int32, device=dev)
    id_of_slot = torch.full((16,), -1, dtype=torch.int32, device=dev)
    usage = torch.zeros(16, dtype=torch.int64, device=dev)
    step = torch.zeros((), dtype=torch.int64, device=dev)
    host = torch.full((EXPERTS,), -1, dtype=torch.int32, device=dev)
    src, dst = torch.zeros(4, dtype=torch.int32, device=dev), torch.zeros(4, dtype=torch.int32, device=dev)
    num = torch.ones(1, dtype=torch.int64, device=dev)
    prefetch_plan(torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev), host, slot_of_id, id_of_slot, usage, step, src, dst, num, 0, torch.zeros(4, dtype=torch.int64, device=dev))
    assert int(num.item()) == 0
    assert (slot_of_id == -1).all() and (id_of_slot == -1).all()

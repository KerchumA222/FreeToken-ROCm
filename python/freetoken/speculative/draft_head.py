"""A cheaper output head for speculative drafts.

A draft only has to guess the token the target will pick; a wrong guess costs one rejected draft, never a wrong answer. The
target's own LM head is the most expensive single kernel of a draft step, because it reads the whole packed output matrix to
choose one token (Qwen3.8 Flash-Next: 521 MB of Q6_K, about 1 ms on an RX 6800, memory bound). Two things make it cheaper:

- **A lower-bit copy.** The head's rows are requantized at load (``q4_0``, ``q2_0``) and the draft reads that copy. It comes
  from the model's own weights, so any GGUF works; nothing draft-specific has to ship with it. The copy is kept on disk
  (``FT_MTP_DRAFT_CACHE``, default ``~/.cache/freetoken/draft_head``), so only the first load of a model requantizes.
- **A vocabulary shortlist.** The packed matrix is one row per token, so a subset of tokens is a row gather of the packed bytes:
  no requantization, exact logits for the tokens kept. The draft is the argmax over the shortlist, mapped back to token ids. A
  token outside it can never be drafted, which shows up as a lower acceptance rate and nothing else.

A fixed shortlist misses the words a conversation is about (``debounce``, ``market``), which then recur. So the shortlist can
also learn: ``top16384+4096`` keeps 16384 fixed tokens and 4096 slots that are refilled, oldest first, with every token the
draft head is fed, which is every prompt token and every generated one.

``FT_MTP_DRAFT_HEAD`` selects one: ``q4_0``, ``q2_0``, ``top32768``, ``top16384+4096``, or a fixed shortlist of a lower-bit
copy as ``top32768:q4_0``. The fixed tokens are the first ids of the vocabulary (BPE ids are roughly frequency ordered, which
measured as good as a corpus ranking), or the head of ``FT_MTP_DRAFT_RANK``, a ``torch.save``d 1-D tensor of token ids, most
useful first. Unset, drafts use the target's head as before.
"""

from __future__ import annotations

import torch


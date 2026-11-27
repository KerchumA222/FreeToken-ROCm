from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from freetoken.env import ENV
from freetoken.utils import init_logger

if TYPE_CHECKING:
    from freetoken.core import Req

logger = init_logger(__name__)


class RepetitionDetector:
    """Finds output whose tail is one unit (1 to ``max_period`` tokens) repeated exactly.

    ``push`` returns True once the last ``min_tokens`` tokens each equal the token one period before them and the unit
    has appeared at least ``repeats`` times. Thresholds come from 22,901 recorded agent turns (2026-11-24): at 256
    tokens and 8 repeats every flagged turn was a runaway loop."""

    def __init__(self, min_tokens: int, repeats: int = 8, max_period: int = 256) -> None:
        self.run = np.zeros(max_period, dtype=np.int64)  # run[p-1]: tokens in a row equal to the one p before
        self.need = np.maximum(min_tokens, (repeats - 1) * np.arange(1, max_period + 1))
        self.recent = np.full(max_period, -1, dtype=np.int64)  # recent[p-1]: the token p before the next one

    def push(self, token: int) -> bool:
        self.run += 1
        self.run[self.recent != token] = 0
        self.recent[1:] = self.recent[:-1].copy()
        self.recent[0] = token
        return bool((self.run >= self.need).any())


def output_repeats(req: Req, token: int) -> bool:
    """The request's output, ending in ``token``, has run into a loop (FREETOKEN_LOOP_STOP_TOKENS)."""
    if ENV.LOOP_STOP_TOKENS.value <= 0:
        return False
    if req.repetition is None:
        req.repetition = RepetitionDetector(ENV.LOOP_STOP_TOKENS.value)
    if not req.repetition.push(token):
        return False
    logger.warning(
        "request %s stopped: its output repeats (%d tokens generated)", req.uid, req.input_ids.numel() - req.prompt_len
    )
    return True

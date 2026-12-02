"""nano.guard's number rule as a transformers LogitsProcessor (needs torch).

    from tools.numguard import NumberGuard
    model.generate(**enc, logits_processor=[NumberGuard(tok, inputs, enc["input_ids"].shape[1])])

Before every token, for every row of the batch: work out what the number being
written may become (nano.guard.next_allowed), then set the score of every token
that would break it to -inf, so it can never be picked. Digits are single
tokens in Qwen's tokenizer; "." is its own token; anything else ends a number.
"""
from __future__ import annotations

import torch
from transformers import LogitsProcessor

from nano.guard import DIGITS, allowed_numbers, next_allowed, prefixes


_CACHE: dict = {}


def _other_digit_tokens(tok, digit_ids: tuple) -> list[int]:
    """Tokens holding any other digit-like character ("１", "²"): never allowed. One vocab scan per tokenizer."""
    key = (tok.name_or_path, len(tok))
    if key not in _CACHE:
        _CACHE[key] = [i for i in range(len(tok)) if i not in digit_ids
                       and any(c.isdigit() for c in tok.decode([i]))]
    return _CACHE[key]


class NumberGuard(LogitsProcessor):
    def __init__(self, tok, inputs: list[dict], prompt_len: int):
        self.tok = tok
        self.prompt_len = prompt_len
        self.allowed = [allowed_numbers(i) for i in inputs]
        self.pre = [prefixes(a) for a in self.allowed]
        self.digit_id = {}
        for d in DIGITS:
            ids = tok.encode(d, add_special_tokens=False)
            assert len(ids) == 1, f"digit {d} is not a single token: the guard assumes it is"
            self.digit_id[d] = ids[0]
        self.dot_id = tok.encode(".", add_special_tokens=False)[0]
        self.other_digits = _other_digit_tokens(tok, tuple(self.digit_id.values()))
        self.blocked = 0          # how many times a row had a choice taken away

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        n_vocab = scores.shape[-1]
        for row in range(scores.shape[0]):
            tail = self.tok.decode(input_ids[row, self.prompt_len:][-16:], skip_special_tokens=True)
            digits, dot_ok, end_ok = next_allowed(tail, self.allowed[row], self.pre[row])
            keep = torch.ones(n_vocab, dtype=torch.bool, device=scores.device)
            if not end_ok:                       # inside an unfinished number: digits / '.' only
                keep[:] = False
            keep[self.other_digits] = False
            for d, i in self.digit_id.items():
                keep[i] = d in digits
            keep[self.dot_id] = dot_ok
            if not keep.any():                   # cannot happen if the rule is right; never mask a row empty
                continue
            best = int(scores[row].argmax())
            if not keep[best]:
                self.blocked += 1
            scores[row] = scores[row].masked_fill(~keep[:n_vocab], float("-inf"))
        return scores

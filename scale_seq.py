#!/usr/bin/env python3
"""Token-sequence prefix-match scale (CASAS and AndroidControl).

Same prefix-match depth D as the FingerTip scale, but on discrete token
sequences (CASAS activities / room transitions; AndroidControl element tokens),
so matching is exact equality instead of a fuzzy content judge.

    strict=False (skip):  gold's intermediate noise steps may be skipped
                          (the discrete analogue of the FingerTip fuzzy scale).
    strict=True  (exact): pred[k] must equal gold[k]; the first mismatch stops
                          the count (guards against loose hits at high base rate).
"""


def prefix_cov(pred, gold, strict=False):
    if strict:
        m = 0
        for k in range(min(len(pred), len(gold))):
            if pred[k] == gold[k]:
                m += 1
            else:
                break
        return m
    gi, matched = 0, 0
    for p in pred:
        found = -1
        for j in range(gi, len(gold)):
            if p == gold[j]:
                found = j
                break
        if found < 0:
            break
        matched += 1
        gi = found + 1
    return matched

#!/usr/bin/env python3
"""FingerTip prefix-match scale.

The decision layer is trained on and scored by the *prefix-match depth* D: the
number of leading predicted steps that match the logged continuation, in order,
before the first divergence. On FingerTip a predicted step is an
``action:content`` pair and matching is fuzzy on the content field (case- and
punctuation-insensitive exact match, backed off to a character-set Jaccard >= 0.5),
so a user's own noise steps in the log may be skipped, but predicted steps may not.

The content strings come from the (public) FingerTip dataset and may contain CJK
characters; the punctuation code points below are built from chr() so this source
file stays ASCII-only.
"""

# full-/half-width CJK punctuation code points:
#   FF0C ,   3002 .   FF01 !   FF1F ?   3001 ,   FF1B ;   FF1A :
#   FF08 (   FF09 )   3010 [   3011 ]
_CJK = "".join(chr(c) for c in (
    0xFF0C, 0x3002, 0xFF01, 0xFF1F, 0x3001, 0xFF1B, 0xFF1A, 0xFF08, 0xFF09, 0x3010, 0x3011))
# ASCII + CJK punctuation stripped by _norm()
_STRIP = " ,.!?;:()[]\n" + _CJK
# punctuation excluded from the character set used by the Jaccard back-off
# (same as _CJK minus the two bracket code points 3010/3011)
_EXCLUDE = ",.!?;:()" + "".join(chr(c) for c in (
    0xFF0C, 0x3002, 0xFF01, 0xFF1F, 0x3001, 0xFF1B, 0xFF1A, 0xFF08, 0xFF09))


def _norm(s):
    s = (s or "").strip().lower()
    for ch in _STRIP:
        s = s.replace(ch, "")
    return s


def _chset(s):
    return set(c for c in (s or "") if c.strip() and c not in _EXCLUDE)


def _jac(a, b):
    A, B = _chset(a), _chset(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def fuzzy_match(pc, gc):
    """1 if the two content strings refer to the same step, else 0."""
    n1, n2 = _norm(pc), _norm(gc)
    if not n1 or not n2:
        return 0
    if n1 == n2:
        return 1
    return 1 if _jac(pc, gc) >= 0.5 else 0


def steps(t):
    """Parse a predicted path string into a list of [verb, content] steps."""
    out = []
    for seg in (t or "").split("|"):
        seg = seg.strip()
        if seg:
            out.append([x.strip() for x in seg.split(":", 1)] if ":" in seg else [seg, ""])
    return out


def prefix_cov(pred, gold):
    """Prefix-match depth: length of the longest correct leading run.

    Each predicted step (in order) is matched against gold[gi:] (skipping gold's
    user-noise steps is allowed, skipping predicted steps is not). The first
    predicted step with no forward match derails the path and stops the count.
    """
    gi, matched = 0, 0
    for p in pred:
        found = -1
        for j in range(gi, len(gold)):
            if fuzzy_match(p[1], gold[j][1]):
                found = j
                break
        if found < 0:
            break
        matched += 1
        gi = found + 1
    return matched

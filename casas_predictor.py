#!/usr/bin/env python3
"""CASAS predictor: decision points + own/pop back-off Markov multi-step
prediction (with per-step confidence).

Each decision point rolls the own/pop predictor K_MAX steps forward, producing
pred (activity / room sequence) + step_conf (per-step top score) + gold (the
actual next K_MAX tokens) + slice (seen/novel). The predictor is a back-off
Markov model (own = this home's temporal past-only; pop = the pool of the other
homes, leave-this-home-out). Multi-step roll: context (tod, prev2, prev) -> a0,
then (tod, prev, a0) -> a1, ...; tod is fixed at the decision point (the future
time of day is unknown at deployment). step_conf[k] is that step's normalized
back-off top score (a pseudo-probability); its decay is the stopping signal.

Two token-stream granularities share this same predictor; the only difference is
the upstream token stream:
    load_seq          -> activity stream
    load_room_stream  -> room-transition stream (collapse repeats)

CPU-only. Usage: python3 casas_predictor.py
"""
import collections
import datetime
import glob
import json
from pathlib import Path

import config

LAB = config.CASAS_DIR
RES = config.RESULTS
MIN_HIST = 20
K_MAX = 4   # steps predicted forward (the decision layer caps K<=2, but we roll
            # 4 to observe confidence decay)


def load_seq(fp):
    """Activity stream: (datetime, activity_label) at each 'begin' event."""
    seq = []
    for line in open(fp):
        if '="begin"' not in line:
            continue
        p = line.rstrip("\n").split(",")
        if len(p) < 5:
            continue
        try:
            dt = datetime.datetime.strptime(p[0] + " " + p[1].split(".")[0], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        seq.append((dt, p[4].split("=")[0].strip()))
    return seq


def load_room_stream(fp, collapse=True, cap=None):
    """Room stream from ON events. collapse=True: emit a token only when the
    room changes (movement path / transitions); collapse=False: emit every ON
    event. cap: optional ON-event limit."""
    seq, last, n_on = [], None, 0
    for line in open(fp):
        p = line.rstrip("\n").split(",")
        if len(p) < 4 or p[3] != "ON":
            continue
        n_on += 1
        if cap is not None and n_on > cap:
            break
        room = p[2].strip()
        if collapse and room == last:
            continue
        try:
            dt = datetime.datetime.strptime(p[0] + " " + p[1].split(".")[0], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        seq.append((dt, room))
        last = room
    return seq


def tod4(h):
    return 0 if h < 6 else 1 if h < 12 else 2 if h < 18 else 3


class Backoff:
    """Back-off Markov: context (tod, prev2, prev) backs off to (tod, prev) ->
    (prev) -> marginal."""

    LAM = [(0.5, "c3"), (0.3, "c2"), (0.15, "c1"), (0.05, "c0")]

    def __init__(self):
        self.c3 = collections.defaultdict(collections.Counter)
        self.c2 = collections.defaultdict(collections.Counter)
        self.c1 = collections.defaultdict(collections.Counter)
        self.c0 = collections.Counter()

    def add(self, tod, prev2, prev, t):
        self.c3[(tod, prev2, prev)][t] += 1
        self.c2[(tod, prev)][t] += 1
        self.c1[(prev,)][t] += 1
        self.c0[t] += 1

    def sub(self, tod, prev2, prev, t):
        self.c3[(tod, prev2, prev)][t] -= 1
        self.c2[(tod, prev)][t] -= 1
        self.c1[(prev,)][t] -= 1
        self.c0[t] -= 1

    def score(self, tod, prev2, prev):
        keys = {"c3": (tod, prev2, prev), "c2": (tod, prev), "c1": (prev,), "c0": None}
        sc = collections.Counter()
        for lam, lvl in self.LAM:
            cnt = self.c0 if lvl == "c0" else getattr(self, lvl).get(keys[lvl])
            if not cnt:
                continue
            tot = sum(v for v in cnt.values() if v > 0)
            if tot <= 0:
                continue
            for t, v in cnt.items():
                if v > 0:
                    sc[t] += lam * v / tot
        return sc

    def roll(self, tod, prev2, prev, k):
        """Roll k steps forward: [(token, conf), ...]; conf = normalized top score."""
        out = []
        p2, p1 = prev2, prev
        for _ in range(k):
            sc = self.score(tod, p2, p1)
            if not sc:
                break
            tot = sum(sc.values())
            act, top = sc.most_common(1)[0]
            out.append((act, top / tot if tot > 0 else 0.0))
            p2, p1 = p1, act   # conditioned on own prediction (error compounding,
            # the real deployment semantics)
        return out


def build_points(res_seq, out_fp):
    """Build the decision-point jsonl from {home: [(dt, token), ...]}. The
    predictor + decision-point logic live here; what the token is (activity /
    room) does not matter -- the granularity scan imports this function and only
    swaps the upstream stream. Returns (n_written, n_seen, n_novel)."""
    # population (all homes) -> when scoring a home, leave-this-home-out
    GLOB = Backoff()
    for seq in res_seq.values():
        for i in range(2, len(seq)):
            GLOB.add(tod4(seq[i][0].hour), seq[i - 2][1], seq[i - 1][1], seq[i][1])

    RES.mkdir(exist_ok=True)
    n_written = n_seen = n_novel = 0
    with open(out_fp, "w") as w:
        for name, seq in res_seq.items():
            if len(seq) < 100:
                continue
            # pop = global minus this home (temporarily)
            pop = GLOB
            for i in range(2, len(seq)):
                pop.sub(tod4(seq[i][0].hour), seq[i - 2][1], seq[i - 1][1], seq[i][1])
            own = Backoff()
            seen_ctx2 = set()
            for i in range(2, len(seq)):
                tod = tod4(seq[i][0].hour)
                p2, p1 = seq[i - 2][1], seq[i - 1][1]
                ctx2 = (tod, p1)
                if i - 2 >= MIN_HIST:
                    novel = ctx2 not in seen_ctx2
                    gold = [seq[j][1] for j in range(i, min(i + K_MAX, len(seq)))]
                    if gold:
                        own_roll = own.roll(tod, p2, p1, K_MAX)
                        pop_roll = pop.roll(tod, p2, p1, K_MAX)
                        rec = {
                            "resident": name,
                            "slice": "novel" if novel else "seen",
                            "gold": gold,
                            "own": {"pred": [a for a, _ in own_roll],
                                    "step_conf": [round(c, 4) for _, c in own_roll]},
                            "pop": {"pred": [a for a, _ in pop_roll],
                                    "step_conf": [round(c, 4) for _, c in pop_roll]},
                        }
                        w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_written += 1
                        n_seen += novel == False
                        n_novel += novel
                own.add(tod, p2, p1, seq[i][1])
                seen_ctx2.add(ctx2)
            # restore global
            for i in range(2, len(seq)):
                pop.add(tod4(seq[i][0].hour), seq[i - 2][1], seq[i - 1][1], seq[i][1])
    return n_written, n_seen, n_novel


def main():
    files = sorted(glob.glob(str(LAB / "hh*.csv")))
    res_seq = {Path(fp).stem: load_seq(fp) for fp in files}
    out_fp = RES / "casas_pstep.jsonl"
    n_written, n_seen, n_novel = build_points(res_seq, out_fp)
    print("=== CASAS decision points built ===")
    print(f"  homes (>=100 points): {sum(1 for s in res_seq.values() if len(s) >= 100)}")
    print(f"  decision points: {n_written}  (seen={n_seen}  novel={n_novel})")
    print(f"  K_MAX={K_MAX}  MIN_HIST={MIN_HIST}")
    print(f"  -> {out_fp}")


if __name__ == "__main__":
    main()

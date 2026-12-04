#!/usr/bin/env python3
"""CASAS decision-point table: G0 activity / G1 room-transition granularities x
two scales (strict / skip) of the prefix-match D label + deployment features +
half split.

The predictor and decision-point logic are the same back-off Markov as
casas_predictor (imported, not copied); this script only side-records features on
the build loop (context counts = online repeatability, tod, index) and emits both
own/pop arms (the pop arm is used as aux augmentation). The D label uses
scale_seq.prefix_cov(strict/skip).
Split: each home is halved chronologically (earlier half -> val, later -> test).
Output results/casas11_points_{activity|room_trans}.jsonl. CPU-only.
Usage: python3 casas_decision_data.py
"""
import glob
import json
from pathlib import Path

import casas_predictor as cp
import config
import scale_seq as scale

RES = config.RESULTS
K_MAX = cp.K_MAX
MIN_HIST = cp.MIN_HIST
tod4 = cp.tod4
Backoff = cp.Backoff


def build(res_seq, out_fp):
    GLOB = Backoff()
    for seq in res_seq.values():
        for i in range(2, len(seq)):
            GLOB.add(tod4(seq[i][0].hour), seq[i - 2][1], seq[i - 1][1], seq[i][1])
    n = n_seen = n_novel = 0
    with open(out_fp, "w") as w:
        for name, seq in sorted(res_seq.items()):
            if len(seq) < 100:
                continue
            pop = GLOB
            for i in range(2, len(seq)):
                pop.sub(tod4(seq[i][0].hour), seq[i - 2][1], seq[i - 1][1], seq[i][1])
            own = Backoff()
            seen_ctx2 = set()
            pts = []
            for i in range(2, len(seq)):
                tod = tod4(seq[i][0].hour)
                p2, p1 = seq[i - 2][1], seq[i - 1][1]
                ctx2 = (tod, p1)
                if i - 2 >= MIN_HIST:
                    novel = ctx2 not in seen_ctx2
                    gold = [seq[j][1] for j in range(i, min(i + K_MAX, len(seq)))]
                    if gold:
                        rec = {"resident": name, "i": i, "tod": tod,
                               "slice": "novel" if novel else "seen",
                               "gold_len": len(gold),
                               # online repeatability (own context counts, deployment-available)
                               "ctx3": sum(v for v in own.c3.get((tod, p2, p1),
                                                                 {}).values() if v > 0),
                               "ctx2": sum(v for v in own.c2.get((tod, p1),
                                                                 {}).values() if v > 0),
                               "ctx1": sum(v for v in own.c1.get((p1,),
                                                                 {}).values() if v > 0),
                               "prev": p1}
                        for arm, model in (("own", own), ("pop", pop)):
                            roll = model.roll(tod, p2, p1, K_MAX)
                            pred = [a for a, _ in roll]
                            rec[arm] = {
                                "pred": pred,
                                "step_conf": [round(c, 4) for _, c in roll],
                                "D_strict": scale.prefix_cov(pred, gold, True),
                                "D_skip": scale.prefix_cov(pred, gold, False),
                            }
                        pts.append(rec)
                        n += 1
                        n_seen += not novel
                        n_novel += novel
                own.add(tod, p2, p1, seq[i][1])
                seen_ctx2.add(ctx2)
            half = (len(pts) + 1) // 2
            for j, rec in enumerate(pts):
                rec["split"] = "val" if j < half else "test"
                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            for i in range(2, len(seq)):
                pop.add(tod4(seq[i][0].hour), seq[i - 2][1], seq[i - 1][1], seq[i][1])
    return n, n_seen, n_novel


def main():
    RES.mkdir(exist_ok=True)
    files = sorted(glob.glob(str(cp.LAB / "hh*.csv")))
    assert len(files) == 30, len(files)
    # G0 activity
    seqs = {Path(fp).stem: cp.load_seq(fp) for fp in files}
    n, ns, nv = build(seqs, RES / "casas11_points_activity.jsonl")
    print(f"G0 activity: {n} points (seen {ns} / novel {nv})")
    # G1 room transitions
    seqs = {Path(fp).stem: cp.load_room_stream(fp, collapse=True) for fp in files}
    n, ns, nv = build(seqs, RES / "casas11_points_room_trans.jsonl")
    print(f"G1 room_trans: {n} points (seen {ns} / novel {nv})")


if __name__ == "__main__":
    main()

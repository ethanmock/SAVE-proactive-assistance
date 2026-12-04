#!/usr/bin/env python3
"""CASAS main run (thin wrapper; the orchestration lives in save.py).

Main configuration = --gran room_trans --scale strict; the full 2x2 is
{activity, room_trans} x {skip, strict}. By default only validation runs; --test
touches the frozen test set.
Features: t3 = tod one-hot / context-count log (online repeatability) / seen /
first predicted room top-10 one-hot / mean-conf; t4 = per-home calibration gap
(past-only, complete label window i <= current - K_MAX; frozen at the end of val).
aux augmentation = the pop arm (flagged t3_is_aux). cluster = home (30).
Usage: python3 casas_run.py --gran room_trans --scale strict [--test]
"""
import argparse
import json
import math
from collections import defaultdict

import config
import save as L

RES = config.RESULTS
CAL_K = 10
TOP_TOK = 10


def load_points(gran, scale):
    raw = [json.loads(l) for l in open(RES / f"casas11_points_{gran}.jsonl")]
    raw.sort(key=lambda r: (r["resident"], r["i"]))
    tok_cnt = defaultdict(int)
    for r in raw:
        if r["split"] == "val" and r["own"]["pred"]:
            tok_cnt[r["own"]["pred"][0]] += 1
    top_toks = [t for t, _ in sorted(tok_cnt.items(), key=lambda x: -x[1])[:TOP_TOK]]

    # per-home calibration: past-only + complete label window (i <= current -
    # K_MAX); frozen at the end of val
    pend = defaultdict(list)    # resident -> [(i, c1, hit1)] not yet accounted
    stat = defaultdict(lambda: [0.0, 0])   # resident -> [gap_sum, n]
    first_test_i = {}
    for r in raw:
        if r["split"] == "test" and r["resident"] not in first_test_i:
            first_test_i[r["resident"]] = r["i"]

    def mk(rec, arm_name, split_override=None):
        a = rec[arm_name]
        pred, sc = a["pred"], a["step_conf"]
        plen = len(pred)
        reps, seen_s, rep_prefix = 0, set(), []
        for t in pred[:L.K_MAX]:
            if t in seen_s:
                reps += 1
            seen_s.add(t)
            rep_prefix.append(reps)
        is_rep_prev = [0] + [1 if pred[i] == pred[i - 1] else 0
                             for i in range(1, min(plen, L.K_MAX))]
        s_, n_ = stat[rec["resident"]]
        gap = (s_ / n_) if n_ else 0.0
        feat = {
            "t3_conf": sum(sc) / len(sc) if sc else 0.0,
            "t3_ctx3": math.log1p(rec["ctx3"]), "t3_ctx2": math.log1p(rec["ctx2"]),
            "t3_ctx1": math.log1p(rec["ctx1"]),
            "t3_seen": 1.0 if rec["slice"] == "seen" else 0.0,
            "t3_is_aux": 0.0,
            "t4_cal_gap": gap * (n_ / (n_ + CAL_K)), "t4_cal_n": min(n_, 200),
        }
        for k in range(4):
            feat[f"t3_tod{k}"] = 1.0 if rec["tod"] == k else 0.0
        f0 = pred[0] if pred else ""
        for t in top_toks:
            feat[f"t3_tok={t}"] = 1.0 if f0 == t else 0.0
        return {
            "cluster": rec["resident"], "ts": rec["i"],
            "split": split_override or rec["split"],
            "plen": plen, "D": a[f"D_{scale}"], "step_conf": sc,
            "feat": feat,
            "step_feat": [{"rep_prefix": rp, "is_rep_prev": ir, "on_page": -1.0,
                           "verb": "", "retr_act": 0.0}
                          for rp, ir in zip(rep_prefix, is_rep_prev)],
            "slice": rec["slice"], "gold_len": rec["gold_len"],
        }

    pts, aux = [], []
    for rec in raw:
        res = rec["resident"]
        # account for completed past points (val only; test frozen)
        cutoff = rec["i"] - L.K_MAX
        if rec["split"] == "test":
            cutoff = min(cutoff, first_test_i.get(res, rec["i"]) - L.K_MAX)
        q = pend[res]
        while q and q[0][0] <= cutoff:
            _, c1, hit1 = q.pop(0)
            stat[res][0] += hit1 - c1
            stat[res][1] += 1
        pts.append(mk(rec, "own"))
        if rec["split"] == "val":
            aux.append(mk(rec, "pop"))
            aux[-1]["feat"]["t3_is_aux"] = 1.0
            sc = rec["own"]["step_conf"]
            if sc and rec["split"] == "val":
                q.append((rec["i"], sc[0], 1.0 if rec["own"][f"D_{scale}"] >= 1 else 0.0))
    feat_keys = sorted(pts[0]["feat"].keys())
    return pts, aux, feat_keys


def strata_report(val, tst, nets_by):
    res_gap = defaultdict(list)
    for p in val:
        h1 = 1.0 if p["D"] >= 1 else 0.0
        res_gap[p["cluster"]].append((p["step_conf"][0] if p["step_conf"] else 0.5) - h1)
    gaps = {r: abs(sum(v) / len(v)) for r, v in res_gap.items()}
    qs = sorted(gaps.values())
    t1, t2 = qs[len(qs) // 3], qs[2 * len(qs) // 3]
    vc = defaultdict(int)
    for p in val:
        vc[p["cluster"]] += 1
    thr_fs = sorted(vc.values())[len(vc) // 3]
    strata = defaultdict(lambda: defaultdict(list))
    for i, p in enumerate(tst):
        g = gaps.get(p["cluster"], t1)
        cells = {
            "ece": "low" if g <= t1 else "high" if g > t2 else "mid",
            "recur": p["slice"],
            "loop": "loop" if (p["step_feat"] and any(
                sf["rep_prefix"] > 0 for sf in p["step_feat"][:2])) else "clean",
            "fewshot": "few" if vc[p["cluster"]] <= thr_fs else "many",
        }
        for dim, lab in cells.items():
            for m in ("save_h", "save_p", "gate_fixedK", "direct_reward", "strong_gateK"):
                strata[f"{dim}:{lab}"][m].append(nets_by[m][i])
    out = {}
    for cell, d in sorted(strata.items()):
        n = len(d["save_h"])
        if n < 100:
            continue
        out[cell] = {m: round(sum(v) / n, 4) for m, v in d.items()} | {"n": n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gran", default="room_trans", choices=["room_trans", "activity"])
    ap.add_argument("--scale", default="strict", choices=["strict", "skip"])
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    tag = f"{args.gran}_{args.scale}"

    pts, aux, feat_keys = load_points(args.gran, args.scale)
    val = [p for p in pts if p["split"] == "val"]
    tst = [p for p in pts if p["split"] == "test"]
    frac = min(1.0, 80000 / max(len(val), 1))
    print(f"[{tag}] val {len(val)} / test {len(tst)} / aux {len(aux)} / select_frac {frac:.3f}")

    cfg_fp = RES / f"casas_cfg_{tag}.json"
    if args.test:
        cfg = json.loads(cfg_fp.read_text())
        p4_cfgs = cfg["p4_cfgs"]
    else:
        cfg, h_oof = L.run_validation(val, feat_keys, 1.0, aux=aux,
                                      select_frac=frac if frac < 1 else None)
        p4_cfgs = {str(c): L.validate_thresholds_for_cundo(val, h_oof, c)
                   for c in (0.5, 2.0)}
        cfg["p4_cfgs"] = p4_cfgs
        cfg_fp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
        show = {k: cfg[k] for k in ("save_h", "save_p", "platt", "gate", "direct_reward",
                                    "externals", "best_external", "h2_curve")}
        print(json.dumps(show, ensure_ascii=False, indent=1))
        print("\n(validation only; the frozen test needs --test)")
        return

    tbl, gates, nets_by, Ks_by, h_te = L.run_frozen_test(val, tst, feat_keys, cfg, 1.0,
                                                         p4_cfgs, aux=aux)
    strata = strata_report(val, tst, nets_by)
    dump, rep_items = L.frozen_outputs(tst, Ks_by, h_te, p4_cfgs,
                                       extra_fields=("slice", "gold_len"))
    with (RES / f"casas_points_dump_{tag}.jsonl").open("w") as w:
        for row in dump:
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"config": cfg, "frozen_test": tbl, "gates": gates, "strata": strata,
              "report_items": rep_items}
    (RES / f"casas_test_report_{tag}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n=== FROZEN TEST (CASAS {tag}) ===")
    print(json.dumps(tbl, indent=1))
    print("GATES:", json.dumps(gates, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""AndroidControl main run (thin wrapper; the orchestration lives in save.py).

Main scale = skip, strict also reported. cluster = the point's own app.
Features: t3 = context-count log (online repeatability) / app episode count log /
index / mean-conf / predicted first-token action type one-hot / token-quality
flags (grid fallback @ / class fallback #) / seen; t4 = per-app calibration gap
(past-only, aggregating only earlier completed val episodes; frozen at end of val).
No aux arm. Usage: python3 ac_run.py [--scale skip|strict] [--test]
"""
import argparse
import json
import math
from collections import defaultdict

import config
import save as L

RES = config.RESULTS
CAL_K = 10


def tok_verb(t):
    if t.startswith("click") or t.startswith("long_press"):
        return "click"
    if t.startswith("scroll"):
        return "scroll"
    if t.startswith("input_text"):
        return "type"
    return ""


def load_points(scale):
    raw = [json.loads(l) for l in open(RES / "ac11_points.jsonl")]
    raw.sort(key=lambda r: (r["app"], r["episode"], r["pos"]))

    stat = defaultdict(lambda: [0.0, 0])   # app -> [gap_sum, n] (completed val episodes)
    pend = defaultdict(list)               # app -> current episode's [(c1,hit1)] not accounted
    cur_ep = {}
    pts = []
    for r in raw:
        app = r["app"]
        a = r["m"]
        pred, sc = a["pred"], a["step_conf"]
        if r["split"] == "val" and cur_ep.get(app) not in (None, r["episode"]):
            for c1, h1 in pend[app]:
                stat[app][0] += h1 - c1
                stat[app][1] += 1
            pend[app] = []
        if r["split"] == "val":
            cur_ep[app] = r["episode"]
        plen = len(pred)
        reps, seen_s, rep_prefix = 0, set(), []
        for t in pred[:L.K_MAX]:
            if t in seen_s:
                reps += 1
            seen_s.add(t)
            rep_prefix.append(reps)
        is_rep_prev = [0] + [1 if pred[i] == pred[i - 1] else 0
                             for i in range(1, min(plen, L.K_MAX))]
        s_, n_ = stat[app]
        gap = (s_ / n_) if n_ else 0.0
        f0 = pred[0] if pred else ""
        vb0 = tok_verb(f0)
        feat = {
            "t3_conf": sum(sc) / len(sc) if sc else 0.0,
            "t3_ctx3": math.log1p(r["ctx3"]), "t3_ctx2": math.log1p(r["ctx2"]),
            "t3_seen": 1.0 if r["ctx3"] > 0 else 0.0,
            "t3_app_ep": math.log1p(r["app_ep"]), "t3_pos": min(r["pos"], 12),
            "t3_grid_fb": 1.0 if "@" in f0 else 0.0,
            "t3_cls_fb": 1.0 if "#" in f0 else 0.0,
            "t3_is_aux": 0.0,
            "t4_cal_gap": gap * (n_ / (n_ + CAL_K)), "t4_cal_n": min(n_, 200),
        }
        for v in ("click", "scroll", "type"):
            feat[f"t3_v0_{v}"] = 1.0 if vb0 == v else 0.0
        pts.append({
            "cluster": app, "ts": (r["episode"], r["pos"]), "split": r["split"],
            "plen": plen, "D": a[f"D_{scale}"], "step_conf": sc,
            "feat": feat,
            "step_feat": [{"rep_prefix": rp, "is_rep_prev": ir, "on_page": -1.0,
                           "verb": tok_verb(pred[i]), "retr_act": 0.0}
                          for i, (rp, ir) in enumerate(zip(rep_prefix, is_rep_prev))],
            "gold_len": r["gold_len"], "slice": "seen" if r["ctx3"] > 0 else "novel",
        })
        if r["split"] == "val" and sc:
            pend[app].append((sc[0], 1.0 if a[f"D_{scale}"] >= 1 else 0.0))
    feat_keys = sorted(pts[0]["feat"].keys())
    return pts, feat_keys


def strata_report(val, tst, nets_by):
    app_gap = defaultdict(list)
    vc = defaultdict(int)
    for p in val:
        h1 = 1.0 if p["D"] >= 1 else 0.0
        app_gap[p["cluster"]].append((p["step_conf"][0] if p["step_conf"] else 0.5) - h1)
        vc[p["cluster"]] += 1
    gaps = {a: abs(sum(v) / len(v)) for a, v in app_gap.items() if vc[a] >= 30}
    qs = sorted(gaps.values())
    t1, t2 = (qs[len(qs) // 3], qs[2 * len(qs) // 3]) if len(qs) >= 3 else (0.0, 1e9)
    thr_fs = sorted(vc.values())[len(vc) // 3] if vc else 0
    strata = defaultdict(lambda: defaultdict(list))
    for i, p in enumerate(tst):
        g = gaps.get(p["cluster"])
        cells = {
            "ece": "mid" if g is None else ("low" if g <= t1 else "high" if g > t2 else "mid"),
            "recur": p["slice"],
            "loop": "loop" if (p["step_feat"] and any(
                sf["rep_prefix"] > 0 for sf in p["step_feat"][:2])) else "clean",
            "fewshot": "few" if vc.get(p["cluster"], 0) <= thr_fs else "many",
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
    ap.add_argument("--scale", default="skip", choices=["skip", "strict"])
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    tag = f"ac_{args.scale}"

    pts, feat_keys = load_points(args.scale)
    val = [p for p in pts if p["split"] == "val"]
    tst = [p for p in pts if p["split"] == "test"]
    print(f"[{tag}] val {len(val)} / test {len(tst)}")

    cfg_fp = RES / f"cfg_{tag}.json"
    if args.test:
        cfg = json.loads(cfg_fp.read_text())
        p4_cfgs = cfg["p4_cfgs"]
    else:
        cfg, h_oof = L.run_validation(val, feat_keys, 1.0)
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
                                                         p4_cfgs)
    strata = strata_report(val, tst, nets_by)
    dump, rep_items = L.frozen_outputs(tst, Ks_by, h_te, p4_cfgs,
                                       extra_fields=("slice", "gold_len"))
    with (RES / f"points_dump_{tag}.jsonl").open("w") as w:
        for row in dump:
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"config": cfg, "frozen_test": tbl, "gates": gates, "strata": strata,
              "report_items": rep_items}
    (RES / f"test_report_{tag}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n=== FROZEN TEST (AndroidControl {args.scale}) ===")
    print(json.dumps(tbl, indent=1))
    print("GATES:", json.dumps(gates, ensure_ascii=False))


if __name__ == "__main__":
    main()

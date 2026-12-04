#!/usr/bin/env python3
"""FingerTip main run (thin wrapper; the orchestration lives in save.py).

By default only validation runs (the selected configuration is written to
results/ft_frozen_config.json). Only --test touches the frozen test set
(gates P1-P4 + tier + strata + report items).

Feature tiers: no prefix = tier 1/2 (intrinsic per-step columns); t3_* = tier 3
(repeatability / context); t4_* = tier 4 (per-user calibration).
Per-user calibration freeze semantics: within val it is past-only (FingerTip has
one decision point per episode, so no in-episode leakage); at test it always uses
that user's full val statistics (frozen at the end of validation).
Usage: python3 ft_run.py [--test]
"""
import argparse
import json
import math
from collections import defaultdict

import config
import save as L

RES = config.RESULTS
TOP_APPS = 20
CAL_K = 10


def load_points():
    raw = [json.loads(l) for l in open(RES / "ft_points.jsonl")]
    raw.sort(key=lambda r: (r["user"], r["ts"], r["ep"]))
    app_cnt = defaultdict(int)
    for r in raw:
        if r["split"] == "val":
            app_cnt[r["appname"]] += 1
    top_apps = [a for a, _ in sorted(app_cnt.items(), key=lambda x: -x[1])[:TOP_APPS]]

    def mk_stepfeat(d):
        n = len(d["step_conf"])
        return [{"rep_prefix": rp, "is_rep_prev": ir, "on_page": op, "verb": vb,
                 "retr_act": ra}
                for rp, ir, op, vb, ra in zip(
                    d["rep_prefix"], d["is_rep_prev"],
                    d.get("on_page") or [-1.0] * n, d.get("verb") or [""] * n,
                    d.get("retr_act") or [0.0] * n)]

    past = defaultdict(list)
    pts, aux = [], []
    for r in raw:
        sc = r["step_conf"]
        c1 = sc[0] if sc else 0.5
        hist = past[r["user"]]
        n = len(hist)
        gap = sum(h - c for c, h in hist) / n if n else 0.0
        feat = {
            "t3_conf": r["conf"], "t3_retr_top1": r["retr_top1"],
            "t3_retr_top3": r["retr_top3"], "t3_n_same_app": min(r["n_same_app"], 50),
            "t3_n_user_train": r["n_user_train"],
            "t3_app_freq_log": math.log1p(r["app_freq"]),
            "t3_n_hist": min(int(r["n_hist"]), 50), "t3_is_aux": 0.0,
            "t4_cal_gap": gap * (n / (n + CAL_K)), "t4_cal_n": min(n, 100),
        }
        for a in top_apps:
            feat[f"t3_app={a}"] = 1.0 if r["appname"] == a else 0.0
        pts.append({
            "cluster": r["user"], "ts": r["ts"], "split": r["split"],
            "plen": r["plen"], "D": r["D"], "step_conf": sc,
            "feat": feat, "step_feat": mk_stepfeat(r),
            "appname": r["appname"], "gold_len": int(r["gold_len"]), "isim": r["isim"],
        })
        if r["split"] == "val":
            # aux augmentation (A/B arms' logged predictions, training-only)
            for arm_name, a_ in (r.get("aux_arms") or {}).items():
                af = dict(feat)
                af["t3_conf"] = a_["conf"]
                af["t3_is_aux"] = 1.0
                aux.append({
                    "cluster": r["user"], "ts": r["ts"], "split": "val",
                    "plen": a_["plen"], "D": a_["D"],
                    "step_conf": a_["step_conf"], "feat": af,
                    "step_feat": mk_stepfeat(a_),
                    "appname": r["appname"], "gold_len": int(r["gold_len"]),
                    "isim": r["isim"],
                })
            hist.append((c1, 1.0 if r["D"] >= 1 else 0.0))
    feat_keys = sorted(pts[0]["feat"].keys())
    return pts, aux, feat_keys


def strata_report(val, tst, nets_by):
    app_gap, app_n = defaultdict(list), defaultdict(int)
    for p in val:
        h1 = 1.0 if p["D"] >= 1 else 0.0
        app_gap[p["appname"]].append((p["step_conf"][0] if p["step_conf"] else 0.5) - h1)
        app_n[p["appname"]] += 1
    gaps = {a: abs(sum(v) / len(v)) for a, v in app_gap.items() if app_n[a] >= 30}
    qs = sorted(gaps.values())
    t1, t2 = (qs[len(qs) // 3], qs[2 * len(qs) // 3]) if len(qs) >= 3 else (0.0, 1e9)
    vc = defaultdict(int)
    for p in val:
        vc[p["cluster"]] += 1
    thr_fs = sorted(vc.values())[len(vc) // 3]
    strata = defaultdict(lambda: defaultdict(list))
    for i, p in enumerate(tst):
        g = gaps.get(p["appname"])
        cells = {
            "ece": "mid" if g is None else ("low" if g <= t1 else "high" if g > t2 else "mid"),
            "len": "1-2" if p["gold_len"] <= 2 else "3-4" if p["gold_len"] <= 4 else "5+",
            "loop": "loop" if (p["step_feat"] and any(
                sf["rep_prefix"] > 0 for sf in p["step_feat"][:2])) else "clean",
            "fewshot": "few" if vc[p["cluster"]] <= thr_fs else "many",
        }
        for dim, lab in cells.items():
            for m in ("save_h", "save_p", "gate_fixedK", "direct_reward"):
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
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    pts, aux, feat_keys = load_points()
    val = [p for p in pts if p["split"] == "val"]
    tst = [p for p in pts if p["split"] == "test"]
    print(f"val {len(val)} / test {len(tst)} / aux {len(aux)}")

    cfg_fp = RES / "ft_frozen_config.json"
    if args.test:
        # frozen literalization: --test only loads the saved config, no re-selection
        cfg = json.loads(cfg_fp.read_text())
        p4_cfgs = cfg["p4_cfgs"]
    else:
        cfg, h_oof = L.run_validation(val, feat_keys, 1.0, aux=aux)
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
                                       extra_fields=("appname", "gold_len", "isim"))
    with (RES / "ft_points_dump.jsonl").open("w") as w:
        for row in dump:
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"config": cfg, "frozen_test": tbl, "gates": gates, "strata": strata,
              "report_items": rep_items}
    (RES / "ft_test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n=== FROZEN TEST (FingerTip) ===")
    print(json.dumps(tbl, indent=1))
    print("GATES:", json.dumps(gates, ensure_ascii=False))


if __name__ == "__main__":
    main()

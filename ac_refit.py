#!/usr/bin/env python3
"""AndroidControl predictor-refit robustness variant (a report-only check that
addresses the leave-one-episode-out leakage concern).

The only difference from the main pipeline (ac_decision_data / ac_run) is the
predictor count source:
  main pipeline: leave-one-episode-out global counts (all val+test episodes enter
                 the counts, the point's own episode subtracted at prediction time)
  refit        : counts use validation-half episodes only. Val points keep
                 LOEO-within-val (honest training signal); test points predict
                 from pure val counts (no test-period information enters the predictor).
The split is inherited verbatim from the frozen ac11_points.jsonl (episode->side
unchanged); the decision-point set (episode,pos), gold, and cluster are all
unchanged; only pred/step_conf/D/ctx*/app_ep (all predictor functions) change.
The decision-layer orchestration is identical to ac_run: run_validation (all
selection on val) -> frozen test once. Outputs carry a _refit suffix and do not
overwrite any frozen artifact. Usage:
  python3 ac_refit.py            # step 1 build refit points + step 2 validation
  python3 ac_refit.py --test     # step 3 frozen test (once)
"""
import argparse
import json
from collections import defaultdict

import ac_predictor as ap
import ac_run as s7
import config
import save as L
import scale_seq as scale

RES = config.RESULTS
K_MAX = ap.K_MAX
BOS = ap.BOS
REFIT_PTS = RES / "ac11_points_refit.jsonl"


def build_refit_points():
    # inherit the frozen split verbatim (episode->side), keep original counts as anchor
    side, orig_counts = {}, defaultdict(int)
    for line in open(RES / "ac11_points.jsonl"):
        r = json.loads(line)
        side[r["episode"]] = r["split"]
        orig_counts[r["split"]] += 1

    eps = ap.load_episodes()
    elem_seqs = {}
    nmap = ntot = 0
    for eid, rows in eps.items():
        rows.sort(key=lambda x: x[0])
        sids = [r[0] for r in rows]
        if sids != list(range(sids[0], sids[0] + len(sids))) or len(rows) < 2:
            continue
        apps, et = [], []
        for sid, act, app, sd in rows:
            nodes = ap.parse_nodes(sd) if act.get("name") in ("click", "long_press") else []
            e, c, is_click, mapped = ap.tok_pair(act, app, nodes)
            apps.append(app or "_")
            et.append(e)
            if is_click:
                ntot += 1
                nmap += mapped
        elem_seqs[eid] = (apps, et)
    rate = nmap / max(1, ntot)
    print(f"episodes: {len(elem_seqs)} | mapping rate {rate:.3f}")
    assert set(elem_seqs) == set(side), "episode set mismatch with the frozen point table"

    # counts accumulate val episodes only; app_ep likewise counts val only
    G = ap.Backoff()
    app_ep = defaultdict(int)
    for eid, (apps, toks) in elem_seqs.items():
        if side[eid] != "val":
            continue
        A = ["_", "_"] + apps
        T = [BOS, BOS] + toks
        app_ep[apps[0]] += 1
        for i in range(2, len(T)):
            G.add(A[i], T[i - 2], T[i - 1], T[i])

    recs = []
    n_out = defaultdict(int)
    for eid in sorted(elem_seqs):
        apps, toks = elem_seqs[eid]
        is_val = side[eid] == "val"
        A = ["_", "_"] + apps
        T = [BOS, BOS] + toks
        if is_val:  # LOEO-within-val
            for i in range(2, len(T)):
                G.sub(A[i], T[i - 2], T[i - 1], T[i])
        for i in range(2, len(T)):
            gold = T[i:i + K_MAX]
            if not gold:
                break
            roll = G.roll(A[i], T[i - 2], T[i - 1], K_MAX)
            pred = [a for a, _ in roll]
            ctx3 = sum(v for v in G.c3.get((A[i], T[i - 2], T[i - 1]), {}).values() if v > 0)
            ctx2 = sum(v for v in G.c2.get((A[i], T[i - 1]), {}).values() if v > 0)
            recs.append({
                "episode": eid, "app": A[i], "pos": i - 2, "ep_len": len(toks),
                "gold_len": len(gold), "ctx3": ctx3, "ctx2": ctx2,
                "m": {"pred": pred,
                      "step_conf": [round(c, 4) for _, c in roll],
                      "D_skip": scale.prefix_cov(pred, gold, False),
                      "D_strict": scale.prefix_cov(pred, gold, True)},
                "split": side[eid],
            })
            n_out[side[eid]] += 1
        if is_val:
            for i in range(2, len(T)):
                G.add(A[i], T[i - 2], T[i - 1], T[i])

    assert dict(n_out) == dict(orig_counts), f"point-count mismatch: {dict(n_out)} vs {dict(orig_counts)}"
    with REFIT_PTS.open("w") as w:
        for r in recs:
            r["app_ep"] = app_ep.get(r["app"], 0)
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"refit point table: {len(recs)} points (val {n_out['val']} / test {n_out['test']}, "
          f"split-aligned with the frozen table) -> {REFIT_PTS.name}")


def load_points_refit(scale_name):
    """Reuse all of ac_run.load_points' feature logic, only swapping the input
    file (symlink view, zero change to frozen code)."""
    view = RES / "_refit_view"
    view.mkdir(exist_ok=True)
    link = view / "ac11_points.jsonl"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(REFIT_PTS)
    orig = s7.RES
    try:
        s7.RES = view
        return s7.load_points(scale_name)
    finally:
        s7.RES = orig


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--scale", default="skip", choices=["skip", "strict"])
    ap_.add_argument("--test", action="store_true")
    args = ap_.parse_args()
    tag = f"ac_{args.scale}_refit"

    if not REFIT_PTS.exists():
        build_refit_points()
    pts, feat_keys = load_points_refit(args.scale)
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
    strata = s7.strata_report(val, tst, nets_by)
    dump, rep_items = L.frozen_outputs(tst, Ks_by, h_te, p4_cfgs,
                                       extra_fields=("slice", "gold_len"))
    with (RES / f"points_dump_{tag}.jsonl").open("w") as w:
        for row in dump:
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"config": cfg, "frozen_test": tbl, "gates": gates, "strata": strata,
              "report_items": rep_items}
    (RES / f"test_report_{tag}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n=== FROZEN TEST (AndroidControl {args.scale} REFIT) ===")
    print(json.dumps(tbl, indent=1))
    print("GATES:", json.dumps(gates, ensure_ascii=False))


if __name__ == "__main__":
    main()

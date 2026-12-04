#!/usr/bin/env python3
"""Machine-generated result tables (the only number source = the frozen test
reports + points files under results/).

Writes results/tables.md:
  T1 three-domain main table (method x domain, net[CI] + IR)   -> paper Table "main"
  T2 gates and paired differences (P2/P4)                      -> paper Table "gates"
  T3 CASAS 2x2
  T4 threshold recession + FingerTip feature-tier ablation     -> paper Table "recession"
  T5 predictor-quality axis (P(D>=1)/AUC/ECE, frozen-test descriptive)
  T6 oracle capture rate
  T7 strata excerpt
LaTeX tabular blocks (booktabs) accompany each. Usage: python3 tables.py
"""
import json

import config

RES = config.RESULTS

CELLS = {
    "ft": ("FingerTip", "ft_test_report.json"),
    "casas": ("CASAS", "casas_test_report_room_trans_strict.json"),
    "ac": ("AndroidControl", "test_report_ac_skip.json"),
}
AUX_CELLS = {
    "casas_rt_skip": "casas_test_report_room_trans_skip.json",
    "casas_act_strict": "casas_test_report_activity_strict.json",
    "casas_act_skip": "casas_test_report_activity_skip.json",
    "ac_strict": "test_report_ac_strict.json",
}
ROWS = [("save_h", "SAVE-H (ours)"), ("direct_reward", "Direct reward $\\hat r(K|x)$"),
        ("gate_fixedK", "Learned gate + fixed $K$"), ("platt_product", "Platt + product rule"),
        ("save_p", "SAVE-P (raw-confidence proxy)"),
        ("strong_gateK", "Step-conf gate + fixed $K$"), ("aggconf_1", "AggConf-1"),
        ("aggconf_full", "AggConf-full"), ("flat1", "Flat-$K{=}1$"),
        ("flat2", "Flat-$K{=}2$"), ("flat3", "Flat-$K{=}3$"), ("always", "Always-act"),
        ("oracle", "Oracle (upper bound)")]


def load(fp):
    return json.load(open(RES / fp))


def fmt(v):
    return f"{v['net']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]"


def ece_stats(recs):
    ys, cs = [], []
    for r in recs:
        sc = r.get("step_conf") or (r.get("m") or {}).get("step_conf") or []
        if not sc:
            continue
        cs.append(sc[0])
        D = r.get("D")
        ys.append(1.0 if D >= 1 else 0.0)
    n = len(ys)
    acc = sum(ys) / n
    # AUC
    pairs = sorted(zip(cs, ys))
    auc_n1 = sum(ys)
    auc_n0 = n - auc_n1
    rank_sum = 0.0
    idx = 0
    while idx < len(pairs):
        j = idx
        while j < len(pairs) and pairs[j][0] == pairs[idx][0]:
            j += 1
        avg_rank = (idx + j - 1) / 2 + 1
        for k in range(idx, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        idx = j
    auc = (rank_sum - auc_n1 * (auc_n1 + 1) / 2) / max(auc_n1 * auc_n0, 1)
    # ECE (confidence-weighted, 10 bins)
    csum = [[0.0, 0.0, 0] for _ in range(10)]
    for c, y in zip(cs, ys):
        b = min(9, int(c * 10))
        csum[b][0] += c
        csum[b][1] += y
        csum[b][2] += 1
    ece = sum(abs(cc / m - hh / m) * m for cc, hh, m in csum if m) / n
    return n, acc, auc, ece


def main():
    reps = {k: load(fp) for k, (_, fp) in CELLS.items()}
    out = ["# tables.md -- machine-generated from the frozen test reports", ""]

    # ---- T1 ----
    out += ["## T1 three-domain main table (c_undo=1, cluster bootstrap 95% CI, IR=intervention rate)", ""]
    hdr = "| method | " + " | ".join(f"{CELLS[k][0]} net [CI] / IR" for k in CELLS) + " |"
    out += [hdr, "|" + "---|" * 4]
    for key, label in ROWS:
        cells = []
        for k in CELLS:
            v = reps[k]["frozen_test"][key]
            cells.append(f"{fmt(v)} / {v['act']:.2f}")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    uncap = [reps[k]["frozen_test"]["save_h_uncap"] for k in CELLS]
    out.append("| SAVE-H uncapped $\\bar K{=}4$ (report) | "
               + " | ".join(f"{fmt(v)} / {v['act']:.2f}" for v in uncap) + " |")
    out.append("")

    # ---- T2 ----
    out += ["## T2 gates and paired differences", ""]
    out += ["| domain | P2 opponent | P2 paired diff [CI] | P4 c=0.5 | P4 c=2 | verdict |",
            "|---|---|---|---|---|---|"]
    verdict = {"ft": "Tier-1", "casas": "Tier-1", "ac": "External-flip"}
    for k in CELLS:
        g = reps[k]["gates"]
        p4 = g.get("P4_detail", {})
        out.append(f"| {CELLS[k][0]} | {g['P2_vs']} | {g['P2_diff'][0]:+.4f} "
                   f"[{g['P2_diff'][1]:+.4f},{g['P2_diff'][2]:+.4f}] | "
                   f"{p4.get('0.5', {}).get('diff', float('nan')):+.4f} | "
                   f"{p4.get('2.0', {}).get('diff', float('nan')):+.4f} | {verdict[k]} |")
    out.append("")

    # ---- T3 CASAS 2x2 ----
    out += ["## T3 CASAS 2x2 (SAVE-H net[CI] / strongest external opponent net)", ""]
    grid = {"G1 x strict (main)": reps["casas"], "G1 x skip": load(AUX_CELLS["casas_rt_skip"]),
            "G0 x strict": load(AUX_CELLS["casas_act_strict"]),
            "G0 x skip": load(AUX_CELLS["casas_act_skip"])}
    out += ["| cell | SAVE-H | strongest external | P2 diff [CI] | all gates |",
            "|---|---|---|---|---|"]
    for name, r in grid.items():
        g = r["gates"]
        bx = g["P2_vs"]
        out.append(f"| {name} | {fmt(r['frozen_test']['save_h'])} | {bx} "
                   f"{r['frozen_test'][bx]['net']:+.3f} | {g['P2_diff'][0]:+.4f} "
                   f"[{g['P2_diff'][1]:+.4f},{g['P2_diff'][2]:+.4f}] | "
                   f"{'all' if g['TIER1'] else 'see uncapped note'} |")
    out.append("")

    # ---- T4 recession ----
    out += ["## T4 threshold recession + FingerTip feature-tier ablation", ""]
    cfgs = {"FingerTip": load("ft_frozen_config.json"),
            "CASAS (main)": load("casas_cfg_room_trans_strict.json"),
            "AC (main)": load("cfg_ac_skip.json")}
    out += ["| domain | SAVE-P empirical tau* | SAVE-H selected threshold | theory theta | "
            "c=2 selected threshold | theory theta(2) |",
            "|---|---|---|---|---|---|"]
    for name, c in cfgs.items():
        out.append(f"| {name} | {c['save_p']['tau']} | {c['save_h']['t']} | 0.5 | "
                   f"{c['p4_cfgs']['2.0']['save_h_t']} | 0.667 |")
    ftd = cfgs["FingerTip"]["save_h_diag"]
    out += ["", "FingerTip feature tiers (best family, OOF val net): "
            + " / ".join(f"tier{t}: {max(v['val_net'] for k, v in ftd.items() if k.startswith(f'tier{t}')):.4f}"
                         for t in (1, 2, 3, 4)), ""]

    # ---- T5 predictor-quality axis ----
    out += ["## T5 predictor-quality axis (frozen test: n / P(D>=1) / AUC(c1->hit1) / ECE)", ""]
    srcs = {
        "FingerTip (trained LLM actor)":
            [json.loads(l) for l in open(RES / "ft_points.jsonl") if '"split": "test"' in l],
    }
    cs_recs = []
    for l in open(RES / "casas11_points_room_trans.jsonl"):
        r = json.loads(l)
        if r["split"] == "test":
            cs_recs.append({"step_conf": r["own"]["step_conf"], "D": r["own"]["D_strict"]})
    srcs["CASAS (per-home Markov)"] = cs_recs
    ac_recs = []
    for l in open(RES / "ac11_points.jsonl"):
        r = json.loads(l)
        if r["split"] == "test":
            ac_recs.append({"step_conf": r["m"]["step_conf"], "D": r["m"]["D_skip"]})
    srcs["AndroidControl (count model)"] = ac_recs
    out += ["| base | n | P(D>=1) | AUC | ECE |", "|---|---|---|---|---|"]
    for name, recs in srcs.items():
        n, acc, auc, ece = ece_stats(recs)
        out.append(f"| {name} | {n} | {acc:.3f} | {auc:.3f} | {ece:.3f} |")
    out.append("")

    # ---- T6 oracle capture rate ----
    out += ["## T6 oracle capture rate (SAVE-H net / oracle net)", ""]
    for k in CELLS:
        t = reps[k]["frozen_test"]
        out.append(f"- {CELLS[k][0]}: {t['save_h']['net']:.4f} / {t['oracle']['net']:.4f} "
                   f"= **{t['save_h']['net'] / t['oracle']['net'] * 100:.1f}%**")
    out.append("")

    # ---- T7 strata ----
    out += ["## T7 strata (save_h vs save_p / gate / direct, main configuration per domain)", ""]
    for k in CELLS:
        out.append(f"### {CELLS[k][0]}")
        for cell, d in reps[k]["strata"].items():
            out.append(f"- {cell} (n={d['n']}): save_h {d['save_h']:+.4f} | "
                       f"save_p {d.get('save_p', float('nan')):+.4f} | "
                       f"gate {d['gate_fixedK']:+.4f} | direct {d['direct_reward']:+.4f}")
        out.append("")

    (RES / "tables.md").write_text("\n".join(out))
    print(f"-> results/tables.md ({len(out)} lines)")


if __name__ == "__main__":
    main()

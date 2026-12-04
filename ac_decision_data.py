#!/usr/bin/env python3
"""AndroidControl decision-point table: element-level token + count predictor +
deployment features + half split.

Token stream / parsing / predictor come from ac_predictor (imported, not copied);
this script side-records features on the build loop and adds the split.
Predictor protocol: leave-one-episode-out global counts (all methods share one
predictor; only the decision layer's learning/selection is split into val/test),
declared honestly, not treated as the decision layer's own train/test split.
D label: scale_seq.prefix_cov, two scales (element tokens exact-equal). Main
scale = skip, strict also recorded. Split: within an app, halved by
(episode, step) order.
Output results/ac11_points.jsonl. CPU-only. Usage: python3 ac_decision_data.py
"""
import json
from collections import defaultdict

import ac_predictor as ap
import config
import scale_seq as scale

RES = config.RESULTS
K_MAX = ap.K_MAX
BOS = ap.BOS


def main():
    RES.mkdir(exist_ok=True)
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
    print(f"episodes: {len(elem_seqs)} | mapping rate {nmap / max(1, ntot):.3f}")

    G = ap.Backoff()
    app_ep = defaultdict(int)
    for eid, (apps, toks) in elem_seqs.items():
        A = ["_", "_"] + apps
        T = [BOS, BOS] + toks
        app_ep[apps[0]] += 1
        for i in range(2, len(T)):
            G.add(A[i], T[i - 2], T[i - 1], T[i])

    recs = []
    for eid in sorted(elem_seqs):
        apps, toks = elem_seqs[eid]
        A = ["_", "_"] + apps
        T = [BOS, BOS] + toks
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
                "gold_len": len(gold),
                "ctx3": ctx3, "ctx2": ctx2,
                "m": {"pred": pred,
                      "step_conf": [round(c, 4) for _, c in roll],
                      "D_skip": scale.prefix_cov(pred, gold, False),
                      "D_strict": scale.prefix_cov(pred, gold, True)},
            })
        for i in range(2, len(T)):
            G.add(A[i], T[i - 2], T[i - 1], T[i])

    # split: assign whole episodes to one side (prevent same-episode leakage
    # across val/test); within the "majority app" group, split at the point-count
    # midpoint by eid order. Each point's bootstrap cluster is still its own app.
    ep_pts = defaultdict(int)
    ep_majapp = {}
    for r in recs:
        ep_pts[r["episode"]] += 1
    for eid, (apps, _) in elem_seqs.items():
        if eid in ep_pts:
            ep_majapp[eid] = max(set(apps), key=apps.count)
    side = {}
    grp = defaultdict(list)
    for eid in sorted(ep_pts):
        grp[ep_majapp[eid]].append(eid)
    for app, eids in grp.items():
        tot = sum(ep_pts[e] for e in eids)
        run = 0
        for e in eids:
            side[e] = "val" if run < tot / 2 else "test"
            run += ep_pts[e]
    n_val = n_test = 0
    with open(RES / "ac11_points.jsonl", "w") as w:
        for r in recs:
            r["split"] = side[r["episode"]]
            r["app_ep"] = app_ep.get(r["app"], 0)
            n_val += r["split"] == "val"
            n_test += r["split"] == "test"
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"decision points {len(recs)} | val {n_val} / test {n_test} | app groups {len(grp)}")


if __name__ == "__main__":
    main()

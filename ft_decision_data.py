#!/usr/bin/env python3
"""FingerTip decision-point table: programmatic prefix-match D label +
deployment-available features + per-user chronological half split.

Input  = results/pred_pstep.shard*.jsonl (the T arm carries step_conf), produced
         by the predictor pipeline (s2_predict; copy pred.shard* -> pred_pstep.shard*),
         plus results/train.jsonl (retrieval-history source; every train episode
         of a user precedes that user's test episodes).
Scoring uses scale_ft.steps / scale_ft.prefix_cov -> D = prefix-match depth.
Split: each user's test points are halved by timestamp, earlier half -> val,
later half -> test (frozen). An odd median point goes to val.
Features are all deployment-available (never look at gold): step_conf family /
loop repetition / online repeatability retrieval (vs train history) / app frequency.
Per-user calibration EWMA is computed past-only at run time in ft_run (not written
here, to prevent misuse).

Output results/ft_points.jsonl. CPU-only. Usage: python3 ft_decision_data.py
"""
import ast
import glob
import json
import re
from collections import Counter, defaultdict

import config
import scale_ft as scale

RES = config.RESULTS
K_MAX = 4

_tok = re.compile("[" + chr(0x4e00) + "-" + chr(0x9fff) + "]|[a-zA-Z0-9]+")  # CJK char or ASCII word


def toks(s):
    return set(_tok.findall((s or "").lower()))


def page_toks(page):
    t = set()
    for el in page or []:
        t |= toks(el)
    return t


def main():
    RES.mkdir(exist_ok=True)
    # --- train history index (retrieval-feature source; train precedes test) ---
    hist = defaultdict(list)   # (user, appname) -> [(page_tok_set, gold_steps)]
    hist_user = defaultdict(int)   # user -> n train episodes
    for l in open(RES / "train.jsonl"):
        r = json.loads(l)
        try:
            g = ast.literal_eval(r["gold"]) if isinstance(r["gold"], str) else r["gold"]
        except (ValueError, SyntaxError):
            g = []
        hist[(r["user"], r["appname"])].append((page_toks(r.get("page")), g))
        hist_user[r["user"]] += 1
    app_freq = defaultdict(int)   # appname -> n train episodes (all users)
    for (u, a), lst in hist.items():
        app_freq[a] += len(lst)

    def arm_deriv(pred, page, pt, top_eps):
        """Per-arm derived quantities: loop / grounding / action type /
        retrieval-action agreement (per step)."""
        plen = len(pred)
        seen_steps, rep_prefix, reps = set(), [], 0
        for p in pred[:K_MAX]:
            key = (p[0], p[1])
            if key in seen_steps:
                reps += 1
            seen_steps.add(key)
            rep_prefix.append(reps)
        is_rep_prev = [0] + [1 if pred[i] == pred[i - 1] else 0
                             for i in range(1, min(plen, K_MAX))]
        pt_page = [toks(el) for el in (page or [])]
        on_page, verb, retr_act = [], [], []
        for i, p in enumerate(pred[:K_MAX]):
            verb.append((p[0] or "").strip().lower())
            if i == 0:
                ct = toks(p[1])
                bj = 0.0
                for et in pt_page:
                    un = len(ct | et)
                    if un:
                        bj = max(bj, len(ct & et) / un)
                on_page.append(round(bj, 3))
            else:
                on_page.append(-1.0)
            # retrieval-action agreement: step i of the top-3 similar history
            # episodes vs the predicted step i (content Jaccard)
            best = 0.0
            ct = toks(p[1])
            for _, g in top_eps:
                if i < len(g) and g[i] and len(g[i]) > 1:
                    gt = toks(g[i][1])
                    un = len(ct | gt)
                    if un:
                        best = max(best, len(ct & gt) / un)
            retr_act.append(round(best, 3))
        return {"plen": plen, "rep_prefix": rep_prefix, "is_rep_prev": is_rep_prev,
                "on_page": on_page, "verb": verb, "retr_act": retr_act}

    recs = []
    for f in sorted(glob.glob(str(RES / "pred_pstep.shard*.jsonl"))):
        recs += [json.loads(l) for l in open(f)]
    assert len(recs) == 3416, len(recs)

    # --- per-user chronological half split ---
    by_user = defaultdict(list)
    for r in recs:
        ts = r["ep"].split("/")[-1]
        by_user[r["user"]].append((ts, r))
    split_of = {}
    for u, lst in by_user.items():
        lst.sort(key=lambda x: x[0])
        n_val = (len(lst) + 1) // 2   # odd median goes to val
        for i, (ts, r) in enumerate(lst):
            split_of[id(r)] = "val" if i < n_val else "test"

    out_fp = RES / "ft_points.jsonl"
    n_val = n_test = 0
    with out_fp.open("w") as out:
        for r in recs:
            gold = [list(g) for g in r["gold"]]
            # online repeatability retrieval (current page vs this user's train
            # history) + top-3 episode (for the action-agreement feature)
            pt = page_toks(r.get("page"))
            scored = []
            for h, g in hist.get((r["user"], r["appname"]), []):
                un = len(pt | h)
                scored.append((len(pt & h) / un if un else 0.0, g))
            scored.sort(key=lambda x: -x[0])
            sims = [s for s, _ in scored]
            retr_top1 = sims[0] if sims else 0.0
            retr_top3 = sum(sims[:3]) / min(3, len(sims)) if sims else 0.0
            top_eps = [(s, g) for s, g in scored[:3]]

            arms = {}
            for arm_name in ("A", "B", "T"):
                a = r.get(arm_name)
                if not a:
                    continue
                pred = scale.steps(a["pred"])
                arms[arm_name] = {
                    "D": scale.prefix_cov(pred, gold),
                    "conf": a["conf"], "step_conf": (a.get("step_conf") or [])[:K_MAX],
                    **arm_deriv(pred, r.get("page"), pt, top_eps),
                }

            split = split_of[id(r)]
            if split == "val":
                n_val += 1
            else:
                n_test += 1
            t = arms["T"]
            out.write(json.dumps({
                "ep": r["ep"], "user": r["user"], "appname": r["appname"],
                "ts": r["ep"].split("/")[-1], "split": split,
                "isim": r["isim"], "n_hist": r["n_hist"], "gold_len": r["gold_len"],
                "plen": t["plen"], "conf": t["conf"], "step_conf": t["step_conf"],
                "D": t["D"],
                "rep_prefix": t["rep_prefix"], "is_rep_prev": t["is_rep_prev"],
                "on_page": t["on_page"], "verb": t["verb"], "retr_act": t["retr_act"],
                "aux_arms": {k: v for k, v in arms.items() if k != "T"},
                "retr_top1": round(retr_top1, 4), "retr_top3": round(retr_top3, 4),
                "n_same_app": len(sims), "n_user_train": hist_user.get(r["user"], 0),
                "app_freq": app_freq.get(r["appname"], 0),
            }, ensure_ascii=False) + "\n")

    print(f"ft_points.jsonl: {n_val} val / {n_test} test (total {n_val + n_test})")
    # integrity: every user has non-empty halves
    cnt = defaultdict(lambda: [0, 0])
    for l in open(out_fp):
        r = json.loads(l)
        cnt[r["user"]][0 if r["split"] == "val" else 1] += 1
    bad = {u: c for u, c in cnt.items() if c[0] == 0 or c[1] == 0}
    print(f"users {len(cnt)}, users with an empty half: {len(bad)} {dict(list(bad.items())[:5])}")
    # D distribution
    dd = Counter()
    for l in open(out_fp):
        dd[json.loads(l)["D"]] += 1
    print("D distribution:", dict(sorted(dd.items())))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""AndroidControl episodes -> discrete action-token sequences + task/app-
conditioned count predictor -> ac_pstep.jsonl.

Reuses the same back-off Markov (casas_predictor.Backoff); the only difference is
the token stream. Two granularities: the main one is semantic element-level
(a click token = the a11y-tree element text / content_description the tap lands
on); the coarse control is pure action_type. Predictor context = (app, prev2,
prev), no own/pop (decision-layer only), leave-one-episode-out.
CPU-only. Usage: python3 ac_predictor.py
"""
import glob
import json
import re
import sys
from collections import defaultdict

import pyarrow.parquet as pq

import config
from casas_predictor import Backoff   # same back-off Markov predictor

DATA = config.AC_DIR
RES = config.RESULTS
K_MAX = 4
GRID_W, GRID_H = 1080, 2400
BOS = "<bos>"


def parse_nodes(sd):
    """Extract nodes from a11y proto text: bounds_in_screen +
    text / content_description / class_name (line scan)."""
    nodes = []; cur = None; inb = False; b = None
    for line in sd.splitlines():
        s = line.strip()
        if s.startswith("nodes {"):
            cur = {"t": None, "cd": None, "cls": None, "b": None}; nodes.append(cur); inb = False
        elif s.startswith("bounds_in_screen {"):
            inb = True; b = {"left": 0, "top": 0, "right": 0, "bottom": 0}
        elif inb and s == "}":
            if cur is not None:
                cur["b"] = b
            inb = False
        elif inb:
            m = re.match(r'(left|top|right|bottom):\s*(\d+)', s)
            if m:
                b[m.group(1)] = int(m.group(2))
        elif s.startswith('text:'):
            m = re.match(r'text:\s*"(.*)"\s*$', s)
            if m and cur is not None and not cur["t"]:
                cur["t"] = m.group(1)
        elif s.startswith('content_description:'):
            m = re.match(r'content_description:\s*"(.*)"\s*$', s)
            if m and cur is not None and not cur["cd"]:
                cur["cd"] = m.group(1)
        elif s.startswith('class_name:'):
            m = re.match(r'class_name:\s*"(.*)"\s*$', s)
            if m and cur is not None and not cur["cls"]:
                cur["cls"] = m.group(1)
    return nodes


def norm(s):
    return re.sub(r'\s+', ' ', str(s)).strip().lower()[:30]


def tok_elem_click(name, x, y, nodes):
    """Which labeled minimal element the tap lands on -> semantic token; fall
    back to class; fall back to grid. Returns (token, mapped_bool)."""
    best = None; besta = None
    for nd in nodes:
        b = nd["b"]
        if not b:
            continue
        if b["left"] <= x <= b["right"] and b["top"] <= y <= b["bottom"]:
            lbl = nd["t"] or nd["cd"]
            if lbl:
                area = (b["right"] - b["left"]) * (b["bottom"] - b["top"])
                if besta is None or area < besta:
                    besta = area; best = norm(lbl)
    if best:
        return f"{name}:{best}", True
    bc = None; bca = None
    for nd in nodes:
        b = nd["b"]
        if not b or not nd["cls"]:
            continue
        if b["left"] <= x <= b["right"] and b["top"] <= y <= b["bottom"]:
            area = (b["right"] - b["left"]) * (b["bottom"] - b["top"])
            if bca is None or area < bca:
                bca = area; bc = nd["cls"].split(".")[-1]
    if bc:
        return f"{name}#{bc}", False
    gx = min(3, int(x / (GRID_W / 4))); gy = min(5, int(y / (GRID_H / 6)))
    return f"{name}@{gx},{gy}", False


def tok_pair(act, app, nodes):
    """Returns (elem_token, coarse_token, is_click, mapped). coarse = pure
    action_type (the coarse-granularity control)."""
    name = act.get("name", ""); p = act.get("parameters", {}) or {}
    if name in ("click", "long_press"):
        x = p.get("x", 0); y = p.get("y", 0)
        et, mp = tok_elem_click(name, x, y, nodes)
        return et, name, True, mp
    if name == "scroll":
        return f"scroll:{p.get('direction', '')}", "scroll", False, True
    if name == "open_app":
        return f"open_app:{norm(p.get('app_name', ''))}", "open_app", False, True
    if name == "input_text":
        return "input_text", "input_text", False, True
    return (name or "unknown"), (name or "unknown"), False, True


def load_episodes():
    eps = defaultdict(list)
    for f in sorted(glob.glob(str(DATA / "train-*.parquet"))):
        for r in pq.read_table(f).to_pylist():
            d = {m["role"]: m["content"] for m in r["messages"]}
            asst = d.get("assistant", "").replace("!FUNCTIONCALL", "").strip()
            try:
                act = json.loads(asst)
            except Exception:
                continue
            eps[r["episode_id"]].append((r["step_id"], act, d.get("active_application", "") or "",
                                         d.get("screen_description", "") or ""))
    return eps


def build_stream(seqs, key, out_fp):
    """seqs: {eid:(apps, toks)}; global Backoff + leave-one-episode-out roll -> jsonl."""
    G = Backoff()
    for eid, (apps, toks) in seqs.items():
        A = ["_", "_"] + apps; T = [BOS, BOS] + toks
        for i in range(2, len(T)):
            G.add(A[i], T[i - 2], T[i - 1], T[i])
    nw = 0
    with open(out_fp, "w") as w:
        for eid, (apps, toks) in seqs.items():
            A = ["_", "_"] + apps; T = [BOS, BOS] + toks
            for i in range(2, len(T)):
                G.sub(A[i], T[i - 2], T[i - 1], T[i])
            for i in range(2, len(T)):
                gold = T[i:i + K_MAX]
                if not gold:
                    break
                roll = G.roll(A[i], T[i - 2], T[i - 1], K_MAX)
                rec = {"episode": eid, "app": A[i], "slice": "all", "gold": gold,
                       "m": {"pred": [a for a, _ in roll], "step_conf": [round(c, 4) for _, c in roll]}}
                w.write(json.dumps(rec, ensure_ascii=False) + "\n"); nw += 1
            for i in range(2, len(T)):
                G.add(A[i], T[i - 2], T[i - 1], T[i])
    return nw


def main(limit=None):
    RES.mkdir(exist_ok=True)
    eps = load_episodes()
    elem_seqs = {}; coarse_seqs = {}
    nmap = ntot = 0
    items = list(eps.items())
    if limit:
        items = items[:limit]
    for eid, rows in items:
        rows.sort(key=lambda x: x[0])
        sids = [r[0] for r in rows]
        if sids != list(range(sids[0], sids[0] + len(sids))):  # contiguous only
            continue
        if len(rows) < 2:
            continue
        apps = []; et = []; ct = []
        for sid, act, app, sd in rows:
            nodes = parse_nodes(sd) if act.get("name") in ("click", "long_press") else []
            e, c, is_click, mapped = tok_pair(act, app, nodes)
            apps.append(app or "_"); et.append(e); ct.append(c)
            if is_click:
                ntot += 1; nmap += mapped
        elem_seqs[eid] = (apps, et); coarse_seqs[eid] = (apps, ct)
    print(f"episodes used (contiguous, >=2): {len(elem_seqs)}  | "
          f"click element mapping rate: {nmap / max(1, ntot):.3f} (n_click={ntot})")
    n1 = build_stream(elem_seqs, "elem", RES / "ac_pstep.jsonl")
    n2 = build_stream(coarse_seqs, "coarse", RES / "ac_pstep_coarse.jsonl")
    vocab_e = len({t for _, ts in elem_seqs.values() for t in ts})
    vocab_c = len({t for _, ts in coarse_seqs.values() for t in ts})
    print(f"[element] decision points={n1} vocab={vocab_e} -> ac_pstep.jsonl")
    print(f"[coarse action_type] decision points={n2} vocab={vocab_c} -> ac_pstep_coarse.jsonl")


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(lim)

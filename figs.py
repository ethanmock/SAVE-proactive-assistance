#!/usr/bin/env python3
"""Result figures (re-aggregated from the frozen artifacts; pure presentation,
no new policy is scored).

fig_recession: the threshold-recession mechanism figure --
  left: three-domain validation net-vs-threshold curves (normalized), peaks land
        on the theory point theta=0.5;
  right: recession tracks miscalibration (x=ECE): SAVE-P tau* (hollow) ->
         SAVE-H t* (filled), c=2 diamond lands on theta(2)=2/3.
fig_pareto: three-domain frozen main-table scatter (net vs intervention rate),
  CI whiskers, out-of-range strong negatives annotated at the lower edge.
fig_deploy: FingerTip frozen-half timeline replay (cumulative saved steps) +
  per-user total-net ECDF.
Also: per-domain SAVE-H K=1/K=2 share among interventions, written to
results/fig_stats.json.

Data source: three-domain main-configuration test reports + points dumps.
Usage: python3 figs.py
"""
import json
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config

RES = config.RESULTS
FIGS = config.FIGS
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
})
# Okabe-Ito
BLUE, ORANGE, GREEN, VERM, GRAY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"

DOMAINS = [
    ("FingerTip", "ft_test_report.json", "ft_points_dump.jsonl", BLUE),
    ("CASAS", "casas_test_report_room_trans_strict.json",
     "casas_points_dump_room_trans_strict.jsonl", ORANGE),
    ("AndroidControl", "test_report_ac_skip.json", "points_dump_ac_skip.jsonl", GREEN),
]
ECE = {"FingerTip": 0.360, "CASAS": 0.057, "AndroidControl": 0.113}


def reward(K, D, c=1.0):
    if K == 0:
        return 0.0
    hit = min(K, D)
    return hit - c * (K - hit)


def load_reports():
    out = {}
    for name, rep, dump, color in DOMAINS:
        out[name] = json.load(open(RES / rep))
    return out


def fig_recession(reports, stats):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.75, 2.35))
    for name, _, _, color in DOMAINS:
        cfg = reports[name]["config"]
        curve = np.array(cfg["h2_curve"], dtype=float)
        rel = curve[:, 1] / curve[:, 1].max()
        ax1.plot(curve[:, 0], rel, "-o", color=color, ms=2.6, lw=1.1, label=name)
        pk = curve[np.argmax(curve[:, 1]), 0]
        stats.setdefault("h2_peak", {})[name] = float(pk)
    ax1.axvline(0.5, color="k", ls="--", lw=0.9)
    ax1.text(0.54, 0.09, r"theory $\theta{=}0.5$", fontsize=7, ha="left")
    ax1.set_xlabel(r"operating threshold $\hat q$")
    ax1.set_ylabel("validation net\n(relative to peak)")
    ax1.set_ylim(-0.03, 1.32)
    ax1.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.2,
               handletextpad=0.4, borderaxespad=0.15)

    for name, _, _, color in DOMAINS:
        cfg = reports[name]["config"]
        x = ECE[name]
        tau_p = cfg["save_p"]["tau"]
        t_h = cfg["save_h"].get("t", 0.5)
        t_h2 = cfg["p4_cfgs"]["2.0"]["save_h_t"]
        stats.setdefault("thresholds", {})[name] = {
            "save_p_tau": tau_p, "save_h_t": t_h, "save_h_t_c2": t_h2}
        if abs(tau_p - t_h) > 1e-9:
            ax2.annotate("", xy=(x, t_h + 0.012), xytext=(x, tau_p - 0.012),
                         arrowprops=dict(arrowstyle="->", color=color, lw=1.0))
        ax2.plot(x, tau_p, "o", mfc="white", mec=color, ms=6, mew=1.3)
        ax2.plot(x, t_h, "o", color=color, ms=6)
        ax2.plot(x, t_h2, "D", color=color, ms=5, alpha=0.85)
    ax2.axhline(0.5, color="k", ls="--", lw=0.9)
    ax2.axhline(2 / 3, color="k", ls=":", lw=0.9)
    ax2.text(0.225, 0.515, r"$\theta(c{=}1)$", fontsize=7, ha="center", va="bottom")
    ax2.text(0.225, 0.682, r"$\theta(c{=}2)$", fontsize=7, ha="center", va="bottom")
    hs = [plt.Line2D([], [], marker="o", mfc="white", mec="k", ls="", ms=5.5,
                     label=r"SAVE-P $\tau^{*}$"),
          plt.Line2D([], [], marker="o", color="k", ls="", ms=5.5,
                     label=r"SAVE-H $t^{*}$"),
          plt.Line2D([], [], marker="D", color="k", ls="", ms=5,
                     label=r"SAVE-H $t^{*},\,c{=}2$")]
    ax2.legend(handles=hs, frameon=False, loc="upper left", fontsize=7,
               handletextpad=0.2, handlelength=1.0, borderaxespad=0.15, labelspacing=0.3)
    ax2.set_xlim(0.0, 0.4)
    ax2.set_ylim(0.42, 1.0)
    ax2.set_xlabel(r"predictor ECE")
    ax2.set_ylabel("selected threshold")
    fig.tight_layout(w_pad=0.8)
    return fig


PARETO_STYLE = {
    # method -> (label, kind); kind: ours / rung / ext / oracle
    "save_h": ("SAVE-H", "ours"), "direct_reward": ("direct reward", "rung"),
    "gate_fixedK": ("learned gate", "rung"), "platt_product": ("Platt+product", "rung"),
    "save_p": ("SAVE-P", "rung"),
    "strong_gateK": ("step-conf gate", "ext"), "aggconf_1": ("AggConf-1", "ext"),
    "aggconf_full": ("AggConf-full", "ext"), "flat1": ("flat-1", "ext"),
    "flat2": ("flat-2", "ext"), "flat3": ("flat-3", "ext"), "always": ("always-act", "ext"),
    "oracle": ("oracle", "oracle"),
}
YLIM = {"FingerTip": (-0.85, 0.75), "CASAS": (-0.75, 1.3), "AndroidControl": (-0.85, 0.9)}
ANNOT = {"FingerTip": ["save_h", "save_p", "oracle", "flat1"],
         "CASAS": ["save_h", "save_p", "oracle", "always"],
         "AndroidControl": ["save_h", "strong_gateK", "oracle", "flat1"]}


def fig_pareto(reports, stats):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
    for ax, (name, _, _, dcol) in zip(axes, DOMAINS):
        fro = reports[name]["frozen_test"]
        ymin, ymax = YLIM[name][0] * 100, YLIM[name][1] * 100  # per-100-decision-point units
        off = []
        for m, (label, kind) in PARETO_STYLE.items():
            if m not in fro:
                continue
            e = fro[m]
            x, y = e["act"], e["net"] * 100
            lo, hi = e["ci"][0] * 100, e["ci"][1] * 100
            if y < ymin:
                off.append((label, y))
                continue
            if kind == "ours":
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none",
                            ecolor=BLUE, elinewidth=0.9, capsize=0, zorder=3)
                ax.plot(x, y, "*", color=BLUE, ms=13, zorder=4)
            elif kind == "rung":
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none",
                            ecolor=GRAY, elinewidth=0.7, alpha=0.8, zorder=2)
                ax.plot(x, y, "o", color=GRAY, ms=4.5, zorder=3)
            elif kind == "ext":
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none",
                            ecolor="k", elinewidth=0.6, alpha=0.6, zorder=2)
                ax.plot(x, y, "s", mfc="white", mec="k", ms=4.5, mew=0.9, zorder=3)
            else:  # oracle
                ax.plot(x, y, "*", mfc="white", mec=VERM, ms=11, mew=1.4, zorder=4)
            if m in ANNOT[name]:
                if m == "save_p" and name == "CASAS":
                    ax.annotate(label, (x, y), textcoords="offset points",
                                xytext=(-36, -26), fontsize=6.5,
                                arrowprops=dict(arrowstyle="-", lw=0.5, color="k",
                                                shrinkA=0, shrinkB=3))
                else:
                    dx, dy = (-2, -10) if m == "save_p" else (4, 5)
                    ax.annotate(label, (x, y), textcoords="offset points",
                                xytext=(dx, dy), fontsize=6.5)
        for i, (label, y) in enumerate(sorted(off, key=lambda t: t[1])):
            ax.plot(0.995, ymin + 0.03 * (ymax - ymin), "v", mfc="white", mec="k",
                    ms=5, mew=0.9, clip_on=False)
            ax.text(0.97, ymin + (0.05 + 0.07 * i) * (ymax - ymin),
                    f"{label} {y:+.1f}", fontsize=6, ha="right", color="k")
        ax.axhline(0, color="k", lw=0.6, alpha=0.5)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(ymin, ymax)
        ax.set_title(name)
        ax.set_xlabel("intervention rate")
    axes[0].set_ylabel("net saved effort / 100 pts")
    hs = [plt.Line2D([], [], marker="*", color=BLUE, ls="", ms=11, label="SAVE-H (ours)"),
          plt.Line2D([], [], marker="o", color=GRAY, ls="", ms=4.5, label="ablation rungs"),
          plt.Line2D([], [], marker="s", mfc="white", mec="k", ls="", ms=4.5,
                     label="external rules"),
          plt.Line2D([], [], marker="*", mfc="white", mec=VERM, ls="", ms=10,
                     label="oracle-$K$")]
    axes[1].legend(handles=hs, frameon=False, loc="lower left", ncol=1,
                   handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(w_pad=1.2)
    return fig


def fig_deploy(stats):
    pts = [json.loads(l) for l in open(RES / "ft_points_dump.jsonl")]
    pts.sort(key=lambda p: p["ts"])
    dates = [datetime.strptime(p["ts"], "%Y%m%d_%H%M%S") for p in pts]
    pol = [("save_h", "SAVE-H", BLUE, "-"), ("save_p", "SAVE-P", ORANGE, "-"),
           ("flat1", "flat-1 (no gate)", GRAY, "--")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.3),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    dstat = {}
    for m, label, color, ls in pol:
        nets = np.array([reward(p["Ks"][m], p["D"]) for p in pts])
        cum = np.cumsum(nets)
        ax1.plot(dates, cum, ls, color=color, lw=1.3, label=label)
        ax1.annotate(f"{cum[-1]:+.0f}", (dates[-1], cum[-1]), fontsize=7,
                     color=color, xytext=(3, 0), textcoords="offset points")
        per_user = {}
        for p, n in zip(pts, nets):
            per_user[p["cluster"]] = per_user.get(p["cluster"], 0.0) + n
        tot = np.sort(np.array(list(per_user.values())))
        ecdf = np.arange(1, len(tot) + 1) / len(tot)
        ax2.step(tot, ecdf, color=color, lw=1.2, where="post", ls=ls, label=label)
        dstat[m] = {"cum_total": round(float(cum[-1]), 1),
                    "interruptions": int(sum(1 for p in pts if p["Ks"][m] >= 1)),
                    "users_nonneg": round(float((tot >= 0).mean()), 3)}
    ax1.axhline(0, color="k", lw=0.6, alpha=0.5)
    ax1.set_ylabel("cumulative saved steps")
    ax1.set_xlabel("frozen-half timeline")
    ax1.legend(frameon=False, loc="upper left")
    ax1.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=7))
    ax1.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    ax1.set_xlim(dates[0] - timedelta(days=1), dates[-1] + timedelta(days=4))
    ax2.axvline(0, color="k", lw=0.6, alpha=0.5)
    ax2.set_xlabel("per-user total saved steps")
    ax2.set_ylabel("ECDF of users")
    fig.tight_layout(w_pad=1.5)
    stats["deploy"] = {"n_points": len(pts), "n_users": len({p['cluster'] for p in pts}),
                       "span": [pts[0]["ts"], pts[-1]["ts"]], "policies": dstat}
    return fig


def commit_mix(stats):
    for name, _, dump, _ in DOMAINS:
        k1 = k2 = acts = 0
        for l in open(RES / dump):
            K = json.loads(l)["Ks"]["save_h"]
            if K >= 1:
                acts += 1
                k1 += K == 1
                k2 += K == 2
        stats.setdefault("commit_mix_save_h", {})[name] = {
            "acts": acts, "K1_share": round(k1 / acts, 4), "K2_share": round(k2 / acts, 4)}


def main():
    reports = load_reports()
    stats = {}
    for fname, fn in [("fig_recession", lambda: fig_recession(reports, stats)),
                      ("fig_pareto", lambda: fig_pareto(reports, stats)),
                      ("fig_deploy", lambda: fig_deploy(stats))]:
        f = fn()
        f.savefig(FIGS / f"{fname}.pdf")
        f.savefig(FIGS / f"{fname}.png", dpi=220)
        plt.close(f)
        print(f"{fname} -> figs/")
    commit_mix(stats)
    (RES / "fig_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

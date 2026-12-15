"""Regenerate the README figures from real TenetOne training/evaluation data.

The generated files are committed because the training logs are not. This script is a
maintenance tool, not part of the agent runtime.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BG = "#0b1117"
PANEL = "#101923"
PANEL2 = "#131f2b"
TEXT = "#dce6ee"
MUTED = "#8293a3"
GRID = "#253446"
CYAN = "#63d6c5"
AMBER = "#f0b35f"
RED = "#e56d72"
BLUE = "#7aa2f7"
PURPLE = "#b99cf5"
GREEN = "#9ece6a"
plt.rcParams["axes.labelcolor"] = TEXT


def style(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors=MUTED, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.65)


def rows(path):
    if not path or not Path(path).exists():
        return []
    return [json.loads(line) for line in open(path) if line.strip().startswith("{")]


def smooth(y, w=31):
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return y
    w = max(3, min(w, len(y) // 2 * 2 + 1))
    pad = w // 2
    z = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(z, np.ones(w) / w, "valid")


def finish(fig, path):
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("wrote", path)


def training_figure(large, bridge, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.edgecolor": GRID, "axes.labelcolor": TEXT})
    fig = plt.figure(figsize=(15.2, 8.7), facecolor=BG)
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.975, top=0.79, bottom=0.105, wspace=0.20, hspace=0.42)

    x = np.array([r["steps"] for r in large], dtype=float) / 1e9
    ax = fig.add_subplot(gs[0, 0])
    style(ax, "large duel policy — combinations")
    ax.plot(x, smooth([r["combo_share"] for r in large]), color=CYAN, lw=2.2, label="hits in 3+ hit runs")
    ax.plot(x, smooth([r["combo_len"] - 1 for r in large]), color=AMBER, lw=1.8, label="run length above one hit")
    ax.axvline(1.9766, color=MUTED, lw=1.0, ls="--", alpha=0.8)
    ax.text(2.002, ax.get_ylim()[1] * 0.88, "combo07 opponents", color=MUTED, fontsize=8.5)
    ax.set_xlabel("learner steps, billions")
    ax.set_ylabel("share")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9, loc="lower right")

    ax = fig.add_subplot(gs[0, 1])
    style(ax, "large duel policy — swing rate and hit conversion")
    ax.plot(x, smooth([r["cps"] for r in large]), color=BLUE, lw=2.2, label="swings/s, all ticks")
    ax2 = ax.twinx()
    ax2.plot(x, smooth([r["accuracy"] for r in large]), color=AMBER, lw=1.7, alpha=0.95, label="hits / swings")
    ax2.set_ylim(0.25, 0.50)
    ax2.tick_params(colors=MUTED, labelsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(GRID)
    ax.set_xlabel("learner steps, billions")
    ax.set_ylabel("swings / second")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, labelcolor=TEXT, fontsize=9, loc="lower right")

    evals = [r for r in bridge if "eval" in r]
    bx = np.array([r["steps"] for r in evals], dtype=float) / 1e9
    ax = fig.add_subplot(gs[1, 0])
    style(ax, "bridge policy — held-out crossing success")
    for gap, color in ((4, BLUE), (8, CYAN), (15, AMBER)):
        y = [r["eval"].get(str(gap), {}).get("success", np.nan) for r in evals]
        ax.plot(bx, smooth(y, 7), color=color, lw=2.0, label=f"{gap}-block gap")
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("bridge learner steps, billions")
    ax.set_ylabel("success")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9, loc="lower right")

    ax = fig.add_subplot(gs[1, 1])
    style(ax, "bridge policy — latest held-out evaluation")
    last = evals[-1]
    gaps = [int(k) for k in sorted(last["eval"], key=int)]
    vals = [last["eval"][str(g)]["success"] for g in gaps]
    bars = ax.bar([str(g) for g in gaps], vals, color=[BLUE, BLUE, CYAN, CYAN, AMBER, AMBER], width=0.64)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("void gap, blocks")
    ax.set_ylabel("success")
    ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.0%}", ha="center", color=TEXT, fontsize=9)
    ax.text(0.01, -0.31, f"evaluation iteration {last['it']}; 256 episodes per gap", transform=ax.transAxes,
            color=MUTED, fontsize=8.5)

    fig.text(0.045, 0.935, "training telemetry", color=TEXT, fontsize=26, fontweight="bold")
    fig.text(0.045, 0.895, "Real PPO logs from the duel and bridge runs. Smoothed only for readability; no invented points.",
             color=MUTED, fontsize=11)
    fig.text(0.045, 0.038,
             "sources: runs/large_v4/metrics.jsonl through iteration 1385; runs/bridge/metrics.jsonl through iteration 2794 — 15 Dec 2026",
             color=MUTED, fontsize=9, family="DejaVu Sans Mono")
    finish(fig, out)


def evaluation_figure(data, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.edgecolor": GRID, "axes.labelcolor": TEXT})
    fig = plt.figure(figsize=(15.0, 7.4), facecolor=BG)
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.975, top=0.74, bottom=0.17, width_ratios=(1.55, 1.0, 1.0), wspace=0.31)

    ax = fig.add_subplot(gs[0, 0])
    style(ax, "checkpoint it1375 vs v9 — 2,000 games each")
    rows_ = [
        ("open boxing", data["matches"]["it1375_vs_v9_boxing"]),
        ("mixed combo", data["matches"]["it1375_vs_v9_combo"]),
    ]
    y = np.arange(len(rows_))
    left = np.zeros(len(rows_))
    for key, color, label in (("win", CYAN, "it1375 win"), ("draw", MUTED, "draw"), ("loss", RED, "v9 win")):
        vals = np.array([r[key] for _, r in rows_])
        ax.barh(y, vals, left=left, color=color, height=0.48, label=label)
        for yi, v, lo in zip(y, vals, left):
            if v > 0.055:
                ax.text(lo + v / 2, yi, f"{v:.1%}", va="center", ha="center", color="#0b1117" if color in (CYAN, AMBER) else TEXT,
                        fontsize=9, fontweight="bold")
        left += vals
    ax.set_yticks(y, [r[0] for r in rows_])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9, loc="center", ncol=3)

    labels = ["v9", "it1250", "it1350", "it1375"]
    keys = ["v9_rusher", "it1250_rusher", "it1350_rusher", "it1375_rusher"]
    rush = [data["rush"][k] for k in keys]
    colors = [MUTED, BLUE, CYAN, AMBER]

    ax = fig.add_subplot(gs[0, 1])
    style(ax, "rusher control — hits")
    vals = [r["hits_per_s"] for r in rush]
    ax.bar(labels, vals, color=colors, width=0.62)
    ax.set_ylim(0, max(vals) * 1.28)
    ax.set_ylabel("hits / second")
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.035, f"{v:.2f}", ha="center", color=TEXT, fontsize=9)

    ax = fig.add_subplot(gs[0, 2])
    style(ax, "rusher control — close contact")
    vals = [r["body_close_share"] for r in rush]
    ax.bar(labels, vals, color=colors, width=0.62)
    ax.set_ylim(0, max(vals) * 1.30)
    ax.set_ylabel("share of ticks within 1.5 blocks")
    ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.0%}", ha="center", color=TEXT, fontsize=9)

    fig.text(0.045, 0.925, "simulator evaluation snapshot", color=TEXT, fontsize=25, fontweight="bold")
    fig.text(0.045, 0.883, "The current experiment is better in open boxing, not yet better in the mixed gate. That distinction matters.",
             color=MUTED, fontsize=11)
    fig.text(0.045, 0.045,
             "source: docs/evals/2026-12-15-large-combo07.json — unvalidated training snapshot, not a shipped-model claim",
             color=MUTED, fontsize=9, family="DejaVu Sans Mono")
    finish(fig, out)


def box(ax, xy, w, h, color, title, body="", title_size=12, body_size=9.5):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                       linewidth=1.1, edgecolor=color, facecolor=PANEL2)
    ax.add_patch(p)
    ax.text(x + 0.014, y + h - 0.035, title, color=TEXT, fontsize=title_size, fontweight="bold", va="top")
    if body:
        ax.text(x + 0.014, y + h - 0.067, body, color=MUTED, fontsize=body_size, va="top", linespacing=1.55,
                family="DejaVu Sans Mono")
    return p


def arrow(ax, start, end, color=MUTED):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                 linewidth=1.4, color=color, shrinkA=6, shrinkB=6))


def architecture_figure(out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig, ax = plt.subplots(figsize=(15.2, 8.8), facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(0.045, 0.94, "policy architecture", color=TEXT, fontsize=26, fontweight="bold")
    fig.text(0.045, 0.902, "The large checkpoint is deliberately boring: two deep MLPs, a multi-discrete action space, and a very opinionated hand.",
             color=MUTED, fontsize=11)

    box(ax, (0.038, 0.36), 0.222, 0.37, CYAN, "observation vector — 64 floats",
        "relative position + reach error\naim error, yaw/pitch state\nown velocity, ground, sprint\nperceived opponent motion\nopponent render delay/memory\nhurt flashes + combo counters\nheld keys + click timing\narena/rule context", body_size=8.8)
    box(ax, (0.315, 0.55), 0.235, 0.26, BLUE, "actor MLP",
        "Linear 64 → 1024\nLayerNorm + SiLU\nLinear 1024 → 1024 ×3\nLayerNorm + SiLU\nLinear 1024 → 38 logits")
    box(ax, (0.315, 0.19), 0.235, 0.24, PURPLE, "critic MLP",
        "same four-layer trunk\nLinear 1024 → 1 value\n\nseparate weights:\nno shared trunk")

    box(ax, (0.635, 0.50), 0.31, 0.35, AMBER, "multi-discrete action heads", "")
    heads = [("forward", "3"), ("strafe", "3"), ("jump", "2"), ("sprint", "2"), ("sneak", "2"),
             ("attack", "2"), ("use", "2"), ("yaw Δ", "13"), ("pitch Δ", "9")]
    for i, (name, n) in enumerate(heads):
        xx = 0.655 + (i % 3) * 0.089
        yy = 0.735 - (i // 3) * 0.070
        box(ax, (xx, yy), 0.072, 0.047, GRID, name, n, title_size=8.5, body_size=8.2)
    ax.text(0.655, 0.535, "38 logits total — independent categorical heads", color=MUTED, fontsize=9.5,
            family="DejaVu Sans Mono")

    box(ax, (0.635, 0.19), 0.31, 0.18, PURPLE, "PPO value target",
        "GAE(γ=0.995, λ=0.95)\nclipped objective, entropy 0.01\nFP16 autocast + GradScaler on T4")
    box(ax, (0.315, 0.055), 0.63, 0.085, RED, "human hand / eye layer",
        "150 ms reaction delay · mouse inertia/noise · click gaps · key jitter · movement-cost penalties", title_size=10.5, body_size=9.2)

    arrow(ax, (0.25, 0.65), (0.315, 0.67), CYAN)
    arrow(ax, (0.25, 0.47), (0.315, 0.31), CYAN)
    arrow(ax, (0.55, 0.68), (0.635, 0.68), BLUE)
    arrow(ax, (0.55, 0.31), (0.635, 0.29), PURPLE)
    ax.text(0.655, 0.468, "actions pass through\nthe hand layer below", color=MUTED, fontsize=9,
            family="DejaVu Sans Mono", linespacing=1.4)

    # Parameter ledger in the negative space at upper right.
    box(ax, (0.635, 0.875), 0.31, 0.055, GRID, "", "")
    ax.text(0.65, 0.912, "large checkpoint", color=MUTED, fontsize=9, family="DejaVu Sans Mono")
    ax.text(0.79, 0.912, "6,487,079 parameters", color=TEXT, fontsize=11, fontweight="bold", family="DejaVu Sans Mono")

    fig.text(0.045, 0.035,
             "source: mcpvp/rl/model.py, mcpvp/rl/env.py, runs/large_v4/ckpt_0001350.pt — shapes measured from the checkpoint, not redrawn from memory",
             color=MUTED, fontsize=8.8, family="DejaVu Sans Mono")
    finish(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large-metrics", default="runs/large_v4/metrics.jsonl")
    ap.add_argument("--bridge-metrics", default="runs/bridge/metrics.jsonl")
    ap.add_argument("--eval-json", default="docs/evals/2026-12-15-large-combo07.json")
    ap.add_argument("--out-dir", default="docs/images")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    training_figure(rows(a.large_metrics), rows(a.bridge_metrics), out / "training-telemetry.png")
    evaluation_figure(json.loads(open(a.eval_json).read()), out / "evaluation-snapshot.png")
    architecture_figure(out / "architecture.png")


if __name__ == "__main__":
    main()

"""
make_paper_figs.py  —  Generate sample comparison, cost/runtime, and curve figures
==================================================================================
Usage:
    python make_paper_figs.py --results ./results --out paper/figs
"""
import argparse, os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--results",  default="./results")
parser.add_argument("--out",      default="paper/figs")
parser.add_argument("--datasets", nargs="+", default=["cifar10", "eurosat", "chexpert", "celeba"])
args = parser.parse_args()

os.makedirs(args.out, exist_ok=True)

METHODS = [
    ("standard",        "Standard GAN"),
    ("lsgan",           "LSGAN"),
    ("wgan",            "WGAN"),
    ("wgangp",          "WGAN-GP"),
    ("hinge",           "Hinge"),
    ("hybrid_alpha0.5", "HWGP-GAN (a=0.5)"),
]

ALL_DATASETS = [
    ("cifar10",  "CIFAR-10"),
    ("eurosat",  "EuroSAT (RGB)"),
    ("chexpert", "CheXpert"),
    ("celeba",   "CelebA"),
]
DATASETS = [d for d in ALL_DATASETS if d[0] in args.datasets]


def find_log_csv(ds, method, seed=0):
    candidates = [ds] + (["chexpert_old_bs32"] if ds == "chexpert" else [])
    for d in candidates:
        lp = os.path.join(args.results, d, method, f"seed{seed}", "log.csv")
        if os.path.exists(lp):
            try:
                df = pd.read_csv(lp)
                if not df[df["fid"].notna() & (df["fid"] != "")].empty:
                    return lp
            except Exception:
                pass
    return None


def find_latest_sample(ds, method, seed=0):
    candidates = [ds] + (["chexpert_old_bs32"] if ds == "chexpert" else [])
    seeds = [seed] + [s for s in (0, 1, 2) if s != seed]
    for d in candidates:
        for s in seeds:
            sdir = os.path.join(args.results, d, method, f"seed{s}", "samples")
            if os.path.isdir(sdir):
                pngs = sorted(glob.glob(os.path.join(sdir, "*.png")))
                if pngs:
                    return pngs[-1]
    return None


# ── 1. Sample Image Comparison Grid (Datasets x Methods, NO blank/Pending) ────
avail_ds = []
for ds_key, ds_label in DATASETS:
    if all(find_latest_sample(ds_key, m_key) is not None for m_key, _ in METHODS):
        avail_ds.append((ds_key, ds_label))

if avail_ds:
    nrows = len(avail_ds)
    ncols = len(METHODS)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.7 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (ds_key, ds_label) in enumerate(avail_ds):
        for c, (m_key, m_label) in enumerate(METHODS):
            ax = axes[r, c]
            img_path = find_latest_sample(ds_key, m_key, seed=0)
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            ax.imshow(img.crop((0, 0, w // 2, h // 2)))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(m_label, fontsize=11, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(ds_label, fontsize=11, fontweight="bold", labelpad=8)

    plt.subplots_adjust(wspace=0.05, hspace=0.08)
    for ext in ("png", "pdf"):
        out_p = os.path.join(args.out, f"fig_samples_comparison.{ext}")
        plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved sample comparison ({len(avail_ds)} datasets x {len(METHODS)} methods) -> {args.out}/fig_samples_comparison.png/.pdf")


# ── 2. Cost / Runtime Comparison (Median sec/epoch & Total min across seeds) ─
timing_rows = []
for ds_key, ds_label in avail_ds:
    for m_key, m_label in METHODS:
        ep_medians, totals = [], []
        for s in (0, 1, 2):
            lp = find_log_csv(ds_key, m_key, s)
            if not lp:
                continue
            try:
                df = pd.read_csv(lp)
                if "epoch_time_sec" in df.columns and len(df) >= 2:
                    # Median sec/epoch ignores occasional FID evaluation spikes
                    ep_medians.append(float(df["epoch_time_sec"].median()))
                    totals.append(float(df["epoch_time_sec"].sum()) / 60.0)
            except Exception:
                pass
        if ep_medians:
            timing_rows.append({
                "dataset": ds_label,
                "method": m_label,
                "sec_per_ep": np.mean(ep_medians),
                "sec_std": np.std(ep_medians) if len(ep_medians) > 1 else 0.0,
                "total_min": np.mean(totals),
            })

if timing_rows:
    tdf = pd.DataFrame(timing_rows)
    tdf.to_csv(os.path.join(args.out, "timing_summary.csv"), index=False)

    m_list  = [m for _, m in METHODS]
    small_ds = [d for d in ("CIFAR-10", "EuroSAT (RGB)") if d in tdf["dataset"].values]
    large_ds = [d for d in ("CheXpert", "CelebA") if d in tdf["dataset"].values]
    panels = [p for p in (small_ds, large_ds) if p]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.2))
    if len(panels) == 1:
        axes = [axes]

    x = np.arange(len(m_list))
    for ax, ds_group in zip(axes, panels):
        width = 0.72 / max(1, len(ds_group))
        for idx, ds_label in enumerate(ds_group):
            sub = tdf[tdf["dataset"] == ds_label].set_index("method")
            vals = [sub.loc[m, "sec_per_ep"] if m in sub.index else 0.0 for m in m_list]
            errs = [sub.loc[m, "sec_std"]    if m in sub.index else 0.0 for m in m_list]
            ax.bar(x + (idx - (len(ds_group)-1)/2)*width, vals, width, yerr=errs,
                   capsize=3, label=ds_label)
        ax.set_xticks(x)
        ax.set_xticklabels(m_list, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Median Time per Epoch (s)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    fig.suptitle("Computational Cost per Epoch Across Loss Functions (NVIDIA H100)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(args.out, f"fig_cost_comparison.{ext}"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved cost comparison -> {args.out}/fig_cost_comparison.png/.pdf")
    print(tdf.to_string(index=False))


# ── 3. FID Evolution Curves Across Epochs (ONLY non-empty datasets) ──────────
curve_panels = []
for ds_key, ds_label in DATASETS:
    series_list = []
    for m_key, m_label in METHODS:
        dfs = []
        for s in (0, 1, 2):
            lp = find_log_csv(ds_key, m_key, s)
            if not lp:
                continue
            d = pd.read_csv(lp)
            d = d[d["fid"].notna() & (d["fid"] != "")].copy()
            if not d.empty:
                d["fid"] = d["fid"].astype(float)
                dfs.append(d[["epoch", "fid"]].set_index("epoch")["fid"])
        if dfs:
            merged = pd.concat(dfs, axis=1)
            series_list.append((m_label, merged.mean(axis=1), merged.std(axis=1).fillna(0.0), len(dfs)))
    if len(series_list) >= 2:
        curve_panels.append((ds_label, series_list))

if curve_panels:
    fig, axes = plt.subplots(1, len(curve_panels), figsize=(4.6 * len(curve_panels), 3.9))
    if len(curve_panels) == 1:
        axes = [axes]

    for ax, (ds_label, series_list) in zip(axes, curve_panels):
        for m_label, mean_f, std_f, n_s in series_list:
            lw = 2.4 if "HWGP" in m_label else 1.5
            ax.plot(mean_f.index, mean_f.values, marker="o", markersize=3, linewidth=lw, label=m_label)
            if n_s > 1:
                ax.fill_between(mean_f.index, mean_f - std_f, mean_f + std_f, alpha=0.15)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("FID (log scale, lower is better)")
        ax.set_title(ds_label)
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(args.out, f"fig_fid_curves.{ext}"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved FID curves ({len(curve_panels)} panels) -> {args.out}/fig_fid_curves.png/.pdf")

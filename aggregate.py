"""
aggregate.py  —  Collect all results into a single summary CSV + LaTeX tables
==============================================================================
Usage:
    python aggregate.py --results ./results --out paper/summary.csv
"""
import argparse, os, csv, re
import numpy as np
import pandas as pd
from scipy import stats

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="./results")
parser.add_argument("--out",     default="paper/summary.csv")
args = parser.parse_args()

os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)

# ── Collect all log.csv files ─────────────────────────────────────────────────
records = []

for dataset in os.listdir(args.results):
    if "_old" in dataset:
        continue
    ds_dir = os.path.join(args.results, dataset)
    if not os.path.isdir(ds_dir): continue

    for run in os.listdir(ds_dir):
        run_dir = os.path.join(ds_dir, run)
        if not os.path.isdir(run_dir): continue

        # Parse run name: e.g. "hybrid_alpha0.5" or "standard"
        alpha_match = re.search(r"alpha([\d.]+)", run)
        loss_name   = re.sub(r"_alpha[\d.]+", "", run)
        alpha       = float(alpha_match.group(1)) if alpha_match else None

        for seed_folder in os.listdir(run_dir):
            if not seed_folder.startswith("seed"): continue
            seed = int(seed_folder.replace("seed",""))
            log_path = os.path.join(run_dir, seed_folder, "log.csv")
            if not os.path.exists(log_path): continue

            try:
                df = pd.read_csv(log_path)
                # Get FINAL epoch row that has FID
                df_fid = df[df["fid"].notna() & (df["fid"] != "")].copy()
                if df_fid.empty: continue

                df_fid["fid_num"] = df_fid["fid"].astype(float)
                last = df_fid.iloc[-1]

                # Eq. (14) Training Stability: TS = sigma_FID / mu_FID over last 5 FID checkpoints
                tail_fids = df_fid["fid_num"].tail(5).values
                ts_val = float(np.std(tail_fids, ddof=1) / np.mean(tail_fids)) if len(tail_fids) >= 2 and np.mean(tail_fids) > 0 else None

                total_min = float(df["epoch_time_sec"].sum()) / 60.0 if "epoch_time_sec" in df.columns else None

                records.append({
                    "dataset"       : dataset,
                    "loss"          : loss_name,
                    "alpha"         : alpha,
                    "seed"          : seed,
                    "epoch"         : int(last["epoch"]),
                    "fid"           : float(last["fid"]),
                    "precision"     : float(last["precision"]) if pd.notna(last["precision"]) and last["precision"] != "" else None,
                    "recall"        : float(last["recall"])    if pd.notna(last["recall"])    and last["recall"]    != "" else None,
                    "mode_var"      : float(last["mode_var"]),
                    "ts"            : ts_val,
                    "d_loss"        : float(last["d_loss"]),
                    "g_loss"        : float(last["g_loss"]),
                    "total_time_min": total_min,
                })
            except Exception as e:
                print(f"  Warning: {log_path}: {e}")

if not records:
    print("No completed results found.")
    exit(0)

df_all = pd.DataFrame(records)
df_all.to_csv(args.out.replace(".csv","_raw.csv"), index=False)
print(f"Raw results: {len(records)} runs saved to {args.out.replace('.csv','_raw.csv')}")

# ── Aggregate: mean ± std over seeds (dropna=False keeps non-hybrid rows!) ───
group_cols = ["dataset", "loss", "alpha"]
agg = df_all.groupby(group_cols, dropna=False).agg(
    fid_mean    =("fid",            "mean"),
    fid_std     =("fid",            "std"),
    prec_mean   =("precision",      "mean"),
    prec_std    =("precision",      "std"),
    rec_mean    =("recall",         "mean"),
    rec_std     =("recall",         "std"),
    mv_mean     =("mode_var",       "mean"),
    mv_std      =("mode_var",       "std"),
    ts_mean     =("ts",             "mean"),
    time_mean   =("total_time_min", "mean"),
    n_seeds     =("seed",           "count"),
).reset_index()

agg.to_csv(args.out, index=False)
print(f"Aggregated results saved to {args.out}")

# ── Print summary tables ──────────────────────────────────────────────────────
print("\n" + "="*104)
print("RESULTS SUMMARY (mean ± std over seeds)")
print("="*104)

for dataset in sorted(agg["dataset"].unique()):
    sub = agg[agg["dataset"]==dataset].copy()
    sub["label"] = sub.apply(
        lambda r: f"hybrid_a{r['alpha']}" if pd.notna(r["alpha"]) else r["loss"], axis=1)
    sub = sub.sort_values("fid_mean")

    # Paired t-test vs hybrid_a0.5 (Reviewer #1 significance test)
    ref_df = df_all[(df_all["dataset"]==dataset) & (df_all["loss"]=="hybrid") & (df_all["alpha"]==0.5)]
    ref_map = dict(zip(ref_df["seed"], ref_df["fid"]))

    print(f"\n--- {dataset.upper()} ---")
    print(f"{'Loss':<16} {'FID':>14} {'Precision':>14} {'Recall':>14} {'ModeVar':>15} {'TS(Eq14)':>8} {'Time(m)':>7} {'p-val':>8} {'Seeds':>5}")
    print("-"*104)
    for _, row in sub.iterrows():
        fid_s = f"{row['fid_mean']:.2f} ± {row['fid_std']:.2f}" if pd.notna(row['fid_std']) else f"{row['fid_mean']:.2f}"
        pr_s  = (f"{row['prec_mean']:.3f} ± {row['prec_std']:.3f}" if pd.notna(row['prec_std'])
                 else (f"{row['prec_mean']:.3f}" if pd.notna(row['prec_mean']) else "N/A"))
        rec_s = (f"{row['rec_mean']:.3f} ± {row['rec_std']:.3f}" if pd.notna(row['rec_std'])
                 else (f"{row['rec_mean']:.3f}" if pd.notna(row['rec_mean']) else "N/A"))
        mv_s  = f"{row['mv_mean']:.4f} ± {row['mv_std']:.4f}" if pd.notna(row['mv_std']) else f"{row['mv_mean']:.4f}"
        ts_s  = f"{row['ts_mean']:.3f}" if pd.notna(row['ts_mean']) else "N/A"
        tm_s  = f"{row['time_mean']:.1f}" if pd.notna(row['time_mean']) else "N/A"

        # Compute paired t-test against hybrid_a0.5
        p_s = "—"
        if not (row["loss"] == "hybrid" and row["alpha"] == 0.5) and ref_map:
            if pd.notna(row["alpha"]):
                cur_df = df_all[(df_all["dataset"]==dataset) & (df_all["loss"]==row["loss"]) & (df_all["alpha"]==row["alpha"])]
            else:
                cur_df = df_all[(df_all["dataset"]==dataset) & (df_all["loss"]==row["loss"]) & (df_all["alpha"].isna())]
            common = sorted(set(ref_map.keys()) & set(cur_df["seed"]))
            if len(common) >= 2:
                cur_map = dict(zip(cur_df["seed"], cur_df["fid"]))
                _, pval = stats.ttest_rel([ref_map[s] for s in common], [cur_map[s] for s in common])
                p_s = f"{pval:.4f}" if pd.notna(pval) else "N/A"

        print(f"{row['label']:<16} {fid_s:>14} {pr_s:>14} {rec_s:>14} {mv_s:>15} {ts_s:>8} {tm_s:>7} {p_s:>8} {int(row['n_seeds']):>5}")

# ── Generate LaTeX table ──────────────────────────────────────────────────────
latex_path = args.out.replace(".csv", "_latex.tex")
with open(latex_path, "w") as f:
    f.write("% Auto-generated by aggregate.py\n")
    f.write("% FID: lower is better | Precision/Recall: higher is better | TS: lower is more stable\n\n")

    for dataset in sorted(agg["dataset"].unique()):
        sub = agg[agg["dataset"]==dataset].copy()
        sub["label"] = sub.apply(
            lambda r: f"HWGP-GAN ($\\alpha$={r['alpha']})" if pd.notna(r["alpha"])
                      else r["loss"].upper().replace("WGANGP","WGAN-GP").replace("STANDARD","Standard GAN"),
            axis=1)
        sub = sub.sort_values("fid_mean")

        f.write(f"\\subsection*{{{dataset.upper()}}}\n")
        f.write("\\begin{table}[h]\\centering\n")
        f.write("\\begin{tabular}{lrrrrrr}\n\\hline\n")
        f.write("Loss & FID $\\downarrow$ & Precision $\\uparrow$ & Recall $\\uparrow$ & Mode Var & TS (Eq. 14) $\\downarrow$ & Time (min) \\\\\n\\hline\n")
        for _, row in sub.iterrows():
            fid_s = (f"${row['fid_mean']:.2f} \\pm {row['fid_std']:.2f}$"
                     if pd.notna(row['fid_std']) else f"${row['fid_mean']:.2f}$")
            pr_s  = (f"${row['prec_mean']:.3f} \\pm {row['prec_std']:.3f}$"
                     if pd.notna(row['prec_std']) else (f"${row['prec_mean']:.3f}$" if pd.notna(row['prec_mean']) else "N/A"))
            rec_s = (f"${row['rec_mean']:.3f} \\pm {row['rec_std']:.3f}$"
                     if pd.notna(row['rec_std']) else (f"${row['rec_mean']:.3f}$" if pd.notna(row['rec_mean']) else "N/A"))
            mv_s  = (f"${row['mv_mean']:.4f} \\pm {row['mv_std']:.4f}$"
                     if pd.notna(row['mv_std']) else f"${row['mv_mean']:.4f}$")
            ts_s  = f"${row['ts_mean']:.3f}$" if pd.notna(row['ts_mean']) else "N/A"
            tm_s  = f"{row['time_mean']:.1f}" if pd.notna(row['time_mean']) else "N/A"
            f.write(f"{row['label']} & {fid_s} & {pr_s} & {rec_s} & {mv_s} & {ts_s} & {tm_s} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")
        f.write(f"\\caption{{Results on {dataset.upper()} (mean$\\pm$std, {int(sub['n_seeds'].max())} seeds)}}\n")
        f.write("\\end{table}\n\n")

print(f"\nLaTeX tables saved to {latex_path}")
print("\nDone! Use these for your paper revision.")

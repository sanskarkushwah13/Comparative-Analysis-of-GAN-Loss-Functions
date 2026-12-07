"""Update 4-dataset CSVs, timing summary, LaTeX tables, and matplotlib figures from latest HPC output."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW_CSV = """dataset,loss,alpha,seed,epoch,fid,precision,recall,mode_var,ts,d_loss,g_loss,total_time_min
cifar10,standard,,0,100,36.640703496369575,0.7783203125,0.30859375,0.193638,0.05316777768110647,0.275826,2.641211,25.186833333333322
cifar10,standard,,1,100,37.62177192949108,0.79052734375,0.2958984375,0.231116,0.023595001823329846,0.28709,2.583578,8.681500000000002
cifar10,standard,,2,100,36.589547931461546,0.8017578125,0.32568359375,0.211389,0.023944228086074437,0.285556,2.587929,8.557333333333334
cifar10,lsgan,,0,100,35.56145604611704,0.75244140625,0.29345703125,0.241779,0.060365695286873265,0.125117,0.314675,12.118166666666667
cifar10,lsgan,,1,100,40.0299265437275,0.80322265625,0.26025390625,0.21101,0.013671351301797516,0.125097,0.317314,8.706333333333333
cifar10,lsgan,,2,100,40.84234697492248,0.79931640625,0.26171875,0.22574,0.055004509275541194,0.182071,0.307405,8.574833333333334
cifar10,wgan,,0,100,64.60198702471627,0.6748046875,0.1298828125,0.350195,0.07815914771558913,-0.474017,-21.378624,11.999833333333333
cifar10,wgan,,1,100,68.27162513566475,0.69873046875,0.12841796875,0.348197,0.060705261622829666,-1.710884,-2.998605,8.819333333333333
cifar10,wgan,,2,100,74.14830038476379,0.65478515625,0.13134765625,0.28104,0.0769629983774649,-0.223121,-0.70814,25.161999999999992
cifar10,wgangp,,0,100,29.81865996068189,0.66796875,0.36865234375,0.277185,0.1861396003573095,-0.176389,19.865048,18.621
cifar10,wgangp,,1,100,31.75294246522118,0.74072265625,0.3232421875,0.3222,0.06348102857440682,-0.131981,23.092458,12.543833333333334
cifar10,wgangp,,2,100,35.40504679683048,0.74951171875,0.3017578125,0.296179,0.06881975316982561,-0.146881,23.441811,38.31216666666667
cifar10,hinge,,0,100,33.296088048810866,0.767578125,0.31640625,0.208538,0.055232539732942176,0.683757,1.378631,12.176333333333332
cifar10,hinge,,1,100,37.34987513528837,0.7958984375,0.2958984375,0.197116,0.021294414070349103,0.666618,1.41919,8.611833333333333
cifar10,hinge,,2,100,34.96234079358463,0.8232421875,0.32470703125,0.203503,0.031053267920601695,0.657082,1.404832,25.253000000000004
cifar10,hybrid,0.3,0,100,30.8353037114744,0.7109375,0.36572265625,0.267029,0.051590792720142366,1.046001,0.339839,18.6425
cifar10,hybrid,0.3,1,100,30.845031794901367,0.7197265625,0.3583984375,0.255515,0.11723926514756326,1.042971,0.347473,12.609499999999997
cifar10,hybrid,0.3,2,100,31.549113198651863,0.72314453125,0.3291015625,0.284035,0.11686595030790767,1.047316,0.342328,38.44366666666667
cifar10,hybrid,0.5,0,100,30.451153158072778,0.7158203125,0.36474609375,0.271067,0.10618888524102435,0.69307,0.333604,17.112833333333334
cifar10,hybrid,0.5,1,100,26.222361877938333,0.7177734375,0.3974609375,0.289002,0.10084786291085944,0.685226,0.341843,12.565666666666665
cifar10,hybrid,0.5,2,100,27.986706354820804,0.71435546875,0.38037109375,0.273237,0.06400041547686566,0.69095,0.339147,38.45433333333334
cifar10,hybrid,0.9,0,100,27.9687146369362,0.6982421875,0.35791015625,0.262422,0.14967307098543225,0.009348,0.306747,12.6195
cifar10,hybrid,0.9,1,100,32.00076620062018,0.740234375,0.31982421875,0.241357,0.07959358785822683,-0.013901,0.321919,12.592666666666668
cifar10,hybrid,0.9,2,100,32.65054875836438,0.72998046875,0.357421875,0.282804,0.1332999656256491,0.005368,0.295882,38.33416666666666
eurosat,standard,,0,150,228.8558234839868,0.54638671875,0.00048828125,0.026973,0.061366269484880206,0.109992,5.896954,62.56316666666666
eurosat,standard,,1,150,221.40983331617065,0.56396484375,0.00048828125,0.022056,0.055112340864449876,0.099254,7.199609,30.5875
eurosat,standard,,2,150,204.3771667246906,0.72998046875,0.00830078125,0.026465,0.06348078665000888,0.094384,5.934085,27.023000000000003
eurosat,lsgan,,0,150,94.0926758868252,0.75732421875,0.16015625,0.057435,0.03922562661291364,0.081994,0.411695,62.6615
eurosat,lsgan,,1,150,96.16827082390476,0.849609375,0.1103515625,0.050194,0.06692085891849726,0.079234,0.4192,29.5135
eurosat,lsgan,,2,150,80.48983816450388,0.80517578125,0.13134765625,0.058556,0.04170789135564167,0.086428,0.41163,24.004499999999997
eurosat,wgan,,0,150,72.42529729303598,0.33544921875,0.10302734375,0.124247,0.052623551691994626,-5.341196,12.44314,62.79516666666666
eurosat,wgan,,1,150,72.85314366126622,0.51806640625,0.1015625,0.116295,0.048037568830322404,-3.973069,-31.954496,24.413333333333334
eurosat,wgan,,2,150,69.88768978883729,0.44921875,0.0615234375,0.18029,0.048941739256963525,-7.859831,1.370017,23.876499999999997
eurosat,wgangp,,0,150,26.47575548186688,0.5947265625,0.3740234375,0.129896,0.07952692902702116,-0.870953,42.187461,98.64550000000001
eurosat,wgangp,,1,150,27.69684045283541,0.66748046875,0.36865234375,0.098628,0.08419482050775738,-0.444803,40.138503,30.890333333333334
eurosat,wgangp,,2,150,29.60682901828007,0.6201171875,0.3720703125,0.128259,0.07039490987753318,-0.448006,39.697857,30.8575
eurosat,hinge,,0,150,228.8831021740441,0.80517578125,0.01806640625,0.020211,0.09594233281988543,0.270854,2.224512,26.699166666666663
eurosat,hinge,,1,150,236.1597610372516,0.0234375,0.0009765625,0.026938,0.026457482429961546,0.225244,2.822287,27.688666666666666
eurosat,hinge,,2,150,234.5720235495379,0.3466796875,0.00048828125,0.022999,0.1216111709664796,0.267981,2.530212,23.913
eurosat,hybrid,0.3,0,150,28.364916038547143,0.64892578125,0.357421875,0.109234,0.061264862554725304,0.759773,0.654282,31.5105
eurosat,hybrid,0.3,1,150,30.27849375782626,0.6884765625,0.37353515625,0.100683,0.035144364285703986,0.746747,0.629848,31.311666666666664
eurosat,hybrid,0.3,2,150,27.425315590218855,0.64208984375,0.43701171875,0.081459,0.05382254888519209,0.75223,0.593821,30.922666666666668
eurosat,hybrid,0.5,0,150,29.019436778048817,0.669921875,0.4130859375,0.067,0.05165593238616164,0.407688,0.600261,31.555999999999997
eurosat,hybrid,0.5,1,150,24.64596682352103,0.6513671875,0.41650390625,0.102063,0.08783220841107764,0.464654,0.54526,31.165499999999998
eurosat,hybrid,0.5,2,150,25.02552102575924,0.65869140625,0.44921875,0.083003,0.07323914965846381,0.310903,0.592118,30.887999999999998
eurosat,hybrid,0.9,0,150,25.340990981600243,0.62109375,0.4404296875,0.105708,0.08387350095627814,-0.625375,0.513642,31.551666666666666
eurosat,hybrid,0.9,1,150,25.55582987895904,0.63525390625,0.3828125,0.083529,0.084004765094527,-0.635256,0.530281,31.355833333333333
eurosat,hybrid,0.9,2,150,33.24741341378304,0.62548828125,0.34716796875,0.120816,0.06891895735587432,-0.470604,0.592031,30.918333333333333
celeba,standard,,0,100,31.60376953406601,0.8046875,0.26025390625,0.254155,0.08262110610056361,0.037739,7.471109,683.6941666666668
celeba,lsgan,,0,100,18.92234616232101,0.6484375,0.39111328125,0.278632,0.026596540620218746,0.034923,0.476914,681.7976666666667
celeba,wgan,,0,100,37.03096884523636,0.4970703125,0.2451171875,0.373925,0.09617830371222681,-382.978511,263.655046,684.8448333333334
celeba,wgangp,,0,40,54.02124149101528,0.388671875,0.09326171875,0.43531,0.3907154316019564,-0.037532,10.734314,87.05483333333335
celeba,hinge,,0,40,24.013406447959294,0.7607421875,0.27001953125,0.269745,0.04520554236205513,0.180821,3.237625,88.97566666666667
celeba,hinge,,1,40,23.021042262082343,0.72802734375,0.328125,0.260986,0.0750324994140901,0.20301,3.225491,281.7521666666666
celeba,hybrid,0.3,0,40,10.72498975524464,0.7578125,0.43994140625,0.30904,0.2914472356821448,0.599205,0.623488,87.57866666666669
celeba,hybrid,0.3,1,40,9.693414578425584,0.6845703125,0.50146484375,0.384985,0.38368362873202116,0.613643,0.621032,282.7008333333333
celeba,hybrid,0.5,1,40,10.22525808220022,0.69873046875,0.490234375,0.336354,0.3566762216017554,0.208881,0.627764,287.2884999999999
celeba,hybrid,0.5,0,40,11.065779862780378,0.70068359375,0.47509765625,0.380477,0.3173319129748826,0.207622,0.628524,87.11483333333332
celeba,hybrid,0.9,0,40,13.474021211226018,0.744140625,0.423828125,0.319417,0.42109114208697385,-0.574225,0.648114,86.54
"""

BASE = r"C:\Users\sans\.gemini\antigravity\scratch\gan_bench_hpc\paper_hpc"
with open(os.path.join(BASE, "summary_raw.csv"), "w", encoding="utf-8") as f:
    f.write(RAW_CSV)

df = pd.read_csv(os.path.join(BASE, "summary_raw.csv"))
cel = df[df["dataset"] == "celeba"].copy()

order = [
    ("standard", np.nan, "Standard GAN", "100"),
    ("lsgan", np.nan, "LSGAN", "100"),
    ("wgan", np.nan, "WGAN", "100"),
    ("wgangp", np.nan, "WGAN-GP", "40"),
    ("hinge", np.nan, "Hinge", "40 (2s)"),
    ("hybrid", 0.3, r"HWGP-GAN ($\alpha{=}0.3$)", "40 (2s)"),
    ("hybrid", 0.5, r"HWGP-GAN ($\alpha{=}0.5$)", "40 (2s)"),
    ("hybrid", 0.9, r"HWGP-GAN ($\alpha{=}0.9$)", "40"),
]

cel_stats = {}
for loss, alpha, label, ep_lbl in order:
    if pd.isna(alpha):
        sub = cel[(cel["loss"] == loss) & (cel["alpha"].isna())]
    else:
        sub = cel[(cel["loss"] == loss) & (cel["alpha"] == alpha)]
    n = len(sub)
    cel_stats[(loss, None if pd.isna(alpha) else alpha)] = (
        label, ep_lbl, n,
        sub["fid"].mean(), sub["fid"].std(ddof=1) if n > 1 else np.nan,
        sub["precision"].mean(), sub["precision"].std(ddof=1) if n > 1 else np.nan,
        sub["recall"].mean(), sub["recall"].std(ddof=1) if n > 1 else np.nan,
        sub["mode_var"].mean(), sub["ts"].mean()
    )

def fmt_pm(m, s, d=2):
    if pd.isna(s):
        return f"{m:.{d}f}"
    return f"{m:.{d}f}{{\\scriptsize$\\pm${s:.{d}f}}}"

# Print exact values for verification
for k, v in cel_stats.items():
    print(k, v[2], f"FID={v[3]:.2f}+-{v[4] if not pd.isna(v[4]) else 0:.2f}",
          f"P={v[5]:.3f}", f"R={v[7]:.3f}", f"MV={v[9]:.3f}", f"TS={v[10]:.3f}")

# Write main_celeba.tex
lines = [
    r"\begin{tabular}{@{}lcccccc@{}}",
    r"\toprule",
    r"Loss & Ep. (Seeds) & FID$\downarrow$ & Prec.$\uparrow$ & Rec.$\uparrow$ & ModeVar & TS$\downarrow$ \\",
    r"\midrule",
]
best_fid = min(v[3] for v in cel_stats.values())
best_p = max(v[5] for v in cel_stats.values())
best_r = max(v[7] for v in cel_stats.values())
best_mv = max(v[9] for v in cel_stats.values())
best_ts = min(v[10] for v in cel_stats.values())

for k in [("standard", None), ("lsgan", None), ("wgan", None), ("wgangp", None), ("hinge", None), ("hybrid", 0.3), ("hybrid", 0.5), ("hybrid", 0.9)]:
    label, ep_lbl, n, fm, fs, pm, ps, rm, rs, mv, ts = cel_stats[k]
    f_str = fmt_pm(fm, fs, 2)
    if abs(fm - best_fid) < 1e-6: f_str = f"\\textbf{{{f_str}}}"
    p_str = fmt_pm(pm, ps, 3)
    if abs(pm - best_p) < 1e-6: p_str = f"\\textbf{{{p_str}}}"
    r_str = fmt_pm(rm, rs, 3)
    if abs(rm - best_r) < 1e-6: r_str = f"\\textbf{{{r_str}}}"
    mv_str = f"{mv:.3f}"
    if abs(mv - best_mv) < 1e-6: mv_str = f"\\textbf{{{mv_str}}}"
    ts_str = f"{ts:.3f}"
    if abs(ts - best_ts) < 1e-6: ts_str = f"\\textbf{{{ts_str}}}"
    lines.append(f"{label} & {ep_lbl} & {f_str} & {p_str} & {r_str} & {mv_str} & {ts_str} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
with open(os.path.join(BASE, "tables", "main_celeba.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# Write updated alpha.tex (now complete on CelebA 0.9 and 1.0!)
alpha_lines = [
    r"\begin{tabular}{@{}lcccc@{}}",
    r"\toprule",
    r"$\alpha$ & CIFAR-10 (3s) & EuroSAT (3s) & CheXpert (1s, 60 ep) & CelebA (40 ep) \\",
    r"\midrule",
    r"$0.0$ (Hinge) & 35.20{\scriptsize$\pm$2.04} & 233.20{\scriptsize$\pm$3.83} & 16.71 & " + fmt_pm(cel_stats[("hinge", None)][3], cel_stats[("hinge", None)][4], 2) + r" (2s) \\",
    r"$0.3$ & 31.08{\scriptsize$\pm$0.41} & 28.69{\scriptsize$\pm$1.45} & \textbf{6.38} & \textbf{" + fmt_pm(cel_stats[("hybrid", 0.3)][3], cel_stats[("hybrid", 0.3)][4], 2) + r"} (2s) \\",
    r"$0.5$ & \textbf{28.22{\scriptsize$\pm$2.12}} & \textbf{26.23{\scriptsize$\pm$2.42}} & 7.03 & " + fmt_pm(cel_stats[("hybrid", 0.5)][3], cel_stats[("hybrid", 0.5)][4], 2) + r" (2s) \\",
    r"$0.9$ & 30.87{\scriptsize$\pm$2.54} & 28.05{\scriptsize$\pm$4.50} & -- & " + f"{cel_stats[('hybrid', 0.9)][3]:.2f}" + r" (1s) \\",
    r"$1.0$ (WGAN-GP) & 32.33{\scriptsize$\pm$2.84} & 27.93{\scriptsize$\pm$1.58} & 12.55 & " + f"{cel_stats[('wgangp', None)][3]:.2f}" + r" (1s) \\",
    r"\bottomrule",
    r"\multicolumn{5}{@{}l@{}}{\scriptsize `--': run not completed within single-GPU wall-time limit.}",
    r"\end{tabular}",
]
with open(os.path.join(BASE, "tables", "alpha.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(alpha_lines))

# Update cost.tex with verified timing table from HPC
cost_lines = [
    r"\begin{tabular}{@{}llccccc@{}}",
    r"\toprule",
    r"Loss & Divergence / Margin & GP & C10 (s/ep) & ES (s/ep) & CX (s/ep) & CelebA (s/ep) \\",
    r"\midrule",
    r"Standard GAN & JS Divergence & No & 8.5 & 16.1 & \textbf{403.2} & 410.5 \\",
    r"LSGAN & Pearson $\chi^2$ & No & \textbf{5.9} & 15.6 & 421.4 & 410.2 \\",
    r"WGAN & Wasserstein-1 (clip) & No & 9.2 & 14.8 & 405.9 & 410.9 \\",
    r"Hinge & SVM Margin & No & 9.2 & \textbf{10.5} & 409.8 & 236.6 \\",
    r"WGAN-GP & Wasserstein-1 (GP) & Yes & 13.9 & 21.4 & 408.1 & \textbf{130.7} \\",
    r"HWGP-GAN ($\alpha{=}0.5$) & Convex WGAN-GP + Hinge & Yes & 13.8 & 12.4 & 408.8 & 224.8 \\",
    r"\bottomrule",
    r"\end{tabular}",
]
with open(os.path.join(BASE, "tables", "cost.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(cost_lines))

# Regenerate 4-panel fig_alpha & fig_quality_diversity
METHODS = [
    ("standard", None, "Standard GAN", "#1f77b4", "o"),
    ("lsgan", None, "LSGAN", "#ff7f0e", "s"),
    ("wgan", None, "WGAN", "#2ca02c", "^"),
    ("wgangp", None, "WGAN-GP", "#d62728", "D"),
    ("hinge", None, "Hinge", "#9467bd", "v"),
    ("hybrid", 0.5, "HWGP-GAN (a=0.5)", "#8c564b", "*"),
]
CHEX = {
    ("standard", None): (16.51, 0.834, 0.350),
    ("lsgan", None): (9.18, 0.795, 0.500),
    ("wgan", None): (66.23, 0.197, 0.067),
    ("wgangp", None): (12.55, 0.716, 0.467),
    ("hinge", None): (16.71, 0.763, 0.412),
    ("hybrid", 0.3): (6.38, 0.757, 0.547),
    ("hybrid", 0.5): (7.03, 0.761, 0.538),
}

fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.7))
for ax, ds, title in zip(axes, ["cifar10", "eurosat", "chexpert", "celeba"],
                         ["CIFAR-10 (3 seeds)", "EuroSAT RGB (3 seeds)", "CheXpert (1 seed, 60 ep)", "CelebA (40 ep)"]):
    alphas, means, stds = [], [], []
    for a, loss_k, a_val in [(0.0, "hinge", None), (0.3, "hybrid", 0.3), (0.5, "hybrid", 0.5), (0.9, "hybrid", 0.9), (1.0, "wgangp", None)]:
        if ds == "chexpert":
            if (loss_k, a_val) in CHEX:
                alphas.append(a); means.append(CHEX[(loss_k, a_val)][0]); stds.append(0.0)
        else:
            sub = df[(df["dataset"] == ds) & (df["loss"] == loss_k) & (df["alpha"].isna() if a_val is None else df["alpha"] == a_val)]
            if len(sub) > 0:
                alphas.append(a); means.append(sub["fid"].mean()); stds.append(sub["fid"].std(ddof=1) if len(sub) > 1 else 0.0)
    ax.errorbar(alphas, means, yerr=stds if any(s > 0 for s in stds) else None, marker="o", lw=2, capsize=4, color="#1f77b4")
    ax.set_yscale("log"); ax.set_xticks(alphas); ax.grid(True, alpha=0.3)
    ax.set_xlabel(r"$\alpha$ (0=Hinge, 1=WGAN-GP)", fontsize=8.5); ax.set_ylabel("FID (log scale)", fontsize=8.5); ax.set_title(title, fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(BASE, "figs", "fig_alpha.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(BASE, "figs", "fig_alpha.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.7))
for ax, ds, title in zip(axes, ["cifar10", "eurosat", "chexpert", "celeba"],
                         ["CIFAR-10 (3 seeds)", "EuroSAT RGB (3 seeds)", "CheXpert (1 seed, 60 ep)", "CelebA (1-2 seeds)"]):
    for loss_k, a_val, lbl, col, mk in METHODS:
        if ds == "chexpert":
            fm, rm = CHEX[(loss_k, a_val)][0], CHEX[(loss_k, a_val)][2]
            fs, rs = 0.0, 0.0
        else:
            sub = df[(df["dataset"] == ds) & (df["loss"] == loss_k) & (df["alpha"].isna() if a_val is None else df["alpha"] == a_val)]
            fm, fs = sub["fid"].mean(), (sub["fid"].std(ddof=1) if len(sub) > 1 else 0.0)
            rm, rs = sub["recall"].mean(), (sub["recall"].std(ddof=1) if len(sub) > 1 else 0.0)
        ms = 11 if mk == "*" else 7
        ax.errorbar(fm, rm, xerr=fs if fs > 0 else None, yerr=rs if rs > 0 else None,
                    fmt=mk, color=col, markersize=ms, capsize=3, label=lbl)
    ax.set_xscale("log"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("FID (log scale, lower is better)", fontsize=8.5); ax.set_ylabel("Recall (higher is better)", fontsize=8.5); ax.set_title(title, fontsize=9.5)
axes[0].legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(BASE, "figs", "fig_quality_diversity.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(BASE, "figs", "fig_quality_diversity.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("Updated 4-dataset tables & figs cleanly!")

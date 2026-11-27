"""Collect results/*/*/*/seed*/result.json -> LaTeX tables, figures and auto-generated result text.

python aggregate.py --results results --paper ../paper --primary n5
Everything the paper states about results is generated from the SAME JSON files, so tables,
figures and text cannot contradict each other. If no results exist yet, placeholder files are
written so that the paper still compiles.
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

NAMES = {"std": "Standard GAN", "lsgan": "LSGAN", "wgan": "WGAN", "wgangp": "WGAN-GP",
         "hinge": "Hinge", "hinge_gp": "Hinge+GP", "hybrid": "HWGP-GAN"}
DS = {"cifar10": "CIFAR-10", "eurosat": "EuroSAT", "chexpert": "CheXpert"}
DSKEY = {"cifar10": "Cifar", "eurosat": "Euro", "chexpert": "Chex"}
ORDER = ["std", "lsgan", "wgan", "wgangp", "hinge", "hinge_gp", "hybrid"]


def load(results):
    runs = []
    for p in glob.glob(str(Path(results) / "*" / "*" / "*" / "seed*" / "result.json")):
        r = json.load(open(p))
        r["_dir"] = str(Path(p).parent)
        d = Path(r["_dir"]) / "downstream.json"
        r["downstream"] = json.load(open(d)) if d.exists() else None
        runs.append(r)
    return runs


def main_tag(loss, alpha):
    return f"hybrid_a{alpha:g}" if loss == "hybrid" else loss


def group(runs):
    g = defaultdict(list)  # (protocol, dataset, tag) -> runs
    for r in runs:
        g[(r["protocol"], r["dataset"], r["tag"])].append(r)
    return g


def ms(vals, fmt="{:.2f}"):
    v = np.asarray(vals, float)
    if len(v) == 0:
        return "--"
    if len(v) == 1:
        return fmt.format(v[0])
    return (fmt + r"{{\scriptsize$\pm$" + fmt + "}}").format(v.mean(), v.std(ddof=1))


def mean(vals):
    return float(np.mean(vals)) if len(vals) else float("nan")


def get(rs, key):
    return [r["final"][key] for r in rs if r["final"].get(key) is not None]


def bold_best(cells, vals, lower=True):
    ok = [i for i, v in enumerate(vals) if not np.isnan(v)]
    if not ok:
        return cells
    b = min(ok, key=lambda i: vals[i]) if lower else max(ok, key=lambda i: vals[i])
    cells[b] = r"\textbf{" + cells[b] + "}"
    return cells


def write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)


def table_main(G, protocol, ds, alpha, out):
    cols = [("fid", "FID$\\downarrow$", "{:.2f}", True, 1), ("kid", "KID$\\downarrow$", "{:.2f}", True, 1e3),
            ("precision", "Prec.$\\uparrow$", "{:.2f}", False, 1), ("recall", "Rec.$\\uparrow$", "{:.2f}", False, 1),
            ("mode_var", "ModeVar$\\uparrow$", "{:.3f}", False, 1), ("stability_cv", "CV$\\downarrow$", "{:.3f}", True, 1)]
    rows = []
    for l in ORDER:
        rows.append((l, G.get((protocol, ds, main_tag(l, alpha)), [])))
    lines = []
    cells_by_col = []
    for key, _, fmt, lower, scale in cols:
        vals = [mean([v * scale for v in get(rs, key)]) if rs else float("nan") for _, rs in rows]
        cells = [ms([v * scale for v in get(rs, key)], fmt) if rs else "--" for _, rs in rows]
        cells_by_col.append(bold_best(cells, vals, lower))
    for i, (l, rs) in enumerate(rows):
        lines.append(NAMES[l] + " & " + " & ".join(c[i] for c in cells_by_col) + f" & {len(rs)} \\\\")
    head = "Loss & " + " & ".join(c[1] for c in cols) + " & $n$ \\\\"
    tex = ("\\begin{tabular}{@{}l" + "c" * (len(cols) + 1) + "@{}}\n\\toprule\n" + head + "\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(out, tex)


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def signif(G, protocol, ds, alpha):
    hyb = [r["final"]["fid"] for r in G.get((protocol, ds, main_tag("hybrid", alpha)), [])]
    res = {}
    names = [l for l in ORDER if l != "hybrid"]
    pv, rows = [], []
    for l in names:
        o = [r["final"]["fid"] for r in G.get((protocol, ds, l), [])]
        if len(hyb) >= 2 and len(o) >= 2:
            t, p = stats.ttest_ind(hyb, o, equal_var=False)
            sp = np.sqrt((np.var(hyb, ddof=1) + np.var(o, ddof=1)) / 2)
            d = (np.mean(hyb) - np.mean(o)) / sp if sp > 0 else float("nan")
            pv.append(p)
            rows.append((l, np.mean(hyb) - np.mean(o), d))
        else:
            pv.append(float("nan"))
            rows.append((l, float("nan"), float("nan")))
    ok = [i for i, p in enumerate(pv) if not np.isnan(p)]
    adj = [float("nan")] * len(pv)
    if ok:
        a = holm(np.array([pv[i] for i in ok]))
        for j, i in enumerate(ok):
            adj[i] = a[j]
    for (l, dm, d), p in zip(rows, adj):
        res[l] = (dm, d, p)
    return res


def table_signif(G, protocol, alpha, out):
    lines = []
    for ds in DS:
        s = signif(G, protocol, ds, alpha)
        for l, (dm, d, p) in s.items():
            if np.isnan(dm):
                lines.append(f"{DS[ds]} & vs.\\ {NAMES[l]} & -- & -- & -- \\\\")
            else:
                lines.append(f"{DS[ds]} & vs.\\ {NAMES[l]} & {dm:+.2f} & {d:+.2f} & {p:.3f} \\\\")
    tex = ("\\begin{tabular}{@{}llccc@{}}\n\\toprule\nDataset & Comparison & $\\Delta$FID & Cohen's $d$ & $p_{\\text{Holm}}$ \\\\\n"
           "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(out, tex)


def table_protocols(G, protos, alpha, out):
    head = "Loss & " + " & ".join(f"{DS[d]} {p}" for d in DS for p in protos) + " \\\\"
    lines = []
    for l in ORDER:
        cells = []
        for d in DS:
            for p in protos:
                rs = G.get((p, d, main_tag(l, alpha)), [])
                cells.append(f"{mean(get(rs, 'fid')):.1f}" if rs else "--")
        lines.append(NAMES[l] + " & " + " & ".join(cells) + " \\\\")
    tex = ("\\begin{tabular}{@{}l" + "r" * (len(DS) * len(protos)) + "@{}}\n\\toprule\n" + head +
           "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(out, tex)


def table_cost(G, protocol, alpha, out):
    lines = []
    for l in ORDER:
        cells = []
        for d in DS:
            rs = G.get((protocol, d, main_tag(l, alpha)), [])
            cells.append(f"{mean([r['cost']['sec_per_epoch'] for r in rs]):.1f}" if rs else "--")
        rs = G.get((protocol, "cifar10", main_tag(l, alpha)), [])
        mem = f"{mean([r['cost']['peak_mem_gb'] for r in rs if r['cost']['peak_mem_gb']]):.2f}" if rs else "--"
        lines.append(NAMES[l] + " & " + " & ".join(cells) + f" & {mem} \\\\")
    tex = ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nLoss & s/epoch C10 & s/epoch ES & s/epoch CX & Peak GB (C10) \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(out, tex)


def table_grads(G, protocol, alpha, out):
    lines = []
    for l in ORDER:
        cells = []
        for d in DS:
            rs = G.get((protocol, d, main_tag(l, alpha)), [])
            g = mean(get(rs, "g_grad_norm_mean_last10")) if rs else float("nan")
            c = mean(get(rs, "critic_grad_norm_probe")) if rs else float("nan")
            cells += [f"{g:.3g}" if not np.isnan(g) else "--", f"{c:.2f}" if not np.isnan(c) else "--"]
        lines.append(NAMES[l] + " & " + " & ".join(cells) + " \\\\")
    tex = ("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{CIFAR-10} & \\multicolumn{2}{c}{EuroSAT} & \\multicolumn{2}{c}{CheXpert} \\\\\n"
           "Loss & $\\|\\nabla_\\theta\\mathcal L_G\\|$ & $\\|\\nabla_x D\\|$ & $\\|\\nabla_\\theta\\mathcal L_G\\|$ & $\\|\\nabla_x D\\|$ & $\\|\\nabla_\\theta\\mathcal L_G\\|$ & $\\|\\nabla_x D\\|$ \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(out, tex)


def alpha_values(G, protocol):
    out = defaultdict(set)
    for (p, d, t), rs in G.items():
        if p == protocol and t.startswith("hybrid_a") and "to" not in t:
            out[d].add(float(t[len("hybrid_a"):]))
    return out


def table_alpha(G, protocol, out):
    av = alpha_values(G, protocol)
    alphas = sorted(set().union(*av.values())) if av else []
    lines = []
    for a in alphas:
        cells = []
        for d in DS:
            rs = G.get((protocol, d, f"hybrid_a{a:g}"), [])
            cells.append(ms(get(rs, "fid"), "{:.2f}") if rs else "--")
        lines.append(f"{a:g} & " + " & ".join(cells) + " \\\\")
    for t, nm in (("wgangp", "WGAN-GP (ref.)"), ("hinge", "Hinge (ref.)")):
        cells = []
        for d in DS:
            rs = G.get((protocol, d, t), [])
            cells.append(ms(get(rs, "fid"), "{:.2f}") if rs else "--")
        lines.append(nm + " & " + " & ".join(cells) + " \\\\")
    tex = ("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n$\\alpha$ & CIFAR-10 & EuroSAT & CheXpert \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(out, tex)


def table_downstream(G, protocol, alpha, out):
    lines = []
    for d in DS:
        base = None
        for l in ORDER:
            rs = [r for r in G.get((protocol, d, main_tag(l, alpha)), []) if r["downstream"]]
            if not rs:
                continue
            metric = "auroc" if d == "chexpert" else "acc"
            b = mean([r["downstream"]["baseline"][metric] for r in rs])
            s = mean([r["downstream"]["with_synth"][metric] for r in rs])
            u = mean([r["downstream"]["with_real_unlabelled"][metric] for r in rs])
            lines.append(f"{DS[d]} ({metric.upper()}) & {NAMES[l]} & {b:.3f} & {s:.3f} & {s - b:+.3f} & {u:.3f} \\\\")
    if not lines:
        lines = ["-- & -- & -- & -- & -- & -- \\\\"]
    tex = ("\\begin{tabular}{@{}llccccc@{}}\n\\toprule\nDataset (metric) & Generator loss & Real only & +Synth. & Lift & +Real unl. \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(out, tex.replace("{@{}llccccc@{}}", "{@{}llcccc@{}}"))


def ranking(G, protocol, ds, alpha):
    items = []
    for l in ORDER:
        rs = G.get((protocol, ds, main_tag(l, alpha)), [])
        if rs:
            f = get(rs, "fid")
            items.append((l, np.mean(f), np.std(f, ddof=1) if len(f) > 1 else 0.0, len(f)))
    return sorted(items, key=lambda x: x[1])


def sentences(G, protocol, alpha):
    macros, winners = {}, {}
    for ds in DS:
        rk = ranking(G, protocol, ds, alpha)
        key = "res" + DSKEY[ds]
        if not rk:
            macros[key] = "\\textbf{[results pending]}"
            continue
        best = rk[0]
        winners[ds] = NAMES[best[0]]
        top = ", ".join(f"{NAMES[l]} ({m:.1f}$\\pm${s:.1f})" for l, m, s, _ in rk[:3])
        txt = (f"Under the {protocol} protocol, the lowest mean FID on {DS[ds]} is obtained by {NAMES[best[0]]} "
               f"({best[1]:.1f}$\\pm${best[2]:.1f}, $n={best[3]}$ seeds); the three best are {top}.")
        names = [x[0] for x in rk]
        if "hybrid" in names:
            pos = names.index("hybrid") + 1
            txt += f" HWGP-GAN ranks {pos} of {len(rk)}."
            if best[0] != "hybrid":
                sg = signif(G, protocol, ds, alpha).get(best[0])
                if sg and not np.isnan(sg[2]):
                    verdict = "statistically significant" if sg[2] < 0.05 else "not statistically significant"
                    txt += (f" Its FID difference to {NAMES[best[0]]} is {sg[0]:+.1f} "
                            f"(Holm-adjusted $p={sg[2]:.3f}$, {verdict} at the 0.05 level).")
        if "std" in names:
            txt += f" The standard GAN ranks {names.index('std') + 1} of {len(rk)}."
        rec = [(np.mean(get(G[(protocol, ds, main_tag(l, alpha))], 'recall')), l) for l in names]
        mv = [(np.mean(get(G[(protocol, ds, main_tag(l, alpha))], 'mode_var')), l) for l in names]
        txt += (f" The highest recall is reached by {NAMES[max(rec)[1]]} ({max(rec)[0]:.2f}) and the highest mode "
                f"variance by {NAMES[max(mv)[1]]} ({max(mv)[0]:.3f}).")
        macros[key] = txt
    if winners:
        vals = list(winners.values())
        parts = ", ".join(f"{winners[d]} on {DS[d]}" for d in DS if d in winners)
        if len(set(vals)) == 1:
            macros["abstractResults"] = f"The same loss ({vals[0]}) attains the lowest FID on all evaluated datasets."
        else:
            macros["abstractResults"] = (f"No single loss is best everywhere: the lowest mean FID is obtained by {parts}.")
    else:
        macros["abstractResults"] = "\\textbf{[results pending]}"
    return macros


def figures(G, protocol, alpha, figdir):
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    cols = plt.cm.tab10.colors
    # FID curves
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.1))
    for ax, ds in zip(axs, DS):
        for k, l in enumerate(ORDER):
            rs = G.get((protocol, ds, main_tag(l, alpha)), [])
            if not rs:
                continue
            eps = [h["epoch"] for h in rs[0]["history"] if "fid" in h]
            Y = np.array([[h["fid"] for h in r["history"] if "fid" in h] for r in rs])
            m, s = Y.mean(0), (Y.std(0, ddof=1) if len(rs) > 1 else np.zeros(Y.shape[1]))
            ax.plot(eps, m, color=cols[k], lw=1, label=NAMES[l])
            ax.fill_between(eps, m - s, m + s, color=cols[k], alpha=0.15)
        ax.set_title(DS[ds], fontsize=8); ax.set_xlabel("epoch", fontsize=7); ax.tick_params(labelsize=6)
        ax.set_yscale("log")
    axs[0].set_ylabel("FID (log)", fontsize=7)
    axs[0].legend(fontsize=5, ncol=1)
    fig.tight_layout(); fig.savefig(figdir / "fig_fid_curves.pdf"); plt.close(fig)
    # quality-diversity (ideal point: top-left)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.1))
    for ax, ds in zip(axs, DS):
        for k, l in enumerate(ORDER):
            rs = G.get((protocol, ds, main_tag(l, alpha)), [])
            if not rs:
                continue
            f, rc = get(rs, "fid"), get(rs, "recall")
            ax.errorbar(np.mean(f), np.mean(rc), xerr=np.std(f, ddof=1) if len(f) > 1 else 0,
                        yerr=np.std(rc, ddof=1) if len(rc) > 1 else 0, fmt="o", ms=4, color=cols[k], label=NAMES[l])
        ax.set_title(DS[ds], fontsize=8); ax.set_xlabel("FID (lower better)", fontsize=7)
        ax.tick_params(labelsize=6)
    axs[0].set_ylabel("Recall (higher better)", fontsize=7)
    axs[0].legend(fontsize=5)
    fig.tight_layout(); fig.savefig(figdir / "fig_quality_diversity.pdf"); plt.close(fig)
    # alpha ablation
    av = alpha_values(G, protocol)
    if av:
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.0))
        for ax, ds in zip(axs, DS):
            al = sorted(av.get(ds, []))
            if not al:
                continue
            m = [np.mean(get(G[(protocol, ds, f"hybrid_a{a:g}")], "fid")) for a in al]
            s = [np.std(get(G[(protocol, ds, f"hybrid_a{a:g}")], "fid"), ddof=1)
                 if len(G[(protocol, ds, f"hybrid_a{a:g}")]) > 1 else 0 for a in al]
            ax.errorbar(al, m, yerr=s, fmt="o-", ms=3, lw=1, capsize=2)
            ax.set_title(DS[ds], fontsize=8); ax.set_xlabel(r"$\alpha$", fontsize=7); ax.tick_params(labelsize=6)
        axs[0].set_ylabel("final FID", fontsize=7)
        fig.tight_layout(); fig.savefig(figdir / "fig_alpha.pdf"); plt.close(fig)
    # sample panels
    from PIL import Image, ImageDraw
    for ds in DS:
        tiles = []
        for l in ["std", "lsgan", "wgangp", "hinge", "hybrid"]:
            rs = sorted(G.get((protocol, ds, main_tag(l, alpha)), []), key=lambda r: r["seed"])
            if rs and (Path(rs[0]["_dir"]) / "samples.png").exists():
                im = Image.open(Path(rs[0]["_dir"]) / "samples.png").convert("RGB").crop((0, 0, 258, 258))
                d = ImageDraw.Draw(im); d.rectangle((0, 0, 110, 12), fill=(255, 255, 255)); d.text((2, 1), NAMES[l], fill=(0, 0, 0))
                tiles.append(im)
        if tiles:
            W = Image.new("RGB", (258 * len(tiles), 258), (255, 255, 255))
            for i, t in enumerate(tiles):
                W.paste(t, (258 * i, 0))
            W.save(figdir / f"samples_{ds}.png")


def placeholder(paper):
    t = Path(paper) / "tables"
    for ds in DS:
        write(t / f"main_{ds}.tex", "\\begin{tabular}{@{}lc@{}}\\toprule Loss & results pending \\\\\\bottomrule\\end{tabular}\n")
    for n in ("signif", "protocols", "cost", "alpha", "downstream", "grads"):
        write(t / f"{n}.tex", "\\begin{tabular}{@{}lc@{}}\\toprule Item & results pending \\\\\\bottomrule\\end{tabular}\n")
    names = ["resCifar", "resEuro", "resChex", "abstractResults"]
    write(Path(paper) / "results_macros.tex",
          "".join(f"\\newcommand{{\\{n}}}{{\\textbf{{[results pending]}}}}\n" for n in names) + "\\newcommand{\\nseeds}{N}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--paper", default="../paper")
    ap.add_argument("--primary", default="n5")
    ap.add_argument("--alpha", type=float, default=0.5, help="alpha of the HWGP-GAN entry in the main tables")
    ap.add_argument("--placeholder", action="store_true")
    a = ap.parse_args()
    paper = Path(a.paper)
    runs = load(a.results)
    if a.placeholder or not runs:
        placeholder(paper)
        print("placeholder files written (no results found)" if not runs else "placeholder written")
        return
    G = group(runs)
    t = paper / "tables"
    for ds in DS:
        table_main(G, a.primary, ds, a.alpha, t / f"main_{ds}.tex")
    table_signif(G, a.primary, a.alpha, t / "signif.tex")
    protos = sorted({r["protocol"] for r in runs})
    table_protocols(G, protos, a.alpha, t / "protocols.tex")
    table_cost(G, a.primary, a.alpha, t / "cost.tex")
    table_alpha(G, a.primary, t / "alpha.tex")
    table_grads(G, a.primary, a.alpha, t / "grads.tex")
    table_downstream(G, a.primary, a.alpha, t / "downstream.tex")
    figures(G, a.primary, a.alpha, paper / "figs")
    mac = sentences(G, a.primary, a.alpha)
    n_seeds = sorted({len(v) for k, v in G.items() if k[0] == a.primary})
    mac["nseeds"] = "/".join(map(str, n_seeds)) if n_seeds else "0"
    write(paper / "results_macros.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote tables/figures/macros for", len(runs), "runs; protocols:", protos)


if __name__ == "__main__":
    main()

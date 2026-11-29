#!/usr/bin/env python
"""Write every LaTeX table of the IR3C MedIA manuscript from the stored per-volume CSVs.

Run:  /home/aleena/miniforge3/envs/xdiff/bin/python scripts/make_tables.py

Completed experiments are computed here. Experiments that have NOT been run are written as
tables whose cells read \\tbd on a shaded row, so the manuscript shows exactly what is
missing. No pending cell is ever filled with an estimate.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

TBD = r"\tbd"
NA = object()   # cell where the method is undefined (printed as ---)


def bold_idx(vals, higher=True):
    arr = np.array([np.nan if v is None else v for v in vals], float)
    if np.all(np.isnan(arr)):
        return -1
    return int(np.nanargmax(arr) if higher else np.nanargmin(arr))


def bold_set(vals, higher=True, dec=2):
    """Indices of the best value at the printed precision, so displayed ties are all bold."""
    arr = np.array([np.nan if v is None else round(v, dec) for v in vals], float)
    if np.all(np.isnan(arr)):
        return set()
    b = np.nanmax(arr) if higher else np.nanmin(arr)
    return {i for i, v in enumerate(arr) if v == b}


def star(p):
    """Significance marker after Holm correction."""
    return r"$^{\ast}$" if p < 0.05 else ""


# =========================================================================== Table 1
def tab_datasets():
    """Dataset facts. Grids and spacings were read from the NIfTI headers; splits from
    the run manifests."""
    t = r"""\begin{table*}[pos=t]
\caption{Datasets and subject-level partitions. ``Reconstruction axis'' is the axis along
which slices are removed; its number of slices $D$ and spacing are given. OAIZIB and
IXI-tiny models are fine-tuned on their own training partitions. Test subjects are never
used for training, early stopping or checkpoint selection.}
\label{tab:datasets}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllllrrr@{}}
\toprule
Dataset & Anatomy, contrast & Grid (voxels) & Spacing (mm) & Reconstruction axis & Train & Val. & Test \\
\midrule
BraTS-GLI & Brain, T2-FLAIR & $240\times240\times153^{a}$ & $1.0\times1.0\times1.0$ & axial; $D=153$, 1.0\,mm & 1251 & 6 & 88 \\
OAIZIB & Knee, 3D DESS & $160\times384\times384$ & $0.70\times0.36\times0.36$ & sagittal; $D=160$, 0.70\,mm & 374 & 30 & 103 \\
IXI-tiny & Brain, T1-weighted & $83\times44\times55$ & $2.18\times4.13\times3.95$ & axial; $D=83$, 2.18\,mm$^{b}$ & 436 & 30 & 100 \\
\bottomrule
\end{tabular*}
\par\smallskip
{\footnotesize $^{a}$Central crop of the native 155 axial slices. $^{b}$The reconstruction
axis is the finest axis of this dataset, so $R=2$, 4 and 8 correspond to slice spacings of
4.36, 8.72 and 17.44\,mm.}
\end{table*}
"""
    C.write("tab_datasets.tex", t)


# =========================================================================== Table 2
# learned comparators in publication order (DCSRN 2018, SAINT 2020, ArSSR 2023, I3Net 2024);
# IR3C is the last row of every table
UNIFORM_ROWS = C.active(["Linear", "Bicubic", "DCSRN", "SAINT", "ArSSR", "SA-INR", "I$^3$Net",
                         "IR3C"])
DIRECT_ROW = "3D U-Net, direct output"


def direct_u0(ds, R, metric):
    """A3_direct (seed 42) on U0 at factor R: the P3 BraTS scoring, or the fine-tuned run on
    OAIZIB / IXI-tiny. None while that run is pending."""
    if ds == "BraTS":
        return C.p3_per_subject(A3_S42, ["U0"], [R], metric)
    d = C.load_a3ft(ds)
    if d is None:
        return None
    sub = d[(d.mask_family == "U0") & (d.R == R)]
    return sub.groupby("subject")[metric].mean()


def tab_uniform():
    """Uniform sampling by factor. PSNR block and SSIM block; IR3C - SAINT paired row."""
    cols = [(ds, R) for ds in C.DATASETS for R in C.TRAIN_R]
    out = {}
    for metric in ("psnr_masked", "ssim"):
        table = {}
        for ds in C.DATASETS:
            specs = dict(C.method_specs(ds))
            for R in C.TRAIN_R:
                for nm in UNIFORM_ROWS:
                    s = C.per_subject(ds, specs[nm], ["U0"], [R], metric)
                    table[(nm, ds, R)] = s
        out[metric] = table

    def block(metric, dec):
        tab = out[metric]
        lines = []
        best = {c: bold_idx([C.mean(tab[(nm,) + c]) for nm in UNIFORM_ROWS]) for c in cols}
        for i, nm in enumerate(UNIFORM_ROWS):
            if nm == "IR3C":
                # unranked IR3C-backbone ablation sits just above IR3C, which stays last
                dv = [direct_u0(ds, R, metric) for ds, R in cols]
                dcells = [TBD if v is None else f"{v.mean():.{dec}f}" for v in dv]
                lines.append((r"\pendrow " if any(v is None for v in dv) else "") +
                             DIRECT_ROW + r"$^{\dagger}$ & " + " & ".join(dcells) + r" \\")
            cells = []
            for c in cols:
                if tab[(nm,) + c] is None:
                    cells.append(TBD)
                    continue
                s = f"{C.mean(tab[(nm,) + c]):.{dec}f}"
                cells.append(r"\textbf{" + s + "}" if best[c] == i else s)
            name = r"\textbf{IR3C (ours)}" if nm == "IR3C" else nm
            pend = r"\pendrow " if TBD in cells else ""
            lines.append(pend + name + " & " + " & ".join(cells) + r" \\")
        return lines

    # paired IR3C - SAINT on PSNR, Holm over the nine columns
    pr = [C.paired(out["psnr_masked"][("IR3C",) + c], out["psnr_masked"][("SAINT",) + c])
          for c in cols]
    padj = C.holm([p["p"] for p in pr])
    dl = [f"{C.signed(p['mean'])}{star(q)}" for p, q in zip(pr, padj)]
    wins = [f"{100 * p['win']:.0f}" for p in pr]

    head = (r"& \multicolumn{3}{c}{BraTS-GLI ($n=88$)} & \multicolumn{3}{c}{OAIZIB ($n=103$)}"
            r" & \multicolumn{3}{c}{IXI-tiny ($n=100$)} \\" "\n"
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n"
            "Method" + " & $R=2$ & $R=4$ & $R=8$" * 3 + r" \\")
    t = [r"\begin{table*}[pos=t]",
         r"\caption{Reconstruction on uniform sampling (U0). Values are means across test "
         r"subjects; standard deviations are given in Appendix~\ref{app:detail}. Only missing "
         r"slices inside the foreground mask are scored. Bold marks the best method per "
         r"column. The paired row reports IR3C minus SAINT in dB; an asterisk marks "
         r"$p<0.05$ (Wilcoxon signed-rank, Holm-corrected over the nine columns). "
         r"$^{\dagger}$The IR3C backbone trained to output the image directly (no anchor; "
         r"\texttt{A3\_direct} of Table~\ref{tab:formulation}, seed 42, epoch 8 on BraTS-GLI), fine-tuned from its epoch-9 checkpoint on OAIZIB "
         r"and IXI-tiny with the IR3C protocol; it is not ranked. Shaded cells are pending.}",
         r"\label{tab:uniform}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccc@{}}",
         r"\toprule", head, r"\midrule",
         r"\multicolumn{10}{@{}l}{\textit{PSNR (dB) $\uparrow$}} \\"]
    t += block("psnr_masked", 2)
    t += [r"\midrule", r"\multicolumn{10}{@{}l}{\textit{SSIM $\uparrow$}} \\"]
    t += block("ssim", 3)
    t += [r"\midrule",
          r"$\Delta$PSNR, IR3C $-$ SAINT & " + " & ".join(dl) + r" \\",
          r"Subjects favouring IR3C (\%) & " + " & ".join(wins) + r" \\",
          r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_uniform.tex", "\n".join(t))
    return pr


# =========================================================================== Table 3
FAM_ROWS = C.active(["Linear", "Cubic spline", "Bicubic", "DCSRN", "SAINT", "ArSSR", "SA-INR",
                     "I$^3$Net", "IR3C"])


def tab_families():
    cols = C.FAMILIES + ["U1--U6"]
    t = [r"\begin{table*}[pos=t]",
         r"\caption{PSNR (dB) by sampling family, pooled over $R\in\{2,4,8\}$. U0 is "
         r"uniform; U1--U6 are irregular (Section~\ref{sec:families}). SAINT and I$^3$Net "
         r"are not defined off a regular grid; on U1--U6 they are run through the imputation "
         r"workaround used under slice rejection (Section~\ref{sec:baselines}): the stride-$R$ "
         r"grid is filled with linearly interpolated slices where none was acquired, and the "
         r"acquired slices are copied back. The last row of each "
         r"block is the paired difference between IR3C and the strongest "
         r"comparator in that column, with its 95\% confidence interval. Bold marks the best "
         r"method per column. Standard deviations are given in Appendix~\ref{app:detail}." +
         (r" Shaded cells are pending.}" if C.USE_SAINR else "}"),
         r"\label{tab:families}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
         r"\toprule",
         "Method & " + " & ".join(c if c != "U1--U6" else r"U1--U6" for c in cols) + r" \\",
         r"\midrule"]
    summary = {}
    for k, ds in enumerate(C.DATASETS):
        specs = dict(C.method_specs(ds))
        grid = {}
        for nm in FAM_ROWS:
            for c in cols:
                fams = C.NONUNIFORM if c == "U1--U6" else [c]
                grid[(nm, c)] = C.per_subject(ds, specs[nm], fams)
        if k:
            t.append(r"\midrule")
        t.append(r"\multicolumn{9}{@{}l}{\textit{" + C.DS_LABEL[ds] + r"}} \\")
        best = {c: bold_idx([np.nan if grid[(nm, c)] is NA else C.mean(grid[(nm, c)])
                             for nm in FAM_ROWS]) for c in cols}
        for i, nm in enumerate(FAM_ROWS):
            cells = []
            for c in cols:
                if grid[(nm, c)] is NA:
                    cells.append("---")
                    continue
                if grid[(nm, c)] is None:
                    cells.append(TBD)
                    continue
                s = f"{C.mean(grid[(nm, c)]):.2f}"
                cells.append(r"\textbf{" + s + "}" if best[c] == i else s)
            name = r"\textbf{IR3C (ours)}" if nm == "IR3C" else nm
            pend = r"\pendrow " if TBD in cells else ""
            t.append(pend + name + " & " + " & ".join(cells) + r" \\")
        dcells = []
        for c in cols:
            # strongest finished comparator (a pending baseline cannot be the reference)
            others = [nm for nm in FAM_ROWS if nm != "IR3C" and grid[(nm, c)] is not None
                      and grid[(nm, c)] is not NA]
            ref = max(others, key=lambda nm: C.mean(grid[(nm, c)]))
            p = C.paired(grid[("IR3C", c)], grid[(ref, c)])
            dcells.append(f"{C.signed(p['mean'])}")
            summary[(ds, c)] = (ref, p)
        t.append(r"$\Delta$ vs.\ best comparator & " + " & ".join(dcells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_families.tex", "\n".join(t))
    return summary


# =========================================================================== Table 4 (R=16)
def tab_r16():
    rows = ["Linear", "Cubic spline", "Bicubic", "ArSSR", "IR3C"]
    cols = [(ds, f) for ds in C.DATASETS for f in ("U0", "all")]
    vals = {}
    for ds in C.DATASETS:
        specs = dict(C.method_specs(ds))
        for nm in rows:
            vals[(nm, ds, "U0")] = C.per_subject(ds, specs[nm], ["U0"], [16])
            vals[(nm, ds, "all")] = C.per_subject(ds, specs[nm], C.FAMILIES, [16])
    best = {c: bold_idx([vals[(nm,) + c].mean() for nm in rows]) for c in cols}
    t = [r"\begin{table}[pos=t]",
         r"\caption{Unseen sparsity, $R=16$ (never used in training). PSNR (dB), mean across "
         r"test subjects. ``All'' pools U0--U6. DCSRN and I$^3$Net use factor-specific models "
         r"and have no $R=16$ model; SAINT was not evaluated at this factor.}",
         r"\label{tab:r16}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
         r"\toprule",
         r"& \multicolumn{2}{c}{BraTS} & \multicolumn{2}{c}{OAIZIB} & \multicolumn{2}{c}{IXI} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Method & U0 & All & U0 & All & U0 & All \\", r"\midrule"]
    for i, nm in enumerate(rows):
        cells = []
        for c in cols:
            s = f"{vals[(nm,) + c].mean():.2f}"
            cells.append(r"\textbf{" + s + "}" if best[c] == i else s)
        t.append(("IR3C (ours)" if nm == "IR3C" else nm) + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_r16.tex", "\n".join(t))
    return {c: (vals[("IR3C",) + c].mean(), max(vals[(nm,) + c].mean() for nm in rows[:-1]))
            for c in cols}


# =========================================================================== Table 5 (rejection)
PS = [0.0, 0.1, 0.2, 0.3]
COMPETITORS = [m for m in C.SR_METHODS if m != "IR3C"]


def rejection_stats(ds):
    """For every (R, pattern, p): IR3C minus the competitor with the highest cohort PSNR."""
    res = {}
    if C.load_sr(ds) is None:
        return res
    for R in (2, 4):
        for pat in ("random", "burst"):
            for p in PS:
                ir = C.sr_per_subject(ds, "IR3C", R, pat, p)
                comp = {m: C.sr_per_subject(ds, m, R, pat, p) for m in COMPETITORS}
                comp = {m: s for m, s in comp.items() if s is not None}
                best = max(comp, key=lambda m: comp[m].mean())
                res[(R, pat, p)] = dict(best=best, ir=ir.mean(), bestv=comp[best].mean(),
                                        **C.paired(ir, comp[best]))
    # Holm over the 14 distinct conditions (p = 0 shared by both patterns)
    keys = [k for k in res if not (k[2] == 0 and k[1] == "burst")]
    adj = C.holm([res[k]["p"] for k in keys])
    for k, a in zip(keys, adj):
        res[k]["padj"] = a
    for R in (2, 4):
        res[(R, "burst", 0.0)]["padj"] = res[(R, "random", 0.0)]["padj"]
    return res


SHORT = {"linear": "Lin.", "bicubic": "Bic.", "ArSSR": "ArSSR", "DCSRNmix": "DCSRN",
         "I3Net_impute": r"I$^3$Net-A", "I3Net_subset": r"I$^3$Net-B",
         "SAINT_impute": "SAINT-A", "SAINT_subset": "SAINT-B"}


def tab_rejection():
    t = [r"\begin{table*}[pos=t]",
         r"\caption{Slice rejection. A uniform acquisition at base factor $R$ loses a fraction "
         r"of its acquired interior slices, either independently (random) or in runs of two to "
         r"three slices (burst). Each cell gives IR3C minus the strongest competitor in that "
         r"condition (PSNR, dB) with its 95\% confidence interval; the strongest competitor is "
         r"named underneath (A: rejected slices imputed linearly before inference; B: "
         r"uniform stride-$2R$ subset). An asterisk marks $p<0.05$ after Holm correction over "
         r"the conditions of one dataset. At 0\% the competitor runs in its native uniform "
         r"regime. Absolute PSNR for every method is given in Appendix~\ref{app:reject}.}",
         r"\label{tab:rejection}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllcccc@{}}",
         r"\toprule",
         r"Dataset & Base & Pattern & 0\% & 10\% & 20\% & 30\% \\", r"\midrule"]
    allres = {}
    for k, ds in enumerate(C.DATASETS):
        res = rejection_stats(ds)
        allres[ds] = res
        if k:
            t.append(r"\midrule")
        for R in (2, 4):
            for pat in ("random", "burst"):
                lab = C.DS_LABEL[ds] if (R, pat) == (2, "random") else ""
                if not res:
                    t.append(r"\pendrow " + lab + f" & $R={R}$ & {pat} & " +
                             " & ".join([TBD] * 4) + r" \\")
                    continue
                cells, names = [], []
                for p in PS:
                    r = res[(R, pat, p)]
                    cells.append(f"{C.signed(r['mean'])} [{r['lo']:.2f}, {r['hi']:.2f}]"
                                 .replace("[-", "[$-$").replace(", -", ", $-$")
                                 + star(r["padj"]))
                    names.append(r"{\scriptsize\color{black!60}" + SHORT[r["best"]] + "}")
                t.append(lab + f" & $R={R}$ & {pat} & " + " & ".join(cells) + r" \\")
                t.append(r" & & & " + " & ".join(names) + r" \\[1pt]")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_rejection.tex", "\n".join(t))
    return allres


def tab_rejection_absolute():
    """Appendix: absolute PSNR of every method in every rejection condition."""
    t = []
    for ds in ("BraTS", "OAIZIB", "IXI"):
        d = C.load_sr(ds)
        conds = [(R, pat, p) for R in (2, 4) for pat, ps in (("none", [0.0]),
                 ("random", PS[1:]), ("burst", PS[1:])) for p in ps]
        hdr = ["Linear", "Bicubic", "DCSRN", "SAINT-A", "SAINT-B", "ArSSR", r"I$^3$Net-A",
               r"I$^3$Net-B", "IR3C"]
        assert [SHORT.get(m, m) for m in C.SR_METHODS][2:-1] == hdr[2:-1]
        t += [r"\begin{table*}[pos=t]",
              r"\caption{Slice rejection on " + C.DS_LABEL[ds] + r": absolute PSNR (dB), "
              r"mean across " + str(C.DS_N[ds]) + r" test subjects. A: rejected slices "
              r"imputed linearly, then the uniform-grid model is run at base $R$. B: the "
              r"model is run at $2R$ on the uniform subset that lost fewer slices. Bold marks "
              r"the best method per row.}",
              r"\label{tab:reject-abs-" + ds.lower() + "}",
              r"\footnotesize",
              r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lll" + "c" * len(hdr) + "@{}}",
              r"\toprule",
              r"Base & Pattern & Rejected & " + " & ".join(hdr) + r" \\", r"\midrule"]
        for (R, pat, p) in conds:
            pp = 0.0 if pat == "none" else p
            vals = [C.sr_per_subject(ds, m, R, "random" if pat == "none" else pat, pp)
                    for m in C.SR_METHODS]
            means = [v.mean() for v in vals]
            b = bold_idx(means)
            cells = [(r"\textbf{%.2f}" if i == b else "%.2f") % m for i, m in enumerate(means)]
            t.append(f"$R={R}$ & {'---' if pat == 'none' else pat} & {int(round(100 * p))}\\% & "
                     + " & ".join(cells) + r" \\")
        t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_rejection_absolute.tex", "\n".join(t))


# =========================================================================== Table 6 (downstream)
DS_METHODS = [("Linear", "linear"), ("Bicubic", "bicubic"), ("DCSRN", "DCSRN_mixed"),
              ("SAINT", "SAINT"), ("ArSSR", "ArSSR"), ("I$^3$Net", "I3Net"),
              ("IR3C (ours)", "IR3_matched")]
#: reference row below the rule, never bolded: the full-budget checkpoint (Table 23)
DS_FULL = ("IR3C, full budget", "IR3")
#: P2 run: seeded from runs/IR3C_LPIPS/downstream (byte-identical reference predictions)
#: plus the budget-matched IR3C rows (IR3C_paper_TODO.md, P2).
DS_CSV = "runs/IR3C_MedIA_P2_matched_downstream/downstream_segmentation_per_volume.csv"


#: P11: every FLAIR input (methods and reference) masked with the brain mask of the three
#: fully acquired contrasts (T1c | T1n | T2w) before the frozen segmenter.
DS_P11 = "runs/IR3C_MedIA_P11_brainmask_downstream/per_volume.csv"
#: P14: ceiling = the ground-truth FLAIR through the reconstruction path at each R (U0
#: keep-list, acquired slices copied back), same brain mask and reference as P11.
DS_P14 = "runs/IR3C_MedIA_P14_roundtrip_ceiling/per_volume.csv"
#: P13: the same brain-masked pipeline under slice rejection (p = 0.3).
DS_P13 = "runs/IR3C_MedIA_P13_rejection_downstream/per_volume.csv"


def tab_downstream():
    d = pd.read_csv(os.path.join(C.ROOT, DS_P11))
    ce = pd.read_csv(os.path.join(C.ROOT, DS_P14))
    cols = [(k, R) for k in ("WT", "TC", "ET") for R in C.TRAIN_R]
    ceil = {(k, R): ce[ce.R == R].set_index("subject_id")[f"{k}_dice"] for k, R in cols}
    vals = {}
    for nm, m in DS_METHODS + [DS_FULL]:
        for k, R in cols:
            s = d[(d.method == m) & (d.R == R)].set_index("subject_id")[f"{k}_dice"]
            assert len(s) == 88, (m, k, R, len(s))
            vals[(nm, k, R)] = s
    best = {c: bold_idx([vals[(nm,) + c].mean() for nm, _ in DS_METHODS]) for c in cols}
    t = [r"\begin{table*}[pos=t]",
         r"\caption{Downstream segmentation consistency on BraTS-GLI (U0, $n=88$). A frozen "
         r"SegResNet receives the acquired T1, T1c and T2 volumes with complete or "
         r"reconstructed FLAIR. Every FLAIR input, including the complete one, is first masked "
         r"with the brain mask of the three fully acquired contrasts, as a skull-stripped "
         r"pipeline would do. Dice is computed against the same network's prediction on the "
         r"complete input, so it measures how far a reconstruction moves a fixed pipeline, not "
         r"agreement with expert labels. The ceiling row passes the complete FLAIR through the "
         r"same reconstruction path at each $R$ (intensity window and its inverse, acquired "
         r"slices copied back), so it is the Dice of a perfect reconstruction; at $R=2$ SAINT "
         r"and IR3C are within 0.001 of it. WT: whole tumour; TC: tumour core; ET: enhancing "
         r"tumour. IR3C is the budget-matched checkpoint used in all other tables; the last row "
         r"gives the full-budget checkpoint (Table~\ref{tab:budget}) for reference. Neither "
         r"reference row is bolded.}",
         r"\label{tab:downstream}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccc@{}}",
         r"\toprule",
         r"& \multicolumn{3}{c}{WT Dice $\uparrow$} & \multicolumn{3}{c}{TC Dice $\uparrow$}"
         r" & \multicolumn{3}{c}{ET Dice $\uparrow$} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         "Method" + " & $R=2$ & $R=4$ & $R=8$" * 3 + r" \\", r"\midrule",
         r"\textit{Ceiling (complete FLAIR)} & "
         + " & ".join(r"\textit{" + f"{ceil[c].mean():.3f}" + "}" for c in cols) + r" \\",
         r"\midrule"]
    for i, (nm, _) in enumerate(DS_METHODS):
        cells = []
        for c in cols:
            s = f"{vals[(nm,) + c].mean():.3f}"
            cells.append(r"\textbf{" + s + "}" if best[c] == i else s)
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    nm = DS_FULL[0]
    t.append(r"\midrule")
    t.append(nm + " & " + " & ".join(f"{vals[(nm,) + c].mean():.3f}" for c in cols) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_downstream.tex", "\n".join(t))
    out = {}
    ir = "IR3C (ours)"
    for R in C.TRAIN_R:
        out[R] = dict(lin=C.paired(vals[(ir, "WT", R)], vals[("Linear", "WT", R)]),
                      saint=C.paired(vals[(ir, "WT", R)], vals[("SAINT", "WT", R)]),
                      full=C.paired(vals[(ir, "WT", R)], vals[(DS_FULL[0], "WT", R)]),
                      ceil=C.paired(vals[(ir, "WT", R)], ceil[("WT", R)]),
                      saint_ceil=C.paired(vals[("SAINT", "WT", R)], ceil[("WT", R)]),
                      lin_ceil=C.paired(vals[("Linear", "WT", R)], ceil[("WT", R)]))
        others = [nm for nm, _ in DS_METHODS if nm not in (ir, "SAINT")]
        out[R]["others"] = {nm: C.paired(vals[(ir, "WT", R)], vals[(nm, "WT", R)])
                            for nm in others}
    floor = {c: ceil[c].mean() for c in cols}
    return floor, {k: {nm: vals[(nm,) + k].mean() for nm, _ in DS_METHODS + [DS_FULL]}
                   for k in cols}, out


SRD_COND = [("R2_random_p30", 2, "random"), ("R2_burst_p30", 2, "burst"),
            ("R4_random_p30", 4, "random"), ("R4_burst_p30", 4, "burst")]


def tab_rejection_downstream():
    """P13: downstream Dice under 30% slice rejection, same brain-masked pipeline as P11."""
    d = pd.read_csv(os.path.join(C.ROOT, DS_P13))
    meths = [m for m in C.SR_METHODS if m in set(d.method)]
    regs = ("WT", "TC", "ET")
    per = {(m, c, k): d[(d.method == m) & (d.cond == c)].set_index("subject_id")[f"{k}_dice"]
           for m in meths for c, _, _ in SRD_COND for k in regs}
    out = {}
    for c, _, _ in SRD_COND:
        others = [m for m in meths if m != "IR3C"]
        ref = max(others, key=lambda m: per[(m, c, "WT")].mean())
        out[c] = dict(ref=ref, **C.paired(per[("IR3C", c, "WT")], per[(ref, c, "WT")]))
    for (c, _, _), pa in zip(SRD_COND, C.holm([out[c]["p"] for c, _, _ in SRD_COND])):
        out[c]["padj"] = float(pa)
    t = [r"\begin{table*}[pos=t]",
         r"\caption{Downstream segmentation consistency under slice rejection (BraTS-GLI, "
         r"$n=88$, 30\% of the acquired slices rejected). Pipeline, brain mask and reference "
         r"as in Table~\ref{tab:downstream}; SAINT and I$^3$Net use the two workarounds of "
         r"Section~\ref{sec:baselines}. Cells are mean Dice. The last row of each block is the "
         r"paired WT difference between IR3C and the strongest comparator of that condition, "
         r"the fraction of subjects in which IR3C has the higher WT Dice, and the "
         r"Holm-adjusted Wilcoxon signed-rank $p$. Bold marks the best method per column.}",
         r"\label{tab:rejection-downstream}", r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "ccc" * 2 + r"@{}}",
         r"\toprule"]
    for j, blk in enumerate((SRD_COND[:2], SRD_COND[2:])):
        if j:
            t.append(r"\midrule")
        t += [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$R={R}$, {p} rejection}}"
                                 for _, R, p in blk) + r" \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              "Method & " + " & ".join(list(regs) * 2) + r" \\", r"\midrule"]
        best = {(c, k): bold_idx([per[(m, c, k)].mean() for m in meths])
                for c, _, _ in blk for k in regs}
        for i, m in enumerate(meths):
            cells = []
            for c, _, _ in blk:
                for k in regs:
                    v = f"{per[(m, c, k)].mean():.3f}"
                    cells.append(r"\textbf{" + v + "}" if best[(c, k)] == i else v)
            nm = r"\textbf{IR3C (ours)}" if m == "IR3C" else C.SR_LABEL[m]
            t.append(nm + " & " + " & ".join(cells) + r" \\")
        t.append(r"\midrule")
        t.append(r"WT $\Delta$ vs.\ best & " + " & ".join(
            rf"\multicolumn{{3}}{{c}}{{{C.signed(out[c]['mean'], 4)}, wins "
            rf"{100 * out[c]['win']:.0f}\%, $p={C.sci(out[c]['padj'])}$}}"
            for c, _, _ in blk) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_rejection_downstream.tex", "\n".join(t))
    return out


# =========================================================================== anchor ablation
def tab_anchor():
    p = os.path.join(C.ROOT, "runs/IR3C_brats_ablation1/metrics/"
                             "IR3C_brats_ablation1_results_per_volume.csv")
    d = pd.read_csv(p, low_memory=False)
    d = d[(d.region == "missing") & d.R.isin(C.TRAIN_R)]
    names = [("nearest", "Nearest"), ("linear", "Linear"), ("cubic", "Cubic spline"),
             ("bicubic", "Bicubic")]
    per = {}
    for k, _ in names:
        for st in ("interpolation_only", "IR3C_final"):
            s = d[d.method == f"{st}_{k}"].groupby("subject").psnr_masked.mean()
            per[(k, st)] = s
    t = [r"\begin{table}[pos=t]",
         r"\caption{Choice of anchor (BraTS-GLI, all families, $R\in\{2,4,8\}$, $n=88$). Each "
         r"model is trained from the same initial weights with identical data order; only the "
         r"interpolant used as the anchor changes. $\Delta$ is the paired difference to the "
         r"linear-anchored model with its 95\% confidence interval. These models use the full "
         r"25-epoch schedule (31,275 steps), not the matched budget, so the linear-anchored row "
         r"is not the IR3C model of the other tables.}",
         r"\label{tab:anchor}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}",
         r"\toprule",
         r"Anchor & Alone & Corrected & $\Delta$ vs.\ linear anchor \\", r"\midrule"]
    info = {}
    for k, nm in names:
        a = per[(k, "interpolation_only")].mean()
        f = per[(k, "IR3C_final")].mean()
        if k == "linear":
            dcell = "---"
        else:
            pr = C.paired(per[(k, "IR3C_final")], per[("linear", "IR3C_final")])
            dcell = (f"{C.signed(pr['mean'])} [{pr['lo']:.2f}, {pr['hi']:.2f}]"
                     .replace("[-", "[$-$").replace(", -", ", $-$"))
        t.append(f"{nm} & {a:.2f} & {f:.2f} & {dcell}" + r" \\")
        info[k] = (a, f)
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_anchor.tex", "\n".join(t))
    return info


# =========================================================================== formulation (P3)
# A3_direct seed 42 re-selected under the documented guardrail (linear SSIM - 0.01): epoch 8
# instead of the harness-guardrail fallback epoch 9 (p3_evaluate.py @linguard, 2026-11-29).
# Seeds 43/44 select the same checkpoint under both guardrails.
A3_S42 = ("A3_direct@linguard"
          if os.path.exists(os.path.join(C.P3_EVAL, "results_A3_direct@linguard.csv"))
          else "A3_direct")
P3_SEEDS = {"A0_ir3c": ["A0_ir3c", "A0_ir3c_s43", "A0_ir3c_s44"],
            "A3_direct": [A3_S42, "A3_direct_s43", "A3_direct_s44"],
            "C2_no_positional": ["C2_no_positional", "C2_no_positional_s43",
                                 "C2_no_positional_s44"]}
# Table 9 columns: (key, families, factors, rejection)
P3_COLS = [("U0", ["U0"], C.TRAIN_R, False), ("irr", C.NONUNIFORM, C.TRAIN_R, False),
           ("U4", ["U4"], C.TRAIN_R, False), ("R16", C.FAMILIES, [16], False),
           ("rej", None, None, True)]


def _p3_col(tag, col, metric="psnr_masked"):
    _, fams, Rs, rej = col
    if rej:
        return C.p3_per_subject(tag, metric=metric, rejection=True)
    return C.p3_per_subject(tag, fams, Rs, metric)


def _p3_seedavg(arm, col, metric="psnr_masked"):
    """Per-subject value averaged over seeds, and the per-seed means."""
    tags = P3_SEEDS.get(arm, [arm])
    per = [_p3_col(t, col, metric) for t in tags]
    return pd.concat(per, axis=1).mean(axis=1), [float(x.mean()) for x in per]


def tab_formulation():
    """Formulation ablation (P3): every arm trained by p3_train_arm.py at the matched budget
    (epochs 1-10 of the 25-epoch schedule) and scored by p3_evaluate.py."""
    rows = [("Direct 3D U-Net (no anchor)", "A3_direct", r"\texttt{A3\_direct}$^{a}$"),
            ("Anchor, unbounded residual", "A1_unbounded", r"\texttt{A1\_unbounded}"),
            ("Anchor, non-zero output head", "A2_nonzero_init", r"\texttt{A2\_nonzero\_init}"),
            ("Anchor, no geometry profiles", "C2_no_positional", r"\texttt{C2\_no\_positional}"),
            ("Anchor, binary mask profile only", "C4_binary_mask", r"\texttt{C4\_binary\_mask}"),
            ("Anchor, uniform-only training", "C1_uniform_only", r"\texttt{C1\_uniform\_only}$^{b}$"),
            ("\\quad same, final checkpoint", "C1_uniform_only@final",
             r"\texttt{C1\_uniform\_only}$^{c}$"),
            ("Anchor, single factor ($R=4$)", "C3_single_R", r"\texttt{C3\_single\_R}"),
            ("IR3C (full formulation)", "A0_ir3c", r"\texttt{A0\_ir3c}")]
    lin = {c[0]: _p3_col("A0_ir3c", c, "x0_psnr_masked").mean() for c in P3_COLS}
    ref = {c[0]: _p3_seedavg("A0_ir3c", c)[0] for c in P3_COLS}
    C1_best = C.p3_per_subject("C1_uniform_only@best").mean()
    lin_all = C.p3_per_subject("A0_ir3c", metric="x0_psnr_masked").mean()
    t = [r"\begin{table*}[pos=t]",
         r"\caption{Formulation ablation on BraTS-GLI ($n=88$). Every arm uses the IR3C backbone, "
         r"optimiser, data order and matched training budget (12,510 steps) and changes one "
         r"component. PSNR (dB) over missing-slice foreground, $R\in\{2,4,8\}$, except the "
         r"$R=16$ column (all families, out of distribution) and the rejection column ($R=4$ "
         r"uniform base, 30\% of interior acquired slices rejected in bursts). Arms with three "
         r"seeds are given as the mean over seeds, with the range of the seed means in "
         r"brackets below. $\Delta$ is the paired per-subject difference to IR3C on U1--U6, with its "
         r"95\% confidence interval. The IR3C row is retrained in the ablation harness and is "
         r"therefore not the same weights as the IR3C of the other tables. "
         r"Checkpoints are selected by the rule of Section~\ref{sec:impl}. "
         r"$^{a}$Trained with the loss computed on the unclamped output. "
         r"$^{b}$Every trained checkpoint fails the SSIM guardrail, "
         r"because SSIM on irregular validation masks falls after the first epoch "
         r"(Fig.~\ref{fig:c1curve}); the rule therefore returns the initial weights, which "
         r"equal linear interpolation exactly. The best trained checkpoint (epoch 1) gives "
         + f"{C1_best:.2f}" + r"\,dB pooled over all families and factors (linear: "
         + f"{lin_all:.2f}" + r"\,dB). $^{c}$The last checkpoint of the matched budget "
         r"(epoch 10), with no selection.}",
         r"\label{tab:formulation}",
         r"\scriptsize\setlength{\tabcolsep}{2.8pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccccccc@{}}",
         r"\toprule",
         r"Variant & Arm & Seeds & U0 & U1--U6 & U4 & $R=16$ & Rejection & "
         r"$\Delta$ (U1--U6) \\",
         r"\midrule",
         "Linear interpolation only & --- & --- & " +
         " & ".join(f"{lin[c[0]]:.2f}" for c in P3_COLS) + r" & --- \\"]
    info = {}
    for nm, arm, lab in rows:
        nseed = len(P3_SEEDS.get(arm, [arm]))
        if not os.path.exists(os.path.join(C.P3_EVAL, f"results_{arm}.csv")):
            t.append(r"\pendrow " + f"{nm} & {lab} & {nseed} & " +
                     " & ".join([r"\tbd"] * (len(P3_COLS) + 1)) + r" \\")
            continue
        cells, ranges = [], []
        for c in P3_COLS:
            v, seeds = _p3_seedavg(arm, c)
            cells.append(f"{v.mean():.2f}")
            # seed range on its own row, so the table fits the text width
            ranges.append(r"{\scriptsize[" + f"{min(seeds):.2f}, {max(seeds):.2f}" + "]}")
            info[(arm, c[0])] = v.mean()
        if arm == "A0_ir3c":
            dcell = "---"
        else:
            v, _ = _p3_seedavg(arm, P3_COLS[1])
            pr = C.paired(v, ref["irr"])
            info[(arm, "d_irr")] = pr
            dcell = (f"{C.signed(pr['mean'])} [{pr['lo']:.2f}, {pr['hi']:.2f}]"
                     .replace("[-", "[$-$").replace(", -", ", $-$"))
        name = r"\textbf{" + nm + "}" if arm == "A0_ir3c" else nm
        t.append(f"{name} & {lab} & {nseed} & " + " & ".join(cells) + f" & {dcell}" + r" \\")
        if nseed > 1:
            t[-1] += "[-0.5ex]"
            t.append(r" & & & " + " & ".join(ranges) + r" & \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_formulation.tex", "\n".join(t))
    info["linear"] = lin
    return info


# =========================================================================== loss terms (P3)
def tab_loss():
    """Loss-term leave-one-out (Ablation B), scored on image metrics AND downstream Dice,
    because the hypothesis is that the background term matters for the second only.
    B0 = A0_ir3c seed 42. Dice comes from p3_loss_downstream.py; cells stay \tbd until then."""
    d = pd.read_csv(os.path.join(C.ROOT, DS_CSV))
    lin_wt = [d[(d.method == "linear") & (d.R == R)]["WT_Dice"].mean() for R in C.TRAIN_R]
    dd = (pd.read_csv(C.P3_DOWNSTREAM, low_memory=False)
          if os.path.exists(os.path.join(os.path.dirname(C.P3_DOWNSTREAM), "STATUS.txt"))
          and "DONE" in open(os.path.join(os.path.dirname(C.P3_DOWNSTREAM), "STATUS.txt")).read()
          else None)
    rows = [
        ("Full objective (Eq.~\\ref{eq:loss})", "A0_ir3c", r"\texttt{B0\_ir3c}", "---"),
        ("No background term", "B1_no_background", r"\texttt{B1\_no\_background}",
         r"$0.30\,\mathcal{L}_{\mathrm{C}}^{\mathrm{bg}}$"),
        ("No structural term", "B2_no_structure", r"\texttt{B2\_no\_structure}",
         r"$0.10\,(1-\mathrm{SSIM})$"),
        ("No gradient term", "B3_no_gradient", r"\texttt{B3\_no\_gradient}",
         r"$0.05\,\mathcal{L}_{\nabla_z}^{\mathrm{fg}}$"),
    ]
    lin = dict(u0=C.p3_per_subject("A0_ir3c", ["U0"], metric="x0_psnr_masked").mean(),
               irr=C.p3_per_subject("A0_ir3c", C.NONUNIFORM, metric="x0_psnr_masked").mean(),
               ssim=C.p3_per_subject("A0_ir3c", metric="x0_ssim").mean(),
               bg=C.p3_per_subject("A0_ir3c", ["U0"], metric="x0_bg_haze").mean())
    t = [r"\begin{table*}[pos=t]",
         r"\caption{" + ("" if dd is not None else r"\pendlabel\ ") +
         r"Loss-term ablation on BraTS-GLI ($n=88$): each arm removes one term of "
         r"Eq.~(\ref{eq:loss}) and keeps everything else, including the $0.001\,\lVert\delta"
         r"\rVert_1$ term, the backbone, the initial weights, the data order and the matched "
         r"budget; one seed per arm. PSNR (dB) and SSIM are over missing-slice foreground, "
         r"$R\in\{2,4,8\}$; SSIM is pooled over all families. Background haze is the mean "
         r"predicted intensity on missing-slice background voxels, U0 ($\times10^{-3}$). WT "
         r"Dice is the downstream consistency on the pipeline as given, without brain mask "
         r"(column WT of Table~\ref{tab:bgmask}; U0, $n=88$). The "
         r"control \texttt{B0\_ir3c} is the same trained model as \texttt{A0\_ir3c} (seed 42) "
         r"in Table~\ref{tab:formulation}." +
         ("" if dd is not None else r" WT Dice of the ablation arms is pending.") + "}",
         r"\label{tab:loss}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllcccccccc@{}}",
         r"\toprule",
         r"& & & \multicolumn{2}{c}{PSNR $\uparrow$} & SSIM $\uparrow$ & Bg.\ haze $\downarrow$ & "
         r"\multicolumn{3}{c}{WT Dice $\uparrow$} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){8-10}",
         r"Variant & Arm & Removed term & U0 & U1--U6 & all & U0 & $R=2$ & $R=4$ & $R=8$ \\",
         r"\midrule",
         f"Linear interpolation only & --- & --- & {lin['u0']:.2f} & {lin['irr']:.2f} & "
         f"{lin['ssim']:.3f} & {1e3 * lin['bg']:.2f} & " +
         " & ".join(f"{v:.3f}" for v in lin_wt) + r" \\"]
    info = {}
    for nm, arm, lab, term in rows:
        u0 = C.p3_per_subject(arm, ["U0"]).mean()
        irr = C.p3_per_subject(arm, C.NONUNIFORM).mean()
        ss = C.p3_per_subject(arm, metric="ssim").mean()
        bg = C.p3_per_subject(arm, ["U0"], metric="bg_haze").mean()
        if dd is not None:
            key = f"P3_{arm}"
            wt = [dd[(dd.method == key) & (dd.R == R)]["WT_Dice"].mean() for R in C.TRAIN_R]
            wcells = [f"{v:.3f}" for v in wt]
            info[(arm, "wt")] = wt
        else:
            wcells = [TBD] * 3
        info[arm] = dict(u0=u0, irr=irr, ssim=ss, bg=bg)
        t.append(f"{nm} & {lab} & {term} & {u0:.2f} & {irr:.2f} & {ss:.3f} & {1e3 * bg:.2f} & "
                 + " & ".join(wcells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_loss.tex", "\n".join(t))
    info["linear"] = lin
    return info


# =========================================================================== pending: held-out family
def tab_heldout():
    """Leave-one-family-out (P4). Seen = A0 (same harness, seed and budget as the held-out
    models); uniform-only = best trained C1 checkpoint (its selection rule returns linear)."""
    pend = r"\cellcolor{pendbg}" + TBD
    held = {f: C.p4_per_subject(f) for f in C.NONUNIFORM}
    done = all(v is not None for v in held.values())
    t = [r"\begin{table}[pos=t]",
         r"\caption{" + ("" if done else r"\pendlabel\ ") +
         r"Generalisation to an unseen sampling family (BraTS-GLI, $n=88$, $R\in\{2,4,8\}$, "
         r"PSNR in dB). ``Seen'' is IR3C retrained in the ablation harness with all six "
         r"irregular families (\texttt{A0\_ir3c}, seed 42). ``Held out'' uses the same harness, "
         r"seed and budget, with that family removed from both the training masks and the "
         r"validation cells used for checkpoint selection. $\Delta$ is held out minus seen, "
         r"paired by subject, with its 95\% confidence interval. ``U0 only'' is trained "
         r"on U0 alone and reported at its best trained checkpoint, because the selection "
         r"rule returns the initial weights, which equal linear interpolation." +
         ("" if done else " Shaded cells are pending.") + "}",
         r"\label{tab:heldout}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccc@{}}",
         r"\toprule",
         r"Family & Linear & Seen & Held out & $\Delta$ [95\% CI] & U0 only \\", r"\midrule"]
    for f in C.NONUNIFORM:
        lv = C.p3_per_subject("A0_ir3c", [f], metric="x0_psnr_masked").mean()
        seen = C.p3_per_subject("A0_ir3c", [f])
        uni = C.p3_per_subject("C1_uniform_only@best", [f]).mean()
        if held[f] is None:
            hv, dv = pend, pend
        else:
            p = C.paired(held[f], seen)
            hv = f"{held[f].mean():.2f}"
            dv = f"{C.signed(p['mean'])} [{C.signed(p['lo'])}, {C.signed(p['hi'])}]"
        t.append(f"{f} & {lv:.2f} & {seen.mean():.2f} & {hv} & {dv} & {uni:.2f}" + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_heldout.tex", "\n".join(t))


# =========================================================================== mask realisations
P5_CELLS = os.path.join(C.ROOT, "runs/IR3C_MedIA_P5_realisations/cells_all.csv")
P5_ROWS = [("linear", "Linear"), ("bicubic", "Bicubic"), ("DCSRNmix", "DCSRN"),
           ("SAINT_impute", "SAINT"), ("ArSSR", "ArSSR"), ("I3Net_impute", "I$^3$Net"),
           ("IR3C", "IR3C (ours)")]
# SAINT / I3Net on the same five P5 masks per subject, through workaround A (P12)
P12_REAL = os.path.join(C.P12, "BraTS", "realisations")


def p5_cells():
    c = pd.read_csv(P5_CELLS)
    w = pd.concat(pd.read_csv(os.path.join(P12_REAL, f)) for f in sorted(os.listdir(P12_REAL)))
    w = w[w.method.isin(["SAINT_impute", "I3Net_impute"])]
    w = w.rename(columns={"mask_family": "family", "psnr_masked": "psnr"})
    return pd.concat([c, w[["subject", "family", "k", "method", "psnr"]]], ignore_index=True)


def tab_realisations():
    fams = C.NONUNIFORM
    c = p5_cells()
    c = c[c.k >= 0]
    g = c.groupby(["method", "family", "subject"]).psnr
    mu, sd = g.mean(), g.std(ddof=1)            # within-subject mean / SD over realisations
    t = [r"\begin{table*}[pos=t]",
         r"\caption{Sensitivity to the mask realisation (BraTS-GLI, $R=4$, $n=88$). Each "
         r"subject receives five independent masks per family, drawn with seeds disjoint from "
         r"the training and test seeds, instead of one mask shared by all subjects. Cells are "
         r"the mean over subjects of the within-subject mean PSNR (dB); parentheses give the "
         r"mean within-subject standard deviation across the five realisations. SAINT and "
         r"I$^3$Net use the imputation workaround, as in Table~\ref{tab:families}. $\Delta$ is "
         r"the paired difference between IR3C and the strongest comparator in that column, "
         r"with its 95\% confidence interval across subjects; the shared-mask row repeats it "
         r"for the single test mask of Table~\ref{tab:families} at $R=4$. ``IR3C wins'' is the "
         r"fraction of the 440 (subject, realisation) pairs in which IR3C has the highest "
         r"PSNR. Bold marks the best method per column.}",
         r"\label{tab:realisations}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
         r"\toprule",
         "Method & " + " & ".join(fams) + r" \\", r"\midrule"]
    best = {f: bold_idx([mu[(m, f)].mean() for m, _ in P5_ROWS]) for f in fams}
    for i, (m, nm) in enumerate(P5_ROWS):
        cells = []
        for f in fams:
            v = f"{mu[(m, f)].mean():.2f}"
            v = r"\textbf{" + v + "}" if best[f] == i else v
            cells.append(f"{v} ({sd[(m, f)].mean():.2f})")
        t.append((r"\textbf{" + nm + "}" if m == "IR3C" else nm) + " & " + " & ".join(cells) + r" \\")
    t.append(r"\midrule")
    w = c.pivot_table(index=["subject", "family", "k"], columns="method", values="psnr")
    others = [m for m, _ in P5_ROWS if m != "IR3C"]
    specs = dict(C.method_specs("BraTS"))
    shared_names = {"linear": "Linear", "bicubic": "Bicubic", "ArSSR": "ArSSR",
                    "DCSRNmix": "DCSRN", "SAINT_impute": "SAINT",
                    "I3Net_impute": "I$^3$Net", "IR3C": "IR3C"}
    d_real, ci, d_shared, wins, summary = [], [], [], [], {}
    for f in fams:
        ref = max(others, key=lambda m: mu[(m, f)].mean())
        pr = C.paired(mu[("IR3C", f)], mu[(ref, f)])
        sh = {m: C.per_subject("BraTS", specs[shared_names[m]], [f], [4]) for m, _ in P5_ROWS}
        sref = max(others, key=lambda m: sh[m].mean())
        ps = C.paired(sh["IR3C"], sh[sref])
        wf = w.xs(f, level="family")
        win = float((wf["IR3C"] > wf[others].max(axis=1)).mean())
        d_real.append(C.signed(pr["mean"]))
        ci.append(f"[{pr['lo']:.2f}, {pr['hi']:.2f}]")
        d_shared.append(f"{C.signed(ps['mean'])}")
        wins.append(f"{100 * win:.1f}\\%")
        summary[f] = dict(ref=ref, delta=pr, shared_ref=sref, shared=ps, win=win)
    t.append(r"$\Delta$ vs.\ best comparator & " + " & ".join(d_real) + r" \\")
    t.append(r"\quad 95\% CI & " + " & ".join(ci) + r" \\")
    t.append(r"$\Delta$, shared test mask & " + " & ".join(d_shared) + r" \\")
    t.append(r"IR3C wins & " + " & ".join(wins) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_realisations.tex", "\n".join(t))
    return summary


# =========================================================================== backbone
def tab_backbone():
    base = os.path.join(C.ROOT, "IR3C_Brats_Architecture_XAI_MI_V2/results")
    bench = json.load(open(os.path.join(base, "bench/bench.json")))["models"]
    arms = [("original", "MONAI U-Net (IR3C)", "abl_linear"),
            ("simplified", "Reduced bottleneck", "simplified_seed42"),
            ("depthwise", "Depthwise separable", "depthwise_seed42"),
            ("nnunet", "nnU-Net config.", "nnunet_seed42")]
    cells = {}
    for key, _, folder in arms:
        f = os.path.join(base, "eval", folder,
                         "test_cells.csv")
        e = pd.read_csv(f)
        e = e[e.R.isin(C.TRAIN_R)]
        cells[key] = (e[e.family == "U0"].groupby("subject").missing_psnr_masked.mean(),
                      e[e.family != "U0"].groupby("subject").missing_psnr_masked.mean())
    t = [r"\begin{table}[pos=t]",
         r"\caption{Backbone capacity (BraTS-GLI, $R\in\{2,4,8\}$, $n=88$, single seed). "
         r"The anchor, input profiles, loss and training budget are identical; only the "
         r"network that predicts the correction changes. $\Delta$ is the paired difference to "
         r"the IR3C backbone on U1--U6. Parameter counts and multiply--accumulate operations "
         r"(MACs) are for one full-volume forward pass. All backbones use the full 25-epoch "
         r"schedule, not the matched budget.}",
         r"\label{tab:backbone}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccc@{}}",
         r"\toprule",
         r"Backbone & Param.\ (M) & GMACs & U0 & U1--U6 & $\Delta$ \\", r"\midrule"]
    out = {}
    for key, nm, _ in arms:
        b = bench.get(key, {})
        par = b.get("params", {}).get("total", np.nan) / 1e6
        mac = b.get("macs", {}).get("macs_total", np.nan) / 1e9
        u0, irr = cells[key]
        if key == "original":
            dcell = "---"
        else:
            pr = C.paired(irr, cells["original"][1])
            dcell = C.signed(pr["mean"])
            out[key] = pr
        t.append(f"{nm} & {par:.2f} & {mac:.0f} & {u0.mean():.2f} & {irr.mean():.2f} & "
                 f"{dcell}" + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_backbone.tex", "\n".join(t))
    return out


# =========================================================================== cost
def tab_cost():
    prof = os.path.join(C.ROOT, "IR3C_experiments_V2/stage1_profiling")
    c = pd.read_csv(os.path.join(prof, "complexity_per_unit.csv"))
    r = pd.read_csv(os.path.join(prof, "fullvolume_runtime.csv"))
    rows = []
    for m, nm in (("DCSRN", "DCSRN"), ("SAINT", "SAINT"), ("ArSSR", "ArSSR"),
                  ("I3Net", r"I$^3$Net"), ("IR3C", "IR3C (ours)")):
        par = c[c.model == m].total_params.max() / 1e6
        per_R = r[r.model == m].groupby("R").recon_mean_s.mean()
        rows.append((nm, par, per_R.get(2, np.nan), per_R.get(4, np.nan), per_R.get(8, np.nan)))
    ir = rows[-1]
    t = [r"\begin{table}[pos=t]",
         r"\caption{Reconstruction time per BraTS-GLI volume ($240\times240\times153$), "
         r"measured end to end on one NVIDIA GB10 GPU at fp32 with batch size 1. Times "
         r"include patch extraction, sliding-window aggregation and output assembly, and are "
         r"averaged over test volumes and three repetitions.}",
         r"\label{tab:cost}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccc@{}}",
         r"\toprule",
         r"& & \multicolumn{3}{c}{Seconds per volume} \\", r"\cmidrule(lr){3-5}",
         r"Method & Params (M) & $R=2$ & $R=4$ & $R=8$ \\", r"\midrule"]
    for nm, par, a, b, cc in rows:
        t.append(f"{nm} & {par:.2f} & {a:.2f} & {b:.2f} & {cc:.2f}" + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_cost.tex", "\n".join(t))
    return rows


# =========================================================================== appendix detail
def tab_detail():
    """Per-dataset U0 table with all metrics (mean +/- sd), and family table with sd."""
    t = []
    rows = C.active(["Nearest", "Linear", "Cubic spline", "Bicubic", "DCSRN", "SAINT", "ArSSR",
                     "SA-INR", "I$^3$Net", "IR3C"])
    mets = [("psnr_masked", r"PSNR (dB) $\uparrow$", True, 2),
            ("ssim", r"SSIM $\uparrow$", True, 4),
            ("nmse", r"NMSE $\downarrow$", False, 4),
            ("mae", r"MAE $\downarrow$", False, 4)]
    for ds in C.DATASETS:
        specs = dict(C.method_specs(ds))
        vals = {(nm, m): C.per_subject(ds, specs[nm], ["U0"], C.TRAIN_R, m)
                for nm in rows for m, *_ in mets}
        t += [r"\begin{table*}[pos=t]",
              r"\caption{" + C.DS_LABEL[ds] + r", uniform sampling (U0), pooled over "
              r"$R\in\{2,4,8\}$. Mean $\pm$ standard deviation across " + str(C.DS_N[ds]) +
              r" test subjects, after averaging within subject. Bold marks the best method.}",
              r"\label{tab:detail-" + ds.lower() + "}",
              r"\small",
              r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
              r"\toprule", "Method & " + " & ".join(h for _, h, _, _ in mets) + r" \\",
              r"\midrule"]
        best = {m: bold_set([C.mean(vals[(nm, m)]) for nm in rows], hi, dec)
                for m, _, hi, dec in mets}
        for i, nm in enumerate(rows):
            if vals[(nm, "psnr_masked")] is None:
                t.append(r"\pendrow " + nm + " & " + " & ".join([TBD] * len(mets)) + r" \\")
                continue
            cells = []
            for m, _, _, dec in mets:
                mu, sd = C.mean_sd(vals[(nm, m)])
                s = f"{mu:.{dec}f} $\\pm$ {sd:.{dec}f}"
                cells.append(r"\textbf{" + s + "}" if i in best[m] else s)
            t.append(nm + " & " + " & ".join(cells) + r" \\")
        t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]

        frows = C.active(["Nearest", "Linear", "Cubic spline", "Bicubic", "DCSRN", "ArSSR", "SA-INR",
                          "IR3C"])
        fv = {(nm, f): C.per_subject(ds, specs[nm], [f]) for nm in frows for f in C.FAMILIES}
        t += [r"\begin{table*}[pos=t]",
              r"\caption{" + C.DS_LABEL[ds] + r", PSNR (dB) by sampling family, pooled over "
              r"$R\in\{2,4,8\}$. Mean $\pm$ standard deviation across test subjects.}",
              r"\label{tab:detailfam-" + ds.lower() + "}",
              r"\footnotesize",
              r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccc@{}}",
              r"\toprule", "Method & " + " & ".join(C.FAMILIES) + r" \\", r"\midrule"]
        best = {f: bold_set([C.mean(fv[(nm, f)]) for nm in frows]) for f in C.FAMILIES}
        for i, nm in enumerate(frows):
            if fv[(nm, "U0")] is None:
                t.append(r"\pendrow " + nm + " & " + " & ".join([TBD] * len(C.FAMILIES)) + r" \\")
                continue
            cells = []
            for f in C.FAMILIES:
                mu, sd = C.mean_sd(fv[(nm, f)])
                s = f"{mu:.2f} $\\pm$ {sd:.2f}"
                cells.append(r"\textbf{" + s + "}" if i in best[f] else s)
            t.append(nm + " & " + " & ".join(cells) + r" \\")
        t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_detail.tex", "\n".join(t))


def tab_budget():
    """Matched versus full training budget, all datasets, all families, R in {2,4,8}."""
    full_specs = {"BraTS": {"m": "IR3_full"}, "OAIZIB": {"m": "IR3C_OAIZIB"},
                  "IXI": {"m": "IR3C_IXI"}}
    t = [r"\begin{table}[pos=t]",
         r"\caption{Effect of the source training budget on IR3C (PSNR in dB, all families, "
         r"$R\in\{2,4,8\}$). ``Matched'' stops source training at 12,510 steps, the largest "
         r"budget given to any baseline, and is the model used in every comparison. ``Full'' "
         r"uses the complete 25-epoch schedule (selected at step 28,773). For OAIZIB and "
         r"IXI-tiny, the two rows differ only in the source checkpoint used to initialise "
         r"fine-tuning.}",
         r"\label{tab:budget}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}",
         r"\toprule", r"Dataset & Matched & Full & Full $-$ matched \\", r"\midrule"]
    for ds in C.DATASETS:
        m = C.per_subject(ds, dict(C.method_specs(ds))["IR3C"])
        f = C.per_subject(ds, full_specs[ds])
        pr = C.paired(f, m)
        t.append(f"{C.DS_LABEL[ds]} & {m.mean():.2f} & {f.mean():.2f} & "
                 f"{C.signed(pr['mean'])} [{pr['lo']:.2f}, {pr['hi']:.2f}]"
                 .replace("[-", "[$-$").replace(", -", ", $-$") + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_budget.tex", "\n".join(t))


def tab_lpips():
    """LPIPS on U0, reused from the audited V2 LPIPS sweep (IR3C rows as archived)."""
    sys.path.insert(0, os.path.join(C.ROOT, "IR3C_journal/IR3C_journal_V2"))
    import make_tables as V2  # noqa: E402
    rows = [("Linear", "linear"), ("Bicubic", "bicubic"), ("SAINT", None),
            ("ArSSR", "ArSSR_slowlr"), ("I$^3$Net", "I3Net"), ("IR3C", None)]
    t = [r"\begin{table}[pos=t]",
         r"\caption{LPIPS (AlexNet features, lower is better) on uniform sampling, pooled over "
         r"$R\in\{2,4,8\}$, mean across test subjects. Learned methods are not better than "
         r"classical interpolation on this metric (Section~\ref{sec:disc-metrics}). "
         r"$^{\ddagger}$Full-budget IR3C; LPIPS was not computed for the matched-budget "
         r"transfer models.}",
         r"\label{tab:lpips}", r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}",
         r"\toprule", r"Method & BraTS-GLI & OAIZIB & IXI-tiny \\", r"\midrule"]
    srcs = {"BraTS": dict(V2.brats_sources()), "OAIZIB": dict(V2.v2_sources("OAIZIB")),
            "IXI": dict(V2.v2_sources("IXI"))}
    lp = {ds: V2.load_lpips(ds) for ds in C.DATASETS}
    vals = {}
    for nm, _ in rows:
        key = {"I$^3$Net": "I3Net"}.get(nm, nm)
        for ds in C.DATASETS:
            spec = srcs[ds][key]
            s = V2.lpips_for(lp[ds], spec, ["U0"], C.TRAIN_R)
            vals[(nm, ds)] = None if s is None else s.mean()
    best = {ds: bold_idx([vals[(nm, ds)] for nm, _ in rows], False) for ds in C.DATASETS}
    for i, (nm, _) in enumerate(rows):
        cells = []
        for ds in C.DATASETS:
            v = vals[(nm, ds)]
            s = "---" if v is None else f"{v:.4f}"
            if nm == "IR3C" and ds != "BraTS" and v is not None:
                s += r"$^{\ddagger}$"
            cells.append(r"\textbf{" + s + "}" if best[ds] == i and v is not None else s)
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_lpips.tex", "\n".join(t))
    return vals


# =========================================================================== main
# =========================================================================== appendix VBM
def tab_vbm():
    """IXI-tiny grey-matter VBM (matched-budget models): significant area and net bias."""
    v = pd.read_csv(os.path.join(C.ROOT, "runs/IR3C_SliceReject_all/IXI/vbm_summary.csv"))
    v = v[v.tissue == "GM"]
    n = pd.read_csv(os.path.join(C.ROOT, "runs/IR3C_SliceReject_all/IXI/volumes_per_subject.csv"))
    n_subj = int(n.subject.nunique())
    conds = [("R2_none_p00", r"$R=2$"), ("R2_burst_p30", r"$R=2$, 30\% burst"),
             ("R4_none_p00", r"$R=4$"), ("R4_burst_p30", r"$R=4$, 30\% burst")]
    meths = [("linear", "Linear"), ("bicubic", "Bicubic"), ("DCSRNmix", "DCSRN"),
             ("SAINT_impute", "SAINT"), ("ArSSR", "ArSSR"), ("I3Net_impute", r"I$^3$Net"),
             ("IR3C", "IR3C (ours)")]
    t = [r"\begin{table*}[pos=!htbp]",
         r"\caption{Grey-matter voxel-based morphometry on IXI-tiny (" + str(n_subj) +
         r" test subjects, matched-budget models). Tissue probabilities from a prior-guided "
         r"Gaussian mixture, 8\,mm smoothing, paired $t$ test of reconstructed against "
         r"reference grey-matter density with sign-flip max-$|t|$ FWE control "
         r"($p_{\mathrm{FWE}}<0.005$, clusters $\ge338$\,mm$^3$). ``Sig.'' is the fraction "
         r"of the grey-matter mask with a significant difference (lower is better); "
         r"``Bias'' is the mean signed error of total grey-matter volume in mL (closer to "
         r"zero is better). Under rejection, SAINT and I$^3$Net use the imputation "
         r"workaround. Because every subject has its own rejection mask, a small "
         r"significant area indicates errors that are not consistent across subjects, not "
         r"necessarily small errors.}",
         r"\label{tab:vbm}", r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "cc" * len(conds) + r"@{}}",
         r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + lab + "}" for _, lab in conds) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(conds))),
         "Method & " + " & ".join([r"Sig.\ (\%)", "Bias (mL)"] * len(conds)) + r" \\",
         r"\midrule"]
    out = {}
    for m, nm in meths:
        cells = []
        for ck, _ in conds:
            r = v[(v.method == m) & (v.cond == ck)].iloc[0]
            cells += [f"{100 * r.sig_frac_of_mask:.1f}", f"${round(r.vol_bias_ml, 1) + 0.0:+.1f}$"]
            out[(m, ck)] = (float(r.sig_frac_of_mask), float(r.vol_bias_ml))
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_vbm.tex", "\n".join(t))
    return out


# =========================================================================== background control
def tab_bgmask():
    """Air fraction and WT Dice of the pipeline as given (P9 = archived P2 files), against
    the same reconstructions with the brain mask of the other three contrasts (P11)."""
    p = os.path.join(C.ROOT, "runs/IR3C_MedIA_P9_bgmask_downstream/bgmask_per_volume.csv")
    d = pd.read_csv(p)
    m11 = pd.read_csv(os.path.join(C.ROOT, DS_P11))
    n_subj = int(d.subject_id.nunique())
    meths = [("linear", "Linear"), ("bicubic", "Bicubic"), ("DCSRN_mixed", "DCSRN"),
             ("SAINT", "SAINT"), ("I3Net", r"I$^3$Net"), ("IR3_matched", "IR3C (ours)")]
    t = [r"\begin{table*}[pos=t]",
         r"\caption{Background control for the downstream endpoint (BraTS-GLI, U0, $n=" +
         str(n_subj) + r"$). ``Air'' is the percentage of voxels outside the head (zero "
         r"in the acquired FLAIR) that are nonzero in the restored reconstruction; the "
         r"segmenter z-scores each channel over its nonzero voxels, so these voxels change "
         r"its normalisation. WT Dice is against the network's prediction on the complete "
         r"input, for the pipeline as given, without a brain mask (WT), and with every FLAIR "
         r"input masked by the brain mask of the three fully acquired contrasts "
         r"(WT$_{\mathrm{brain}}$, as in Table~\ref{tab:downstream}). Re-segmenting the "
         r"unmodified reconstructions reproduces the archived Dice exactly.}",
         r"\label{tab:bgmask}", r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "ccc" * 3 + r"@{}}",
         r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$R={R}$}}" for R in (2, 4, 8)) + r" \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         "Method & " + " & ".join([r"Air (\%)", "WT", r"WT$_{\mathrm{brain}}$"] * 3)
         + r" \\", r"\midrule"]
    out = {}
    for m, nm in meths:
        cells = []
        for R in (2, 4, 8):
            z = d[(d.method == m) & (d.R == R)]
            b11 = m11[(m11.method == m) & (m11.R == R)]
            assert len(z) == len(b11) == n_subj, (m, R)
            fr, a, bb = 100 * z.bg_nonzero_frac.mean(), z.WT_dice_orig.mean(), b11.WT_dice.mean()
            cells += [f"{fr:.1f}", f"{a:.3f}", f"{bb:.3f}"]
            out[(m, R)] = (fr, a, bb, len(z))
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_bgmask.tex", "\n".join(t))
    return out


if __name__ == "__main__":
    facts = {}
    tab_datasets()
    facts["uniform_vs_saint"] = tab_uniform()
    facts["families"] = tab_families()
    facts["r16"] = tab_r16()
    facts["rejection"] = tab_rejection()
    tab_rejection_absolute()
    facts["downstream"] = tab_downstream()
    facts["rejection_downstream"] = tab_rejection_downstream()
    facts["anchor"] = tab_anchor()
    tab_formulation()
    tab_loss()
    tab_heldout()
    facts["realisations"] = tab_realisations()
    facts["backbone"] = tab_backbone()
    facts["cost"] = tab_cost()
    tab_detail()
    tab_budget()
    tab_vbm()
    facts["bgmask"] = tab_bgmask()
    facts["lpips"] = tab_lpips()

    # a plain-text digest of every number quoted in the prose, for cross-checking
    lines = []
    for (ds, R), p in zip([(d, R) for d in C.DATASETS for R in C.TRAIN_R],
                          facts["uniform_vs_saint"]):
        lines.append(f"U0 {ds} R{R}: IR3C-SAINT {p['mean']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}]"
                     f" win {p['win']:.2f} p {p['p']:.2g}")
    for (ds, c), (ref, p) in facts["families"].items():
        lines.append(f"FAM {ds} {c}: IR3C-{ref} {p['mean']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}]"
                     f" win {p['win']:.2f}")
    for k, v in facts["r16"].items():
        lines.append(f"R16 {k}: IR3C {v[0]:.2f} best other {v[1]:.2f}")
    for ds, res in facts["rejection"].items():
        for k, r in res.items():
            lines.append(f"SR {ds} {k}: IR3C {r['ir']:.2f} best {r['best']} {r['bestv']:.2f}"
                         f" d {r['mean']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] win {r['win']:.2f}"
                         f" padj {r['padj']:.2g}")
    floor, dvals, dpaired = facts["downstream"]
    lines.append(f"DS floor {floor}")
    for k, v in dvals.items():
        lines.append(f"DS {k}: " + ", ".join(f"{n}={x:.4f}" for n, x in v.items()))
    for R, pr in dpaired.items():
        lines.append(f"DS WT R{R}: IR3-lin {pr['lin']['mean']:+.4f} p {pr['lin']['p']:.2g}; "
                     f"IR3-SAINT {pr['saint']['mean']:+.4f} p {pr['saint']['p']:.2g}; "
                     f"matched-full {pr['full']['mean']:+.4f} p {pr['full']['p']:.2g}")
    for R, pr in dpaired.items():
        lines.append(f"DS WT R{R}: IR3-ceil {pr['ceil']['mean']:+.4f}, SAINT-ceil "
                     f"{pr['saint_ceil']['mean']:+.4f}, lin-ceil {pr['lin_ceil']['mean']:+.4f}; "
                     f"SAINT win-vs-ceil {1 - pr['saint_ceil']['win']:.2f}; IR3 vs SAINT win "
                     f"{pr['saint']['win']:.2f}; vs others "
                     + ", ".join(f"{n} {v['mean']:+.4f} p {v['p']:.2g}"
                                 for n, v in pr["others"].items()))
    for c, r in facts["rejection_downstream"].items():
        lines.append(f"SRDS {c}: IR3C-{r['ref']} {r['mean']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]"
                     f" win {r['win']:.2f} padj {r['padj']:.2g}")
    for (m, R), v in facts["bgmask"].items():
        lines.append(f"BG {m} R{R}: air {v[0]:.1f}% WT {v[1]:.4f} WTbrain {v[2]:.4f}")
    for k, (a, f) in facts["anchor"].items():
        lines.append(f"ANCHOR {k}: raw {a:.3f} final {f:.3f}")
    for f, r in facts["realisations"].items():
        lines.append(f"REAL {f}: IR3C-{r['ref']} {r['delta']['mean']:+.3f} "
                     f"[{r['delta']['lo']:+.3f},{r['delta']['hi']:+.3f}] shared IR3C-{r['shared_ref']} "
                     f"{r['shared']['mean']:+.3f} win {r['win']:.3f}")
    for k, p in facts["backbone"].items():
        lines.append(f"BACKBONE {k}: {p['mean']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}] win {p['win']:.2f}")
    for r in facts["cost"]:
        lines.append(f"COST {r}")
    for k, v in facts["lpips"].items():
        lines.append(f"LPIPS {k}: {v}")
    with open(os.path.join(C.PAPER, "scripts", "numbers_digest.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("  scripts/numbers_digest.txt")

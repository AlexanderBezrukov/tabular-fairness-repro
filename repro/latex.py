"""LaTeX table emission (booktabs / tabularx) for the survey's empirical section.

Four tables, to the exact schemas required by the protocol:
  1. performance_fairness.tex  (dataset, arch, method) x metrics, median (IQR)
  2. brittleness.tex           (dataset, method) x brittleness quantities
  3. disagreement.tex          method x median signed deltas vs unconstrained
  4. feasibility_matrix.tex    regenerated from a declared spec + programmatic
                               structural assertions (checkmark / circle / N/A)

Infeasible cells render explicitly as "N/A (structural)" or "N/A (unavail.)";
they are never blank or fabricated.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Display labels
# --------------------------------------------------------------------------- #
DATASET_LABEL = {
    "german": "German Credit", "compas": "COMPAS", "hmda": "HMDA",
    "wcld": "WCLD", "acs_employment": "ACS Employment",
    "acs_public_coverage": "ACS Public Cov.", "meps19": "MEPS19",
    "student_dropout": "Student Dropout", "oulad": "OULAD",
}
ARCH_LABEL = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "mlp": "MLP",
              "ft_transformer": "FT-Transf.", "tabpfn": "TabPFN"}
METHOD_LABEL = {
    "unconstrained": "Unconstrained", "data_centric": "Data-centric",
    "reweighing": "Reweighing", "disparate_impact_remover": "DI Remover",
    "expgrad_dp": "ExpGrad (DP)", "expgrad_eo": "ExpGrad (EO)",
    "fairgbm": "FairGBM", "adafair": "AdaFair", "adversarial": "Adversarial",
    "threshold_dp": "ThreshOpt (DP)", "threshold_eo": "ThreshOpt (EO)",
    "calibrated_eqodds": "Calib. EqOdds",
}
METRIC_LABEL = {
    "bal_acc": "bal-acc", "roc_auc": "ROC-AUC", "dp_diff": "DP-diff",
    "eo_diff": "EO-diff", "calib_ece": "calib-ECE", "di_ratio": "DI-ratio",
    "worst_subgroup": "worst-subgrp",
}

FAMILY_OF_ARCH = {"xgboost": "gbdt", "lightgbm": "gbdt", "mlp": "net",
                  "ft_transformer": "net", "tabpfn": "tabpfn"}


def _lab(d, k):
    return d.get(k, k.replace("_", r"\_"))


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{v:.{nd}f}"


def _fmt_med_iqr(med, iqr):
    if med is None or (isinstance(med, float) and np.isnan(med)):
        return "--"
    return f"{med:.3f} ({_fmt(iqr)})"


def _na(status):
    return {"structural": r"N/A (structural)",
            "unavailable": r"N/A (unavail.)",
            "error": r"N/A (error)",
            "not_run": r"N/A (pending)"}.get(status, r"N/A")


# --------------------------------------------------------------------------- #
# Declared feasibility spec (regenerable). Values: "run" | "proto" | "structural"
#   run        -> \checkmark  (feasible and exercised by the harness)
#   proto      -> $\circ$     (research-prototype, out of core)
#   structural -> N/A         (architecture-infeasible)
# --------------------------------------------------------------------------- #
FAMILIES = ["gbdt", "net", "tabpfn"]
FAMILY_HEADER = {"gbdt": "GBDT", "net": "Net", "tabpfn": "TabPFN"}

FEASIBILITY_SPEC = {
    # Detection
    "TreeSHAP":            {"gbdt": "run",        "net": "structural",  "tabpfn": "structural"},
    "Integrated Grad.":    {"gbdt": "structural", "net": "run",         "tabpfn": "proto"},
    "LRP / InsideBias":    {"gbdt": "structural", "net": "proto",       "tabpfn": "proto"},
    "IFBiD / TCAV / erasure": {"gbdt": "structural", "net": "proto",    "tabpfn": "proto"},
    # Mitigation — pre
    "Reweighing":          {"gbdt": "run",        "net": "run",         "tabpfn": "run"},
    "DI Remover":          {"gbdt": "run",        "net": "run",         "tabpfn": "run"},
    # Mitigation — in
    "ExpGrad (DP/EO)":     {"gbdt": "run",        "net": "run",         "tabpfn": "run"},
    "FairGBM":             {"gbdt": "run",        "net": "structural",  "tabpfn": "structural"},
    "AdaFair":             {"gbdt": "run",        "net": "structural",  "tabpfn": "structural"},
    "Adversarial debias.": {"gbdt": "structural", "net": "run",         "tabpfn": "structural"},
    # Mitigation — post
    "ThresholdOptimizer":  {"gbdt": "run",        "net": "run",         "tabpfn": "run"},
    "Calib. EqOdds":       {"gbdt": "run",        "net": "run",         "tabpfn": "run"},
}

# Which spec rows are validated by the programmatic structural assertions, and
# the assertion key that must hold for the (row, family) cell to be confirmed.
_ASSERT_BINDINGS = {
    ("TreeSHAP", "gbdt"): "treeshap_on_gbdt",
    ("TreeSHAP", "net"): "treeshap_on_net_fails_as_expected",
    ("Integrated Grad.", "net"): "ig_on_net",
    ("Integrated Grad.", "gbdt"): "ig_on_gbdt_structural_na",
}

_SYMBOL = {"run": r"\checkmark", "proto": r"$\circ$", "structural": r"N/A"}


# --------------------------------------------------------------------------- #
def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


# --------------------------------------------------------------------------- #
# Table 1: performance / fairness
# --------------------------------------------------------------------------- #
def emit_performance(perf: pd.DataFrame, markers: pd.DataFrame, cfg, out_dir):
    metrics = ["bal_acc", "dp_diff", "eo_diff", "calib_ece", "di_ratio",
               "worst_subgroup"]
    marker_map = {(r.dataset, r.arch, r.method): r.status
                  for r in markers.itertuples()}
    perf_map = {(r.dataset, r.arch, r.method): r for r in perf.itertuples()}

    lines = [
        r"% Auto-generated by repro.latex — do not edit by hand.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Predictive performance and fairness per (dataset, architecture, "
        r"method). Each cell is \textbf{median (IQR)} over stratified shuffle-splits. "
        r"DP-diff/EO-diff/worst-subgrp: lower is fairer; DI-ratio: closer to 1 is "
        r"fairer (four-fifths rule). Infeasible cells are marked N/A (structural).}",
        r"\label{tab:performance_fairness}",
        r"\begin{tabularx}{\textwidth}{ll l *{6}{Y}}",
        r"\toprule",
        "Dataset & Arch. & Method & " +
        " & ".join(METRIC_LABEL[m] for m in metrics) + r" \\",
        r"\midrule",
    ]

    last_ds = None
    for ds in cfg["datasets"]:
        for arch in cfg["architectures"]:
            for method in cfg["methods"]:
                key = (ds, arch, method)
                if key in perf_map:
                    r = perf_map[key]
                    cells = [_fmt_med_iqr(getattr(r, f"{m}_median"),
                                          getattr(r, f"{m}_iqr")) for m in metrics]
                elif key in marker_map:
                    na = _na(marker_map[key])
                    cells = [na] + [""] * (len(metrics) - 1)
                else:
                    continue
                ds_cell = _lab(DATASET_LABEL, ds) if ds != last_ds else ""
                if ds != last_ds and last_ds is not None:
                    lines.append(r"\midrule")
                last_ds = ds
                lines.append(
                    f"{ds_cell} & {_lab(ARCH_LABEL, arch)} & {_lab(METHOD_LABEL, method)} & "
                    + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}", ""]
    _write(os.path.join(out_dir, "performance_fairness.tex"), "\n".join(lines))


# --------------------------------------------------------------------------- #
# Table 2: brittleness
# --------------------------------------------------------------------------- #
def emit_brittleness(brit: pd.DataFrame, kendall_ds: dict, cfg, out_dir):
    lines = [
        r"% Auto-generated by repro.latex — do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Brittleness per (dataset, method), aggregated across "
        r"architectures. dispersion = IQR across splits; rank-instability = "
        r"fraction of splits whose per-split rank (by DP-diff) differs from the "
        r"aggregate rank; preproc-sensitivity = mean over splits of the metric "
        r"std across preprocessing configs.}",
        r"\label{tab:brittleness}",
        r"\begin{tabularx}{\columnwidth}{ll *{4}{Y}}",
        r"\toprule",
        r"Dataset & Method & disp.(DP) & disp.(EO) & rank-inst. & preproc-sens. \\",
        r"\midrule",
    ]
    last_ds = None
    for ds in cfg["datasets"]:
        sub = brit[brit["dataset"] == ds]
        ordered = [m for m in cfg["methods"] if m in set(sub["method"])]
        if last_ds is not None and len(ordered):
            lines.append(r"\midrule")
        for method in ordered:
            r = sub[sub["method"] == method].iloc[0]
            ds_cell = _lab(DATASET_LABEL, ds) if ds != last_ds else ""
            last_ds = ds
            lines.append(
                f"{ds_cell} & {_lab(METHOD_LABEL, method)} & "
                f"{_fmt(r['dispersion_dp'])} & {_fmt(r['dispersion_eo'])} & "
                f"{_fmt(r['rank_instability'])} & {_fmt(r['preprocessing_sensitivity'])} \\\\")
    # Footnote with dataset-level mean Kendall-tau of rankings.
    tau_str = ", ".join(f"{_lab(DATASET_LABEL, k)}: {_fmt(v)}"
                        for k, v in kendall_ds.items()) or "n/a"
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\par\vspace{2pt}\footnotesize Mean Kendall-$\tau$ of per-split method "
        r"rankings vs.\ aggregate (by DP-diff): " + tau_str + ".",
        r"\end{table}", "",
    ]
    _write(os.path.join(out_dir, "brittleness.tex"), "\n".join(lines))


# --------------------------------------------------------------------------- #
# Table 3: disagreement
# --------------------------------------------------------------------------- #
def emit_disagreement(dis: pd.DataFrame, cfg, out_dir):
    axes = ["dp_diff", "eo_diff", "calib_ece", "di_ratio", "worst_subgroup"]
    axis_lab = {"dp_diff": r"$\Delta$DP", "eo_diff": r"$\Delta$EO",
                "calib_ece": r"$\Delta$calib", "di_ratio": r"$\Delta$DI",
                "worst_subgroup": r"$\Delta$subgrp"}
    lines = [
        r"% Auto-generated by repro.latex — do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Median \emph{signed} change on each axis relative to the "
        r"unconstrained baseline, paired by (dataset, arch, split). Negative is "
        r"an improvement for DP/EO/calib/subgrp (gaps shrink); positive is an "
        r"improvement for DI-ratio. A method can improve one axis while worsening "
        r"another.}",
        r"\label{tab:disagreement}",
        r"\begin{tabularx}{\columnwidth}{l *{5}{Y}}",
        r"\toprule",
        "Method & " + " & ".join(axis_lab[a] for a in axes) + r" \\",
        r"\midrule",
    ]
    dmap = {r.method: r for r in dis.itertuples()}
    for method in cfg["methods"]:
        if method == "unconstrained" or method not in dmap:
            continue
        r = dmap[method]
        cells = [_fmt(getattr(r, f"d_{a}"), 3) for a in axes]
        lines.append(f"{_lab(METHOD_LABEL, method)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]
    _write(os.path.join(out_dir, "disagreement.tex"), "\n".join(lines))


# --------------------------------------------------------------------------- #
# Table 4: feasibility matrix
# --------------------------------------------------------------------------- #
# Maps each mitigation spec row to the method key(s) in the run, so the matrix
# can be cross-checked against what was actually exercised (has ok results).
ROW_TO_METHODS = {
    "Reweighing": ["reweighing"],
    "DI Remover": ["disparate_impact_remover"],
    "ExpGrad (DP/EO)": ["expgrad_dp", "expgrad_eo"],
    "FairGBM": ["fairgbm"],
    "AdaFair": ["adafair"],
    "Adversarial debias.": ["adversarial"],
    "ThresholdOptimizer": ["threshold_dp", "threshold_eo"],
    "Calib. EqOdds": ["calibrated_eqodds"],
}


def emit_feasibility(feasibility_runtime: dict, raw, cfg, out_dir):
    """Regenerate from the declared structural spec, then CROSS-CHECK against the
    actual run: a mitigation cell is \\checkmark only if it was genuinely
    exercised (has >=1 ok result); a structurally-feasible cell that was not run
    (e.g. research prototypes without maintained packages) is downgraded to $\\circ$.
    Detection cells keep the spec symbol + programmatic-assertion daggers."""
    agg = {}
    for ds, res in (feasibility_runtime or {}).items():
        for k, v in res.items():
            agg.setdefault(k, []).append(bool(v))
    assertion_ok = {k: (len(v) > 0 and all(v)) for k, v in agg.items()}

    # Which (family) x (method) combos were actually exercised (>=1 ok cell)?
    fam_archs = {}
    for arch in cfg["architectures"]:
        fam_archs.setdefault(FAMILY_OF_ARCH.get(arch, arch), []).append(arch)
    exercised = set()
    if raw is not None and len(raw):
        ok = raw[raw["status"] == "ok"]
        for fam, archs in fam_archs.items():
            sub = ok[ok["arch"].isin(archs)]
            for m in set(sub["method"]):
                exercised.add((fam, m))

    def cell(row, fam):
        spec = FEASIBILITY_SPEC[row][fam]
        # Detection rows: spec symbol + dagger (verified by attach/fail assertion).
        if row not in ROW_TO_METHODS:
            sym = _SYMBOL[spec]
            binding = _ASSERT_BINDINGS.get((row, fam))
            if binding is not None and assertion_ok.get(binding, False):
                sym = sym + r"$^{\dagger}$"
            return sym
        # Mitigation rows: cross-check against the actual run.
        if spec == "structural":
            return _SYMBOL["structural"]
        methods = ROW_TO_METHODS[row]
        if any((fam, m) in exercised for m in methods):
            return _SYMBOL["run"]                 # genuinely exercised
        return _SYMBOL["proto"]                   # feasible but not exercised here

    lines = [
        r"% Auto-generated by repro.latex — structural spec cross-checked against",
        r"% the actual run ($\dagger$ = verified by a programmatic attach/fail assertion).",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Feasibility matrix. \checkmark: feasible \emph{and exercised in "
        r"this run} (has $\geq 1$ successful result); $\circ$: structurally feasible "
        r"but not exercised here (research-prototype / out of core, or library "
        r"incompatible with the pinned stack); N/A: architecture-infeasible "
        r"(structural). $\dagger$ marks detection cells confirmed by a programmatic "
        r"attach/fail assertion at runtime.}",
        r"\label{tab:feasibility_matrix}",
        r"\begin{tabular}{l ccc}",
        r"\toprule",
        "Method / detector & " + " & ".join(FAMILY_HEADER[f] for f in FAMILIES) + r" \\",
        r"\midrule",
        r"\multicolumn{4}{l}{\emph{Detection}}\\",
    ]
    detection_rows = ["TreeSHAP", "Integrated Grad.", "LRP / InsideBias",
                      "IFBiD / TCAV / erasure"]
    mitig_rows = [r for r in FEASIBILITY_SPEC if r not in detection_rows]
    for row in detection_rows:
        lines.append(f"{row} & " + " & ".join(cell(row, f) for f in FAMILIES) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{4}{l}{\emph{Mitigation}}\\")
    for row in mitig_rows:
        lines.append(f"{row} & " + " & ".join(cell(row, f) for f in FAMILIES) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    _write(os.path.join(out_dir, "feasibility_matrix.tex"), "\n".join(lines))


# --------------------------------------------------------------------------- #
def emit_all(results, perf, markers, brit, kendall_ds, dis, cfg, out_dir):
    emit_performance(perf, markers, cfg, out_dir)
    emit_brittleness(brit, kendall_ds, cfg, out_dir)
    emit_disagreement(dis, cfg, out_dir)
    emit_feasibility(results["feasibility_runtime"], results.get("raw"), cfg, out_dir)

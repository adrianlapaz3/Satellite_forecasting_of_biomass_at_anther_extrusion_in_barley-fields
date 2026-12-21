"""Manuscript sensitivity analyses of the frozen APAR–RUE chain."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .manuscriptTables import KEYS, scores

EXPERIMENTS = ("E1", "E2", "E3", "E4")
SEASONS = ("Both", "2024", "2025")
METRICS = ["R2", "KGE", "MAE", "MAPE", "RMSE", "RRMSE", "MBE", "PBIAS"]
MANUSCRIPT_SHIFTS = (-14, -7, -3, 0, 3, 7, 14)


def _season(frame, label):
    return frame if label == "Both" else frame.loc[frame.season.eq(int(label))]


def endpointSensitivity(evaluation, primarySeed, lastDAS=146, shifts=MANUSCRIPT_SHIFTS):
    """Compare fixed models with displaced integration endpoints, without refitting.

    Returns available-point scores (original article estimand), common-support
    scores, and coverage. A date outside the modeled horizon must be missing,
    not clipped, extrapolated, or silently replaced by the last prediction.
    """
    shifts = sorted(set(shifts))
    if 0 not in shifts or any(int(s) != s for s in shifts):
        raise ValueError("Include zero and integer endpoint shifts.")
    shifts = [int(s) for s in shifts]
    modes = {"observed" if s == 0 else f"shift{s:+d}": s for s in shifts}
    data = evaluation.loc[
        evaluation.model.isin(EXPERIMENTS)
        & evaluation.seed.eq(primarySeed)
        & evaluation.scenario.eq("hybrid")
        & evaluation.dateMode.isin(modes)
    ].copy()
    data["shiftDAS"] = data.dateMode.map(modes).astype(int)
    unique = KEYS + ["model", "shiftDAS"]
    if data.empty or data.duplicated(unique).any():
        raise ValueError("Missing or duplicated primary shifted estimates.")
    base = data.loc[data.model.eq("E1") & data.shiftDAS.eq(0),
                    KEYS + ["DryAGB", "z65Das"]].copy()
    if (base.empty or base.duplicated(KEYS).any()
            or base.PointID.duplicated().any()
            or base.season.value_counts().to_dict() != {2024: 64, 2025: 55}
            or not np.isfinite(base[["DryAGB", "z65Das"]]).all().all()
            or (base.DryAGB <= 0).any()
            or not base.z65Das.between(0, lastDAS).all()):
        raise ValueError("Expected the complete primary inventory: 64 points in 2024 and 55 in 2025.")

    # Every configuration must share exactly the same identities, observed
    # biomass and observed sampling date at every shift (including missing
    # predictions beyond the modeled horizon).
    for model in EXPERIMENTS:
        for shift in shifts:
            subset = data.loc[data.model.eq(model) & data.shiftDAS.eq(shift)]
            check = subset.merge(base, on=KEYS, how="outer", validate="1:1",
                                 suffixes=("", "_ref"), indicator=True)
            if (len(check) != len(base) or not check["_merge"].eq("both").all()
                    or not check.DryAGB.eq(check.DryAGB_ref).all()
                    or not check.z65Das.eq(check.z65Das_ref).all()
                    or not check.endDas.eq(check.z65Das + shift).all()):
                raise ValueError(
                    f"Incomplete or inconsistent {model}, shift {shift:+d}. "
                    "Run Module 5 with runTimingSensitivity=True and the requested dateShifts."
                )
    horizon = data.endDas.between(0, lastDAS)
    finite = np.isfinite(data.estimatedAGB)
    if not finite.eq(horizon).all() or data.loc[~horizon, "estimatedAGB"].notna().any():
        raise ValueError("Shifted estimates must be finite exactly within the modeled horizon.")
    if "withinHorizon" in data and not data.withinHorizon.eq(horizon).all():
        raise ValueError("Saved endpoint coverage disagrees with the modeled horizon.")
    data["withinHorizon"] = horizon
    # Cumulative biomass cannot decrease as the integration endpoint advances.
    wide = data.pivot(index=KEYS + ["model"], columns="shiftDAS", values="estimatedAGB")
    if (np.diff(wide[shifts].to_numpy(), axis=1) < -1e-7).any():
        raise ValueError("Shifted biomass violates cumulative APAR mass balance.")

    # One fixed support shared by the seven offsets AND all four configurations.
    valid = data.groupby(KEYS, sort=False).withinHorizon.all().rename("commonSupport")
    data = data.merge(valid.reset_index(), on=KEYS, validate="m:1")
    population = base.merge(valid.reset_index(), on=KEYS, validate="1:1")
    availableRows, commonRows, coverage = [], [], []
    for season in SEASONS:
        pop = _season(population, season)
        frame = _season(data, season)
        commonN = int(pop.commonSupport.sum())
        if not commonN:
            raise ValueError(f"No common support in season {season}.")
        for model in EXPERIMENTS:
            for shift in shifts:
                values = frame.loc[frame.model.eq(model) & frame.shiftDAS.eq(shift)]
                fixed = values.loc[values.commonSupport]
                meta = dict(season=season, configuration=model, shiftDAS=shift)
                availableRows.append({**meta, **scores(values, len(pop))})
                commonRows.append({**meta, **scores(fixed, commonN)})
        # Coverage depends on dates, not on model performance.
        for shift in shifts:
            n = int((pop.z65Das + shift).between(0, lastDAS).sum())
            coverage.append(dict(season=season, shiftDAS=shift, expectedN=len(pop),
                                 availableN=n, excludedN=len(pop)-n, commonN=commonN))
    excluded = data.loc[data.model.eq("E1") & ~data.withinHorizon,
                        KEYS + ["z65Das", "shiftDAS", "endDas"]].copy()
    return (pd.DataFrame(availableRows), pd.DataFrame(commonRows),
            pd.DataFrame(coverage), excluded.reset_index(drop=True))


def articleTable(metrics, experiment):
    """Original displacement/RRMSE/PBIAS layout, with both Test seasons and n."""
    if experiment not in EXPERIMENTS:
        raise ValueError("Choose E1, E2, E3 or E4.")
    frame = metrics.loc[metrics.configuration.eq(experiment)]
    if frame.empty:
        raise ValueError(f"No sensitivity results for {experiment}.")
    columns = pd.MultiIndex.from_product([SEASONS, ["n", "RRMSE (%)", "PBIAS (%)"]])
    blocks = []
    for season in SEASONS:
        block = (frame.loc[frame.season.eq(season), ["shiftDAS", "n", "RRMSE", "PBIAS"]]
                 .set_index("shiftDAS", verify_integrity=True)
                 .sort_index().rename(columns={"RRMSE": "RRMSE (%)", "PBIAS": "PBIAS (%)"}))
        blocks.append(block)
    out = pd.concat(blocks, axis=1)
    out.columns = columns
    out.index.name = "Displacement (d)"
    return out


def _format(v, kind):
    if not np.isfinite(v):
        return "--"
    if kind == "n":
        return str(int(v))
    if kind == "PBIAS (%)":
        return f"{v:+.1f}" if round(v, 1) != 0 else "0.0"
    return f"{v:.1f}"


def exportTable(table, folder, name, experiment, common=False):
    """CSV plus LaTeX grouped-column tabular for the manuscript."""
    folder = Path(folder)
    flat = table.copy()
    flat.columns = [f"{s} {m}" for s, m in table.columns]
    flat.to_csv(folder / f"{name}.csv")
    method = "fixed common point support" if common else "available points at each displacement"
    lines = [
        f"% {experiment}, hybrid radiation, {method}; n is shown explicitly.",
        r"\begin{tabular}{@{}r*{9}{r}@{}}",
        r"\hline",
        r" & \multicolumn{3}{c}{Both Test seasons} & \multicolumn{3}{c}{2024 Test} & \multicolumn{3}{c}{2025 Test} \\",
        r"\cline{2-4}\cline{5-7}\cline{8-10}",
        r"Displacement (d) & $n$ & RRMSE (\%) & PBIAS (\%) & $n$ & RRMSE (\%) & PBIAS (\%) & $n$ & RRMSE (\%) & PBIAS (\%) \\",
        r"\hline",
    ]
    for shift, row in table.iterrows():
        values = [f"{int(shift):+d}" if shift != 0 else "0"]
        values.extend(_format(row[c], c[1]) for c in table.columns)
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    (folder / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def saveEndpointTables(available, common, coverage, excluded, folder, articleExperiment="E3"):
    """Retain the original long CSV and add manuscript-ready wide tables."""
    folder = Path(folder)
    cols = ["season", "configuration", "shiftDAS", "expectedN", "n", *METRICS]
    available[cols].to_csv(folder / "biomassTimingSensitivity.csv", index=False)
    common[cols].to_csv(folder / "biomassTimingSensitivityCommon.csv", index=False)
    coverage.to_csv(folder / "z65SensitivityCoverage.csv", index=False)
    excluded.to_csv(folder / "z65SensitivityExcludedPoints.csv", index=False)
    for experiment in EXPERIMENTS:
        for frame, suffix in ((available, ""), (common, "_common")):
            exportTable(articleTable(frame, experiment), folder,
                        f"z65_sensitivity_{experiment}{suffix}", experiment, bool(suffix))
    for frame, suffix in ((available, ""), (common, "_common")):
        exportTable(articleTable(frame, articleExperiment), folder,
                    f"z65_sensitivity{suffix}", articleExperiment, bool(suffix))


def plotEndpointSensitivity(metrics, common=False):
    """RRMSE/PBIAS versus Z65 displacement for all four primary models."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.5), sharex=True, sharey="row",
                             layout="constrained")
    colors = dict(zip(EXPERIMENTS, ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]))
    shifts = sorted(metrics.shiftDAS.unique())
    for col, season in enumerate(SEASONS):
        subset = metrics.loc[metrics.season.eq(season)]
        counts = subset.n
        nLabel = f"{counts.min()}" if counts.min() == counts.max() else f"{counts.min()}–{counts.max()}"
        title = "Both seasons" if season == "Both" else season
        axes[0, col].set_title(f"{title} (n = {nLabel})")
        for row, metric in enumerate(("RRMSE", "PBIAS")):
            ax = axes[row, col]
            for model in EXPERIMENTS:
                group = subset.loc[subset.configuration.eq(model)].sort_values("shiftDAS")
                ax.plot(group.shiftDAS, group[metric], "o-", color=colors[model],
                        linewidth=1.4, markersize=4, label=model)
            ax.axvline(0, color="0.4", linestyle=":", linewidth=1)
            if metric == "PBIAS":
                ax.axhline(0, color="0.5", linestyle="--", linewidth=.8)
            ax.set_xticks(shifts)
            ax.grid(axis="y", alpha=.18)
            if col == 0:
                ax.set_ylabel(f"{metric} (%)")
    axes[0, 0].legend(ncol=2, fontsize=8, loc="best", frameon=False)
    fig.supxlabel(r"Displacement from observed $Z_{65}$ (days)")
    fig.suptitle(r"Sensitivity to the $Z_{65}$ endpoint — hybrid radiation"
                 + (" (common support)" if common else " (available points)"))
    return fig


def radiationSensitivity(evaluation, primarySeed):
    """Compare observed/hybrid/full-climatology Rs with NDVI and Z65 held fixed."""
    names = {"hybrid": "Hybrid", "observed": "Rs_obs", "climatological": "Rs_clim"}
    rows = []
    for model in (*EXPERIMENTS, "Observed_reconstructed"):
        seed = primarySeed if model in EXPERIMENTS else -1
        frame = evaluation.loc[evaluation.model.eq(model) & evaluation.seed.eq(seed)
                               & evaluation.dateMode.eq("observed")
                               & evaluation.scenario.isin(names)].copy()
        if frame.empty and model == "Observed_reconstructed":
            continue  # Optional diagnostic reference.
        if frame.empty or frame.duplicated(KEYS + ["scenario"]).any():
            raise ValueError(f"Missing or duplicated radiation scenarios for {model}.")
        if not frame.endDas.eq(frame.z65Das).all():
            raise ValueError(f"Radiation comparison must use the observed endpoint: {model}.")
        wide = frame.pivot(index=KEYS, columns="scenario", values="estimatedAGB")
        if not set(names).issubset(wide.columns):
            raise ValueError(f"Incomplete radiation scenario set for {model}.")
        # Common identities within each model, with observed endpoint fixed.
        valid = wide[list(names)].apply(np.isfinite).all(axis=1)
        support = wide.index[valid].to_frame(index=False)
        base = frame.loc[frame.scenario.eq("hybrid"), KEYS]
        selected = frame.merge(support, on=KEYS, validate="m:1")
        for season in SEASONS:
            population = _season(base, season)
            subset = _season(selected, season)
            n = subset.loc[subset.scenario.eq("hybrid")].shape[0]
            metric = {}
            for scenario in names:
                sample = subset.loc[subset.scenario.eq(scenario)]
                metric[scenario] = scores(sample, len(population))
                if metric[scenario]["n"] != n:
                    raise ValueError("Radiation sensitivity support differs across scenarios.")
            for scenario in names:
                result = metric[scenario]
                rows.append(dict(
                    season=season, configuration=("NDVI_obs" if model == "Observed_reconstructed" else model),
                    radiation=names[scenario], **result,
                    deltaRRMSE=result["RRMSE"]-metric["hybrid"]["RRMSE"],
                    deltaPBIAS=result["PBIAS"]-metric["hybrid"]["PBIAS"]
                ))
    return pd.DataFrame(rows)

"""Manuscript-ready biomass comparisons, paired field bootstrap and scatter plots."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from .manuscriptTables import KEYS, GROUP, scores

EXPERIMENTS = ("E1", "E2", "E3", "E4")
FORECAST_MODELS = (
    *EXPERIMENTS, "Persistence", "Climatological_mean", "Anchored_climatology",
    "Parametric_curve", *("LightGBM_" + e for e in EXPERIMENTS),
)
DIRECT_PREDICTORS = {
    "REG_final": ("final",),
    "REG_mean": ("mean",),
    "REG_sum": ("sum",),
    "REG_apar": ("apar",),
    "REG_finalZ65": ("final", "z65Das"),
}
SEASONS = ("Both", "2024", "2025")
DISPLAY_NAMES = {
    "Persistence": "Persistence",
    "Climatological_mean": "Climatological mean",
    "Anchored_climatology": "Anchored climatology",
    "Parametric_curve": "Parametric curve",
    "REG_final": "REG NDVI62",
    "REG_mean": "REG mean NDVI",
    "REG_sum": "REG sum NDVI",
    "REG_apar": "REG cumulative APAR",
    "REG_finalZ65": "REG NDVI62 + DAS Z65",
    "Observed_reconstructed": "NDVI_obs",
}


def label(model, scenario, math=False):
    """Use short, unique presentation labels; leave internal scenario IDs unchanged."""
    name = DISPLAY_NAMES.get(model, model.replace("_", " "))
    if math:
        if model == "Observed_reconstructed":
            name = r"$\mathrm{NDVI}_{\mathrm{obs}}$"
        elif model == "REG_final":
            name = r"REG $\mathrm{NDVI}_{62}$"
        elif model == "REG_finalZ65":
            name = r"REG $\mathrm{NDVI}_{62}+\mathrm{DAS}_{Z_{65}}$"
    if scenario == "observed":
        name += r" + $R_{s,\mathrm{obs}}$" if math else " + Rs_obs"
    elif scenario == "climatological":
        name += r" + $R_{s,\mathrm{clim}}$" if math else " + Rs_clim"
    return name


def family(model):
    if model in EXPERIMENTS:
        return "Seq2Seq"
    if model.startswith("LightGBM_"):
        return "LightGBM"
    if model.startswith("REG_"):
        return "Direct regression"
    if model == "Observed_reconstructed":
        return "Retrospective"
    return "NDVI benchmark"


def identity(model, seed, scenario, dateMode):
    return f"{model}|{int(seed)}|{scenario}|{dateMode}"


def selectedRows(frame, primarySeed):
    """Primary seed for Seq2Seq; frozen non-Seq2Seq; observed endpoint or direct unused."""
    seq = frame.model.isin(EXPERIMENTS)
    chain = frame.scenario.isin(["hybrid", "observed", "climatological"]) & frame.dateMode.eq("observed")
    direct = frame.scenario.eq("direct") & (
        (frame.model.eq("REG_finalZ65") & frame.dateMode.eq("observed"))
        | (frame.model.isin([m for m in DIRECT_PREDICTORS if m != "REG_finalZ65"]) & frame.dateMode.eq("unused"))
    )
    return frame.loc[(chain | direct) & ((seq & frame.seed.eq(primarySeed)) | (~seq & frame.seed.eq(-1)))].copy()


def catalog(frame, primarySeed):
    out = selectedRows(frame, primarySeed)[GROUP].drop_duplicates().copy()
    out["configuration"] = [label(m, s) for m, s in zip(out.model, out.scenario)]
    out["mathLabel"] = [label(m, s, True) for m, s in zip(out.model, out.scenario)]
    out["family"] = out.model.map(family)
    out["configurationId"] = [identity(*row) for row in out[GROUP].itertuples(index=False, name=None)]
    # Predictive candidates first, diagnostic conditions last; fixed order within each.
    order = {m: i for i, m in enumerate((*FORECAST_MODELS, *DIRECT_PREDICTORS, "Observed_reconstructed"))}
    out["_modelOrder"] = out.model.map(order).fillna(len(order))
    out["_scenarioOrder"] = out.scenario.map({"hybrid": 0, "direct": 0, "observed": 1, "climatological": 2})
    out = out.sort_values(["_scenarioOrder", "_modelOrder", "model"]).drop(columns=["_modelOrder", "_scenarioOrder"])
    if out.configurationId.duplicated().any() or out.configuration.duplicated().any():
        raise ValueError("Ambiguous biomass configuration labels.")
    return out.reset_index(drop=True)


def decoratedMetrics(metrics, primarySeed):
    """All descriptive scenario metrics with readable configuration names."""
    cat = catalog(metrics, primarySeed)
    rows = selectedRows(metrics, primarySeed).merge(cat, on=GROUP, validate="m:1")
    rows["_order"] = rows.configurationId.map(dict(zip(cat.configurationId, range(len(cat)))))
    rows["_season"] = rows.season.map({s: i for i, s in enumerate(SEASONS)})
    return rows.sort_values(["_season", "_order"]).drop(columns=["_order", "_season"]).reset_index(drop=True)


METRICS = ["n", "R2", "KGE", "MAE", "MAPE", "RMSE", "RRMSE", "MBE", "PBIAS"]
ARTICLE_COLUMNS = ["season", "configuration", "mathLabel", *METRICS]
DECIMALS = {"n": 0, "R2": 2, "KGE": 2, "MAE": 0, "MAPE": 1, "RMSE": 0, "RRMSE": 1, "MBE": 0, "PBIAS": 1}


def _cell(value, decimals=None):
    if decimals is not None:
        return f"{value:.{decimals}f}" if pd.notna(value) and np.isfinite(value) else "--"
    return str(value)


def exportArticleTable(frame, folder, name):
    """Numeric CSV plus LaTeX tabular with typeset NDVI and radiation subscripts."""
    folder = Path(folder)
    frame[["season", "configuration", *METRICS]].to_csv(folder / f"{name}.csv", index=False)
    headers = [r"Season", r"Configuration", r"$n$", r"$R^2$", "KGE", "MAE", r"MAPE (\%)",
               "RMSE", r"RRMSE (\%)", "MBE", r"PBIAS (\%)"]
    lines = [r"\begin{tabular}{llrrrrrrrrr}", r"\hline", " & ".join(headers) + r" \\", r"\hline"]
    for row in frame[["season","mathLabel",*METRICS]].itertuples(index=False, name=None):
        values = [str(row[0]), str(row[1]), *[_cell(v, DECIMALS[m]) for m,v in zip(METRICS,row[2:])]]
        lines.append(" & ".join(values) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (folder / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def exportMetricTables(metrics, primarySeed, folder):
    rows = decoratedMetrics(metrics, primarySeed)
    # Original Table 6: Seq2Seq hybrid and the two retrospective NDVI references.
    manuscript = rows.loc[
        (rows.model.isin(EXPERIMENTS) & rows.scenario.eq("hybrid"))
        | (rows.model.eq("Observed_reconstructed") & rows.scenario.isin(["hybrid","observed"]))
    ]
    observed = rows.loc[rows.scenario.eq("observed")]
    predictive = rows.scenario.isin(["hybrid", "direct"]) & rows.model.ne("Observed_reconstructed")
    allModels = rows.loc[predictive | (rows.model.eq("Observed_reconstructed") & rows.scenario.isin(["hybrid","observed"]))]
    rows.to_csv(Path(folder)/"biomassMetricsLabeled.csv", index=False)
    exportArticleTable(manuscript, folder, "biomass_apar_rue")
    exportArticleTable(observed, folder, "biomass_observed_radiation")
    for season in SEASONS:
        exportArticleTable(allModels.loc[allModels.season.eq(season)], folder, f"biomass_metrics_{season}")
    return manuscript, allModels


def exportSupplementaryTables(metrics, strata, primarySeed, folder):
    """Human-readable supplementary tables without changing scientific data keys."""
    folder=Path(folder)
    labeled=decoratedMetrics(metrics,primarySeed)
    empirical=labeled.loc[
        labeled.scenario.eq("direct")
        | (labeled.scenario.eq("hybrid") & labeled.model.isin(["Climatological_mean","Anchored_climatology","Persistence"]))
    ]
    exportArticleTable(empirical,folder,"biomass_empirical_baselines")
    labeledStrata=selectedRows(strata,primarySeed)
    labeledStrata["configuration"]=[label(m,s) for m,s in zip(labeledStrata.model,labeledStrata.scenario)]
    labeledStrata[["season","stratum","category","configuration","expectedN",*METRICS]].to_csv(folder/"biomassStrataLabeled.csv",index=False)
    timing=metrics.loc[
        metrics.seed.eq(primarySeed)&metrics.model.isin(EXPERIMENTS)
        &metrics.scenario.eq("hybrid")&metrics.dateMode.str.startswith(("shift","observed"))
    ].copy()
    timing["configuration"]=timing.model
    timing["shiftDAS"]=pd.to_numeric(timing.dateMode.str.replace("shift","",regex=False).replace("observed","0"))
    timing=timing.sort_values(["season","model","shiftDAS"])
    timing[["season","configuration","shiftDAS","expectedN",*METRICS]].to_csv(folder/"biomassTimingSensitivity.csv",index=False)


def clusterWeights(points, resamples, seed):
    """Sample field-season clusters, independently within each campaign."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((resamples, len(points)), dtype=np.int32)
    for year in (2024, 2025):
        idx = np.flatnonzero(points.season.to_numpy() == year)
        field, inverse = np.unique(points.FieldID.iloc[idx].astype(str), return_inverse=True)
        if len(field) < 2:
            raise ValueError(f"Too few sampling fields: {year}")
        draw = rng.multinomial(len(field), np.full(len(field),1/len(field)), size=resamples)
        weights[:, idx] = draw[:, inverse]
    return weights


def refitDirect(points, weights, model, original):
    """Cross-season weighted OLS, using sampled opposite-season fields only."""
    X = np.column_stack([np.ones(len(points)), points[list(DIRECT_PREDICTORS[model])].to_numpy(float)])
    y = points.DryAGB.to_numpy(float)
    season = points.season.to_numpy()
    pred = np.full(weights.shape, np.nan)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid predictor for {model}")
    for held in (2024, 2025):
        test = season == held
        # Verify that the exported fit-free prediction and refit use the same design.
        fit, _, rank, _ = np.linalg.lstsq(X[~test], y[~test], rcond=None)
        if rank != X.shape[1]:
            raise ValueError(f"Rank deficient reference model: {model}")
        np.testing.assert_allclose(X[test] @ fit, original[test], atol=1e-6, rtol=1e-7)
        for b, w in enumerate(weights[:, ~test]):
            root = np.sqrt(w)
            beta, _, rank, _ = np.linalg.lstsq(X[~test]*root[:, None], y[~test]*root, rcond=None)
            if rank == X.shape[1]:
                pred[b, test] = X[test] @ beta
    return pred


def _rrmse(y, p, weight):
    """RRMSE of resampled points, honoring field multiplicity."""
    e2 = (p-y[None,:])**2
    n = weight.sum(axis=1)
    total = weight @ y
    error = np.sum(weight * e2, axis=1)
    return np.divide(100*np.sqrt(error*n), total, out=np.full(len(weight),np.nan), where=(total>0)&(n>0))


def compareFields(evaluation, predictors, primarySeed, resamples=2000, seed=42):
    """Common-support comparison, with shared field draws and refits for direct models.

    Returns a summary, pairwise contrasts and per-configuration coverage. Predictive
    candidates are separate from retrospective diagnostic configurations. Both-season
    scores are point-pooled rather than averages of per-year or per-field RRMSE.
    """
    if resamples < 100:
        raise ValueError("At least 100 bootstrap repetitions are required.")
    points = predictors.reset_index(drop=True).copy()
    if points.duplicated(KEYS).any() or points[KEYS].isna().any().any():
        raise ValueError("Invalid or duplicate point keys.")
    if not np.isfinite(points.DryAGB.to_numpy(float)).all() or not points.DryAGB.gt(0).all():
        raise ValueError("Invalid observed biomass.")
    selected = selectedRows(evaluation, primarySeed)
    cat = catalog(evaluation,primarySeed)
    ix = pd.MultiIndex.from_frame(points[KEYS])
    y = points.DryAGB.to_numpy(float)
    year = points.season.to_numpy()
    weights = clusterWeights(points, resamples, seed)
    estimate, replicate = {}, {}
    for row in cat.itertuples(index=False):
        sub = selected.loc[
            selected.model.eq(row.model) & selected.seed.eq(row.seed)
            & selected.scenario.eq(row.scenario) & selected.dateMode.eq(row.dateMode)
        ].set_index(KEYS, verify_integrity=True).reindex(ix)
        pred = sub.estimatedAGB.to_numpy(float)
        if not np.allclose(sub.DryAGB.dropna(), points.set_index(KEYS).loc[sub.DryAGB.dropna().index,"DryAGB"]):
            raise ValueError("Misaligned biomass reference.")
        estimate[row.configurationId] = pred
        if row.scenario == "direct":
            replicate[row.configurationId] = refitDirect(points,weights,row.model,pred)
        else:
            replicate[row.configurationId] = np.broadcast_to(pred,weights.shape)
    retrospective = cat.model.eq("Observed_reconstructed") & cat.scenario.isin(["hybrid","observed"])
    predictive = cat.scenario.isin(["hybrid","direct"]) & cat.model.ne("Observed_reconstructed")
    diagnostics = (cat.model.isin(EXPERIMENTS)&cat.scenario.isin(["hybrid","observed"])) | retrospective
    groups = {"predictive": cat.loc[predictive], "diagnostic": cat.loc[diagnostics]}
    summaries, contrasts, coverage = [], [], []
    for group, configurations in groups.items():
        ids = configurations.configurationId.tolist()
        if len(ids)<2:
            continue
        names = dict(zip(ids,configurations.configuration))
        models = dict(zip(ids,configurations.model))
        common = np.logical_and.reduce([np.isfinite(estimate[k]) for k in ids])
        for season in SEASONS:
            pop = np.ones(len(points),dtype=bool) if season=="Both" else year==int(season)
            keep=common & pop
            n=int(keep.sum())
            nFields=points.loc[keep,["season","FieldID"]].drop_duplicates().shape[0]
            # All candidates in a group/season share the same evaluation points and draws.
            boot, nominal = {}, {}
            for k in ids:
                coverage.append(dict(comparisonGroup=group,season=season,configurationId=k,configuration=names[k],
                    expectedN=int(pop.sum()),availableN=int((pop&np.isfinite(estimate[k])).sum()),commonN=n,commonFields=nFields))
                if n:
                    nominal[k]=100*np.sqrt(np.mean((estimate[k][keep]-y[keep])**2))/y[keep].mean()
                    boot[k]=_rrmse(y[keep],replicate[k][:,keep],weights[:,keep])
                else:
                    nominal[k]=np.nan
                    boot[k]=np.full(resamples,np.nan)
            valid=np.logical_and.reduce([np.isfinite(boot[k]) for k in ids])
            b=int(valid.sum())
            # Guard against misleading inference on tiny support or failed refits.
            enough = nFields>=2 and b>=0.95*resamples
            def interval(values):
                return tuple(np.quantile(values[valid],[.025,.975])) if enough else (np.nan,np.nan)
            base=dict(comparisonGroup=group,season=season,n=n,nFields=nFields,bootstrapValid=b,bootstrapRequested=resamples)
            for k in ids:
                lo,hi=interval(boot[k])
                summaries.append(dict(**base,configurationId=k,configuration=names[k],model=models[k],
                    RRMSE=nominal[k],lower95=lo,upper95=hi))
            for a,bid in combinations(ids,2):
                delta=nominal[a]-nominal[bid]
                difference = boot[a]-boot[bid]
                difference = np.where(np.abs(difference)<1e-10,0.0,difference)
                if abs(delta)<1e-10:
                    delta=0.0
                lo,hi=interval(difference)
                outcome=(names[bid]+" lower" if lo>0 else names[a]+" lower" if hi<0 else
                         "Not resolved" if enough else "Insufficient support")
                contrasts.append(dict(**base,configurationA=names[a],configurationB=names[bid],
                    modelA=models[a],modelB=models[bid],configurationIdA=a,configurationIdB=bid,
                    difference=delta,lower95=lo,upper95=hi,outcome=outcome))
    return pd.DataFrame(summaries), pd.DataFrame(contrasts), pd.DataFrame(coverage)


def comparisonTables(summary, contrasts, folder):
    """Save machine-readable exports and article-style primary E1–E4 tables."""
    folder=Path(folder)
    summary.to_csv(folder/"biomassField.csv",index=False)
    contrasts.to_csv(folder/"pairedBiomassContrasts.csv",index=False)
    main=summary.loc[(summary.comparisonGroup=="predictive") & summary.model.isin(EXPERIMENTS)]
    paired=contrasts.loc[(contrasts.comparisonGroup=="predictive") &
        contrasts.modelA.isin(EXPERIMENTS) & contrasts.modelB.isin(EXPERIMENTS)]
    main.to_csv(folder/"biomass_seq2seq_field.csv",index=False)
    paired.to_csv(folder/"biomass_seq2seq_contrasts.csv",index=False)
    # Article-style two-part table, one for each season. Keep unrounded CSV for use in analysis.
    for season in SEASONS:
        a=main.loc[main.season.eq(season)]
        c=paired.loc[paired.season.eq(season)]
        def ci(lo,hi):
            return f"[{lo:.2f}, {hi:.2f}]" if np.isfinite([lo,hi]).all() else "--"
        lines=[r"\begin{tabular}{lrrl}", r"\hline",
            r"Configuration & RRMSE (\%) & 95\% CI & \\", r"\hline"]
        for r in a.itertuples():
            lines.append(f"{r.configuration} & {_cell(r.RRMSE,2)} & {ci(r.lower95,r.upper95)} & " + r"\\")
        lines += [r"\hline",r"Contrast & Difference (pp) & 95\% CI & Outcome \\",r"\hline"]
        for r in c.itertuples():
            lines.append(f"{r.configurationA} $-$ {r.configurationB} & {_cell(r.difference,2)} & {ci(r.lower95,r.upper95)} & {r.outcome} " + r"\\")
        lines += [r"\hline",r"\end{tabular}"]
        (folder/f"biomass_field_{season}.tex").write_text("\n".join(lines)+"\n",encoding="utf8")
    return main, paired


def scatterFigures(evaluation, primarySeed, folder, show=True):
    """Plot all available primary predictive models plus diagnostic references.

    Common axis range across all figures. Point estimates are shown on x and
    destructive measurements on y, with metrics on each model's available points.
    """
    folder=Path(folder)
    cat=catalog(evaluation,primarySeed)
    rows=selectedRows(evaluation,primarySeed)
    keep=(cat.scenario.isin(["hybrid","direct"]) & cat.model.ne("Observed_reconstructed")) | (
        cat.model.eq("Observed_reconstructed") & cat.scenario.isin(["hybrid","observed"]))
    cat=cat.loc[keep]
    plots={}
    for r in cat.itertuples():
        sub=rows.loc[rows.model.eq(r.model)&rows.scenario.eq(r.scenario)&rows.seed.eq(r.seed)&rows.dateMode.eq(r.dateMode)]
        plots[r.configurationId]=sub.loc[np.isfinite(sub.estimatedAGB)&np.isfinite(sub.DryAGB)]
    finite=[f[["DryAGB","estimatedAGB"]].to_numpy().ravel() for f in plots.values() if len(f)]
    if not finite:
        raise ValueError("No finite biomass estimates to plot.")
    vals=np.concatenate(finite)
    low=min(0,np.floor(vals.min()/2500)*2500)
    high=max(2500,np.ceil(vals.max()/2500)*2500)
    palette={2024:"#2878B5",2025:"#E58A27"}
    outputs=[]
    for group,file in [("Seq2Seq","biomassObservedEstimated_Seq2Seq"),("LightGBM","biomassObservedEstimated_LightGBM"),
        ("NDVI benchmark","biomassObservedEstimated_NDVI_benchmarks"),("Direct regression","biomassObservedEstimated_direct"),
        ("Retrospective","biomassObservedEstimated_retrospective")]:
        models=cat.loc[cat.family.eq(group)]
        if models.empty:
            continue
        cols=2
        nrows=int(np.ceil(len(models)/cols))
        fig,axes=plt.subplots(nrows,cols,figsize=(7.8,3.65*nrows),sharex=True,sharey=True,squeeze=False,layout="constrained")
        for ax,r in zip(axes.flat,models.itertuples()):
            data=plots[r.configurationId]
            for season,color in palette.items():
                f=data.loc[data.season.eq(season)]
                ax.scatter(f.estimatedAGB,f.DryAGB,s=22,c=color,alpha=.72,edgecolors="none",label=str(season))
            ax.plot([low,high],[low,high],"--",color="0.35",lw=1,label="1:1")
            s=scores(data,len(data))
            annotation=f"n = {s['n']}\nKGE = {_cell(s['KGE'],2)}\nRMSE = {_cell(s['RMSE'],0)}\nRRMSE = {_cell(s['RRMSE'],1)}%\nMAE = {_cell(s['MAE'],0)}\nMAPE = {_cell(s['MAPE'],1)}%"
            ax.text(.97,.04,annotation,transform=ax.transAxes,ha="right",va="bottom",fontsize=7.5,
                bbox=dict(facecolor="white",alpha=.85,edgecolor="none",pad=2))
            ax.set_title(r.mathLabel,fontsize=10)
            ax.set(xlim=(low,high),ylim=(low,high),aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.tick_params(labelsize=8)
        for ax in list(axes.flat)[len(models):]:
            ax.set_visible(False)
        if len(models) % cols and len(models) > cols:
            axes.flat[len(models)-2].tick_params(labelbottom=True)
        axes[0,0].legend(loc="upper left",fontsize=7,frameon=False)
        fig.supxlabel(r"Estimated biomass at $Z_{65}$ ($\mathrm{kg\,ha^{-1}}$)",fontsize=10)
        fig.supylabel(r"Observed biomass at $Z_{65}$ ($\mathrm{kg\,ha^{-1}}$)",fontsize=10)
        fig.suptitle(f"Observed vs. estimated biomass — {group}",fontsize=12)
        for ext in ("png","pdf"):
            path=folder/f"{file}.{ext}"
            fig.savefig(path,dpi=300,bbox_inches="tight")
            outputs.append(path)
        if show:
            plt.show()
        plt.close(fig)
    return outputs

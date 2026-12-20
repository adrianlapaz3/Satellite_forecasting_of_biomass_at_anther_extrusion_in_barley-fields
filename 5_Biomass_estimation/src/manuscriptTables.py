"""Descriptive manuscript tables used by Module 5 and downstream comparisons."""

import numpy as np
import pandas as pd

KEYS = ["PointID", "FieldID", "season"]
GROUP = ["model", "seed", "scenario", "dateMode"]
PRIMARY = ["E1", "E2", "E3", "E4", "Observed_reconstructed"]


def radiationTable(points, days, scenarios):
    """Keep radiation inputs independent of the NDVI model and destructive AGB."""
    i = np.repeat(np.arange(len(points)), len(days))
    return points.iloc[i][KEYS + ["z65Das"]].reset_index(drop=True).assign(
        das=np.tile(days, len(points)),
        **{name: np.asarray(rs).ravel() for name, rs in scenarios.items()}
    )


def scores(frame, expected):
    """Same R2, KGE (2009), normalized RMSE and signed bias conventions as Module 3."""
    valid = frame.DryAGB.notna() & frame.estimatedAGB.notna()
    y = frame.loc[valid, "DryAGB"].to_numpy(dtype=float)
    x = frame.loc[valid, "estimatedAGB"].to_numpy(dtype=float)
    n = len(y)
    result = dict(n=n, expectedN=int(expected))
    names = ["R2", "KGE", "MAE", "MAPE", "RMSE", "RRMSE", "MBE", "PBIAS"]
    if not n:
        return {**result, **dict.fromkeys(names, np.nan)}
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Invalid biomass observations or predictions.")
    e = x - y
    sy, sx = y.std(), x.std()
    rmse = np.sqrt(np.mean(e**2))
    r2 = 1 - np.sum(e**2) / np.sum((y - y.mean())**2) if sy > 0 else np.nan
    kge = np.nan
    if sy > 0 and sx > 0 and n > 1:
        r = np.corrcoef(y, x)[0, 1]
        kge = 1 - np.sqrt((r-1)**2 + (sx/sy-1)**2 + (x.mean()/y.mean()-1)**2)
    return dict(
        **result, R2=r2, KGE=kge, MAE=np.mean(abs(e)),
        MAPE=100*np.mean(abs(e)/y), RMSE=rmse, RRMSE=100*rmse/y.mean(),
        MBE=e.mean(), PBIAS=100*e.sum()/y.sum(),
    )


def prepare(points, estimates, direct, primarySeed, rue):
    """Join outcomes only after forecasting, preserving scenarios and coverage."""
    if points.duplicated(KEYS).any():
        raise ValueError("Duplicate observed point records.")
    targets = points[KEYS + ["DryAGB", "z65Das", "Cultivar", "MZ"]]
    validChain = estimates.estimatedAGB.notna()
    np.testing.assert_allclose(
        estimates.loc[validChain, "estimatedAGB"],
        10*rue*estimates.loc[validChain, "aapar"],
    )
    reg = direct.assign(seed=-1, scenario="direct", aapar=np.nan, endDas=np.nan)
    allEstimates = pd.concat([estimates, reg], ignore_index=True, sort=False)
    if allEstimates.duplicated(KEYS + GROUP).any():
        raise ValueError("Duplicate model point estimates.")
    evaluation = allEstimates.merge(targets, on=KEYS, validate="m:1", how="left")
    if evaluation.DryAGB.isna().any():
        raise ValueError("An estimate has no matching destructive observation.")
    summary, strata = [], []
    for label in ("Both", "2024", "2025"):
        subset = evaluation if label == "Both" else evaluation[evaluation.season.eq(int(label))]
        population = targets if label == "Both" else targets[targets.season.eq(int(label))]
        for key, frame in subset.groupby(GROUP, sort=False):
            summary.append(dict(season=label, **dict(zip(GROUP,key)), **scores(frame, len(population))))

        primary = subset.loc[
            subset.scenario.eq("hybrid") & subset.dateMode.eq("observed")
            & subset.model.isin(PRIMARY) & subset.seed.isin([primarySeed,-1])
        ]
        # Fixed biomass classes and the originally recorded productivity zones.
        groups = {
            "Biomass": [
                ("<5000", population.DryAGB.lt(5000)),
                ("5000–7000", population.DryAGB.between(5000,7000)),
                (">7000", population.DryAGB.gt(7000)),
            ],
            "Productivity zone": [
                (zone, population.MZ.astype(str).str.strip().str.casefold().eq(zone.lower()))
                for zone in ("High","Medium","Low")
            ],
        }
        for stratum, classes in groups.items():
            for value, mask in classes:
                ids = population.loc[mask, "PointID"]
                for key, frame in primary.groupby(GROUP, sort=False):
                    strata.append(dict(season=label, stratum=stratum, category=value,
                        **dict(zip(GROUP,key)), **scores(frame[frame.PointID.isin(ids)], len(ids))))
    effective = evaluation.loc[
        evaluation.model.eq("Observed_reconstructed") & evaluation.scenario.eq("observed")
        & evaluation.dateMode.eq("observed"), KEYS+["DryAGB","aapar"]
    ].copy()
    effective["effectiveRUE"] = effective.DryAGB.div(10*effective.aapar.where(effective.aapar.gt(0)))
    return evaluation, pd.DataFrame(summary), pd.DataFrame(strata), effective


def radiationValidation(daily, forecastDAS):
    """Daily errors averaged by point, and errors of integrals across the same days."""
    f = daily.loc[daily.das.gt(forecastDAS) & daily.das.le(daily.z65Das)].copy()
    f["error"] = f.climatological-f.observed
    f["absoluteError"] = f.error.abs()
    f["squaredError"] = f.error**2
    rows = []
    for season, group in f.groupby("season"):
        by = group.groupby("PointID").agg(
            mse=("squaredError","mean"), mae=("absoluteError","mean"), mbe=("error","mean"),
            accumulatedError=("error","sum"), accumulatedObserved=("observed","sum"),
        )
        e = by.accumulatedError
        rows.append(dict(
            season=season, n=len(by), dailyRMSE=np.sqrt(by.mse).mean(),
            dailyMAE=by.mae.mean(), dailyMBE=by.mbe.mean(),
            accumulatedRMSE=np.sqrt(np.mean(e**2)), accumulatedMAE=e.abs().mean(),
            accumulatedMBE=e.mean(), accumulatedPBIAS=100*e.sum()/by.accumulatedObserved.sum(),
        ))
    return pd.DataFrame(rows)

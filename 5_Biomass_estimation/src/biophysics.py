"""Daily radiation, absorbed PAR and estimated biomass (MJ m-2, kg ha-1)."""

import numpy as np
import pandas as pd

DAYS = np.arange(147)


def expand(bins, days):
    """Linear interpolation at the original 0, 7, ..., 140 DAS anchors.

    The original chain clipped the DAILY interpolation, not the weekly forecasts.
    Missing diagnostic rows remain missing. A nine-bin input holds bin 8 through 62.
    """
    x = np.asarray(bins, dtype=float)
    if x.ndim != 2 or x.shape[1] not in (9, 21) or np.isinf(x).any():
        raise ValueError("Expected nine or 21 weekly NDVI values.")
    valid = np.isfinite(x).all(axis=1)
    if (np.isfinite(x).any(axis=1) & ~valid).any():
        raise ValueError("Partial weekly trajectory.")
    out = np.full((len(x), len(days)), np.nan)
    out[valid] = np.array(
        [np.interp(days, 7 * np.arange(x.shape[1]), v) for v in x[valid]]
    ).reshape(valid.sum(), len(days))
    return np.clip(out, 0, 1)


def greenFraction(ndvi, cfg):
    if cfg["a"] <= 0 or cfg["b"] <= 0:
        raise ValueError("Invalid fAPARg coefficients.")
    return np.clip(cfg["a"] * np.exp(cfg["b"] * ndvi), 0, 1)


def photosyntheticRadiation(rs, parFraction):
    if not 0 < parFraction <= 1 or not np.isfinite(rs).all() or (rs < 0).any():
        raise ValueError("Invalid incident radiation or PAR fraction.")
    return rs * parFraction


def absorbedRadiation(fraction, par):
    if fraction.shape != par.shape or ((fraction < 0) | (fraction > 1)).any():
        raise ValueError("Invalid fAPARg or incompatible radiation arrays.")
    return fraction * par


def cumulativeRadiation(apar):
    if (apar < 0).any():
        raise ValueError("Negative APAR.")
    return np.cumsum(apar, axis=-1, dtype=float)


def biomass(aapar, rue):
    if not np.isfinite(rue) or rue <= 0:
        raise ValueError("Invalid RUE.")
    return 10 * rue * aapar


def accumulate(fraction, rs, cfg):
    """Compatible helper for Module 6 field maps."""
    par = photosyntheticRadiation(rs, cfg["parFraction"])
    apar = absorbedRadiation(
        np.broadcast_to(fraction, np.broadcast_shapes(fraction.shape, par.shape)),
        np.broadcast_to(par, np.broadcast_shapes(fraction.shape, par.shape)),
    )
    total = cumulativeRadiation(apar)
    return par, apar, total, biomass(total, cfg["rue"])


def endpoints(points, folder):
    e = pd.read_parquet(folder / "endpoints.parquet")
    d = points.merge(e, on="PointID", validate="1:1", how="left")
    dates = pd.to_datetime(d.SamplingDate)
    if (
        not np.array_equal(d.PointID, points.PointID)
        or not dates.notna().all()
        or not ((dates - d.SowingDate).dt.days == d.z65Das).all()
        or not d.z65Das.between(63, 146).all()
    ):
        raise ValueError("Invalid observed Z65 endpoints.")
    d.z65Das = d.z65Das.astype(int)
    return d


def thermalDates(points, temp, base):
    """Cross-season sensitivity: only early temperatures of the held-out points."""
    gdd = np.maximum(temp - base, 0)
    dates = points.z65Das.to_numpy()
    y = points.season.to_numpy()
    result = np.zeros(len(y), int)
    for year in np.unique(y):
        fit = np.flatnonzero(y != year)
        target = np.mean([gdd[i, : dates[i] + 1].sum() for i in fit])
        rate = np.mean([gdd[i, 63 : dates[i] + 1].mean() for i in fit])
        if rate <= 0:
            raise ValueError("Invalid other-season thermal rate.")
        result[y == year] = 62 + np.ceil(
            np.maximum(0, target - gdd[y == year, :63].sum(axis=1)) / rate
        ).astype(int)
    return result


def directPredictors(points, encoder, observedRs, cfg):
    """Export the identical early predictors used for direct regression and bootstrap refits."""
    x = expand(encoder, np.arange(63))
    apar = accumulate(greenFraction(x, cfg), observedRs[:, :63], cfg)[1]
    return points[["PointID", "FieldID", "season", "DryAGB", "z65Das"]].assign(
        final=x[:, -1], mean=x.mean(1), sum=x.sum(1), apar=apar.sum(1)
    )


def direct(points, encoder, observedRs, cfg, thermal=None):
    """One-season fit, opposite-season held-out prediction. No forecast decoder."""
    predictors = directPredictors(points, encoder, observedRs, cfg)
    variables = {name: predictors[[name]].to_numpy() for name in ("final", "mean", "sum", "apar")}
    variables["finalZ65"] = predictors[["final", "z65Das"]].to_numpy()
    out, coefs = [], []
    for name, v in variables.items():
        for y in (2024, 2025):
            test = points.season.to_numpy() == y
            X = np.column_stack([np.ones(len(v)), v])
            beta, _, rank, _ = np.linalg.lstsq(
                X[~test], points.DryAGB.to_numpy()[~test], rcond=None
            )
            if rank != X.shape[1]:
                raise ValueError(f"Insufficient rank: REG_{name}")
            coefs.append(
                dict(
                    testSeason=y,
                    fitSeason=2025 if y == 2024 else 2024,
                    model="REG_" + name,
                    fitPoints=int((~test).sum()),
                    fitPointIds=points.PointID[~test].tolist(),
                    coefficients=beta.tolist(),
                )
            )
            modes = (
                ["observed", "thermal"]
                if name == "finalZ65" and thermal is not None
                else ["observed" if name == "finalZ65" else "unused"]
            )
            for mode in modes:
                design = X[test].copy()
                if mode == "thermal":
                    design[:, -1] = thermal[test]
                out.append(
                    points.loc[test, ["PointID", "FieldID", "season"]].assign(
                        model="REG_" + name, dateMode=mode, estimatedAGB=design @ beta
                    )
                )
    return pd.concat(out, ignore_index=True), coefs


def exportChain(
    points,
    weekly,
    daily,
    fractions,
    scenarios,
    par,
    apar,
    aapar,
    agb,
    folder,
    thermal=None,
    shifts=(),
):
    """Keep estimates separate from destructive observations; save all scenarios at endpoints."""
    keys = ["PointID", "FieldID", "season"]
    details, estimates, weeklyRows = [], [], []
    for (model, seed), bins in weekly.items():
        keep = np.isfinite(bins).all(axis=1)
        p = points.loc[keep].reset_index(drop=True)
        meta = p[keys].assign(model=model, seed=seed)
        weeklyRows.append(meta.assign(**{f"bin{i}": bins[keep, i] for i in range(21)}))
        z = p.z65Das.to_numpy()
        i, t = np.where(DAYS <= z[:, None])
        key = (model, seed, "hybrid")
        details.append(
            meta.iloc[i].assign(
                das=t,
                ndvi=daily[model, seed][keep][i, t],
                faparG=fractions[model, seed][keep][i, t],
                rs=scenarios["hybrid"][keep][i, t],
                par=par["hybrid"][keep][i, t],
                apar=apar[key][keep][i, t],
                aapar=aapar[key][keep][i, t],
                estimatedAGB=agb[key][keep][i, t],
            )
        )
        for scenario in scenarios:
            dates = {"observed": z}
            if scenario == "hybrid":
                if thermal is not None:
                    dates["thermal"] = thermal[keep]
                dates.update({f"shift{s:+d}": z + s for s in shifts})
            for dateMode, times in dates.items():
                valid = (times >= 0) & (times <= 146)
                values = np.full(len(p), np.nan)
                accumulated = np.full(len(p), np.nan)
                accumulated[valid] = aapar[model, seed, scenario][keep][np.flatnonzero(valid), times[valid]]
                values[valid] = agb[model, seed, scenario][keep][
                    np.flatnonzero(valid), times[valid]
                ]
                estimates.append(
                    meta.assign(
                        scenario=scenario,
                        dateMode=dateMode,
                        endDas=times,
                        withinHorizon=valid,
                        aapar=accumulated,
                        estimatedAGB=values,
                    )
                )
    result = pd.concat(estimates, ignore_index=True)
    detail = pd.concat(details, ignore_index=True)
    # Verify all exported hybrid endpoints against the daily mass balance.
    last = (
        detail.sort_values("das").groupby(keys + ["model", "seed"], sort=False).tail(1)
    )
    check = last.merge(
        result.query("scenario=='hybrid' and dateMode=='observed'"),
        on=keys + ["model", "seed"],
        validate="1:1",
        how="outer",
    )
    if not check.das.eq(check.endDas).all() or not np.allclose(
        check.estimatedAGB_x, check.estimatedAGB_y
    ):
        raise ValueError("Daily and Z65 endpoint estimates differ.")
    for name, frame in dict(
        dailyHybrid=detail,
        weeklyNdvi=pd.concat(weeklyRows, ignore_index=True),
        estimatedBiomass=result,
    ).items():
        frame.to_parquet(folder / f"{name}.parquet", index=False)
    return result

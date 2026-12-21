"""Apply the Module 5 biophysical chain at weekly endpoints."""
from importlib import import_module

import numpy as np
import pandas as pd

bio = import_module("5_Biomass_estimation.src.biophysics")
KEYS = ["PointID", "FieldID", "season", "model", "seed"]


def calculate(encoder, decoder, rs, configuration, numberOfWeeks=20):
    """Accumulate daily APAR from DAS 0, without resetting at week boundaries."""
    if not isinstance(numberOfWeeks, (int, np.integer)) or not 1 <= numberOfWeeks <= 21:
        raise ValueError("Select 1–21 complete weeks (0–146 DAS).")
    encoder, decoder, rs = map(np.asarray, (encoder, decoder, rs))
    if encoder.ndim != 2 or encoder.shape[1] != 9 or decoder.shape != (len(encoder), 12):
        raise ValueError("Expected 9 encoder and 12 decoder bins for every pixel.")
    days = np.arange(numberOfWeeks * 7)
    ends = days[6::7]
    if (not len(encoder) or not np.isfinite(encoder).all()
            or not np.isfinite(decoder).all() or rs.shape != days.shape):
        raise ValueError("Incomplete pixel NDVI or daily field radiation.")
    ndvi = bio.expand(np.column_stack([encoder, decoder]), days)
    fraction = bio.greenFraction(ndvi, configuration)
    par, apar, aapar, agb = bio.accumulate(fraction, rs, configuration)
    if not np.isfinite(agb).all() or (np.diff(agb, axis=1) < -1e-9).any():
        raise ValueError("Invalid cumulative biomass.")
    np.testing.assert_allclose(aapar[:, ends],
                               apar.reshape(len(encoder), numberOfWeeks, 7).sum(2).cumsum(1))
    return dict(days=days, ends=ends, ndvi=ndvi, faparG=fraction, par=par,
                apar=apar, aapar=aapar, agb=agb,
                weeklyAapar=aapar[:, ends], weeklyAGB=agb[:, ends])


def tables(pixels, field, experiment, seed, chain):
    """Long pixel-week table and equal-pixel descriptive summaries."""
    ends = chain["ends"]
    bins = np.arange(len(ends))
    n = len(pixels)
    if chain["weeklyAGB"].shape != (n, len(ends)):
        raise ValueError("Pixel and biomass rows do not align.")
    table = pixels.loc[pixels.index.repeat(len(ends))].reset_index(drop=True).assign(
        fieldId=str(field["fieldId"]), season=int(field["growingSeason"]),
        model=experiment, seed=seed,
        week=np.tile(bins, n), startDas=np.tile(bins * 7, n),
        endDas=np.tile(ends, n),
        inputStage=np.tile(np.where(bins < 8, "encoder",
                            np.where(bins == 8, "encoder_forecast_transition", "forecast")), n),
        aapar=chain["weeklyAapar"].ravel(),
        estimatedAGB=chain["weeklyAGB"].ravel(),
    )
    weekly = table.groupby(["week", "startDas", "endDas", "inputStage"], sort=True).agg(
        pixels=("pixelId", "size"),
        meanAAPAR=("aapar", "mean"),
        meanAGB=("estimatedAGB", "mean"),
        medianAGB=("estimatedAGB", "median"),
        p10AGB=("estimatedAGB", lambda x: x.quantile(.1)),
        p90AGB=("estimatedAGB", lambda x: x.quantile(.9)),
    ).reset_index()
    weekly["date"] = pd.Timestamp(field["sowingDate"]) + pd.to_timedelta(weekly.endDas, unit="D")
    daily = pd.DataFrame(dict(das=chain["days"], meanNDVI=chain["ndvi"].mean(0),
                              meanFaparG=chain["faparG"].mean(0), meanAPAR=chain["apar"].mean(0),
                              meanAAPAR=chain["aapar"].mean(0), meanAGB=chain["agb"].mean(0)))
    return table, weekly, daily


def pointWeekly(daily, final, rue, primarySeed):
    """Optional: exact Module 5 point endpoints plus complete weekly ends.

    The last, possibly partial week is kept at the observed Z65 DAS.
    These point trajectories must not be mistaken for weekly observations.
    """
    experiments = ["E1", "E2", "E3", "E4"]
    d = daily.loc[daily.model.isin(experiments) & daily.seed.eq(primarySeed)].copy()
    f = final.loc[final.model.isin(experiments) & final.seed.eq(primarySeed)
                  & final.scenario.eq("hybrid") & final.dateMode.eq("observed")]
    if d.empty or f.empty:
        raise ValueError("Run Module 5 for all primary experiments first.")
    d = d.sort_values(KEYS + ["das"]).reset_index(drop=True)
    group = d.groupby(KEYS, sort=False)
    if not d.das.eq(group.cumcount()).all() or not np.isfinite(d.apar).all() or (d.apar < 0).any():
        raise ValueError("Daily sequences must be complete from sowing.")
    d["aapar"] = group.apar.cumsum()
    np.testing.assert_allclose(bio.biomass(d.aapar, rue), d.estimatedAGB, rtol=1e-6)
    d["isZ65"] = d.das.eq(group.das.transform("max"))
    check = d.loc[d.isZ65, KEYS + ["das", "estimatedAGB"]].merge(
        f[KEYS + ["endDas", "estimatedAGB"]], on=KEYS, how="outer", validate="1:1")
    if not check.das.eq(check.endDas).all():
        raise ValueError("Point endpoints differ from Module 5.")
    np.testing.assert_allclose(check.estimatedAGB_x, check.estimatedAGB_y)
    d["week"] = d.das // 7
    d["completeWeek"] = d.das.mod(7).eq(6)
    return d.loc[d.completeWeek | d.isZ65,
                 KEYS + ["week", "das", "completeWeek", "isZ65", "aapar", "estimatedAGB"]]

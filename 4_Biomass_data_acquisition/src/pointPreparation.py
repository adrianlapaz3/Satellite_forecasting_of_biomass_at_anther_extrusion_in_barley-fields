"""Prepare ESU inputs using frozen Module 2 parameters."""

from importlib import import_module
import json
import pandas as pd
import numpy as np
from .pointAcquisition import digest, inventory, save


def api(name):
    return import_module("2_Satellite_data_preparation.src." + name)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load(folder):
    points = inventory(folder)
    directory = folder / "esu"
    hashes = read(directory / "manifest.json")["hashes"]
    if hashes["pointIndex"] != digest(folder / "pointIndex.parquet"):
        raise ValueError("Point inventory changed. Rerun 4.3.")
    tables = {}
    for name in ("early", "reference", "weather", "dailyWeather", "static"):
        path = directory / (name + ".parquet")
        if digest(path) != hashes[name]:
            raise ValueError(f"Stale {name}. Rerun 4.3.")
        tables[name] = pd.read_parquet(path)
        if set(tables[name].PointID) != set(points.PointID):
            raise ValueError(f"Unexpected IDs in {name}")
    return points, tables


def upstream(root):
    b = root / "2_Satellite_data_preparation" / "data"
    gap = b / "reconstructedNdvi/retrospective/gapFillingConfiguration.json"
    out = b / "forecastingDatasets/retrospective/forecastingDatasetConfiguration.json"
    g, f = read(gap), read(out)
    norm = read(out.parent / "auxiliaryNormalization.json")
    if (
        g["assignmentSha256"] != f["assignmentSha256"]
        or digest(gap) != f["ndviConfigurationSha256"]
        or f["partitionPolicy"] != "temporalHoldout2026"
        or f["partitionSeasons"]
        != dict(train=list(range(2019, 2024)), validation=[2026], test=[2024, 2025])
        or sorted(map(int, g["fitSeasons"])) != list(range(2019, 2024))
        or g["selectedMethod"] != "M3"
        or f["decoderReconstructed"]
        or norm["fitFieldIds"] != f["normalizationFitFieldIds"]
        or not set(map(str, norm["fitFieldIds"])).issubset(
            set(map(str, g["fitFieldIds"]))
        )
    ):
        raise ValueError("Inconsistent Module 2 training protocol.")

    def table(name):
        return pd.read_csv(gap.parent / name).sort_values("weeklyBin")

    ref = table("referenceIqrThresholds.csv")
    return dict(
        config=f,
        norm=norm,
        cfg=g["cleaningConfiguration"],
        earlyLimit=g["selectedEarlyThreshold"],
        threshold=ref.iloc[:9],
        ref=ref,
        clim=table("ndviClimatologies.csv")
        .query("sowingMonth==0")
        .ndviClimatology.to_numpy(),
        bounds=table("encoderReconstructionBounds.csv")[["minimum", "maximum"]]
        .to_numpy()
        .T,
    )


def clean(points, tables, u):
    def recover(name):
        d = tables[name].copy()
        d["pixelId"] = d.PointID
        observed = api("dataCleaning").recoverObservedNdvi(d)
        return (
            observed.pivot(index="pixelId", columns="weeklyBin", values="ndviObserved")
            .loc[points.PointID, range(21)]
            .to_numpy(dtype=float, copy=True)
        )

    def screen(values, limits):
        flags = api("ndviOutlierDetection").classifyNdviOutliers(
            values, limits, u["cfg"]["minimumNdvi"], u["cfg"]["maximumNdvi"]
        )
        return np.where(np.logical_or.reduce(flags), np.nan, values)

    early = screen(recover("early")[:, :9], u["threshold"])
    raw = recover("reference")
    full = screen(raw, u["ref"])
    f1, f2, f3, keep = api("cropDomainFiltering").classifyCropDomain(
        raw, u["cfg"], u["earlyLimit"]
    )
    counts = np.isfinite(early).sum(axis=1)
    audit = points[["PointID", "season"]].assign(
        observedBins=counts,
        missingBins=9 - counts,
        eligible=counts >= u["cfg"]["minimumObservedEncoderBins"],
        f1=f1,
        f2=f2,
        f3=f3,
        retrospectiveEligible=keep,
    )
    return early, full, audit


def reconstruct(early, u):
    return api("gapFilling").reconstructNdviTrajectory(
        early,
        "M3",
        u["clim"],
        u["cfg"]["minimumNdvi"],
        u["cfg"]["maximumNdvi"],
        u["bounds"],
    )


def normalize(points, tables, u):
    apply = api("auxiliaryInputNormalization").applyNormalization
    prepare = api("auxiliaryInputPreparation").prepareWeatherEncoder
    static = (
        tables["static"]
        .set_index("PointID", verify_integrity=True)
        .loc[points.PointID]
        .reset_index()
    )
    groups = tables["weather"].groupby("PointID")
    weather = pd.concat(
        [prepare(groups.get_group(i)) for i in points.PointID], ignore_index=True
    )
    s = apply(static, u["norm"]["static"])[u["config"]["staticDescriptors"]].to_numpy(
        dtype=float
    )
    w = apply(weather, u["norm"]["weather"])[u["config"]["weatherPredictors"]].to_numpy(
        dtype=float
    )
    return s, w.reshape(len(points), 9, 7)


def assemble(points, encoder, observed, reference, static, weather, u):
    arrays = dict(
        ids=points.PointID.to_numpy(dtype=np.int64),
        encoder=encoder,
        observed=observed,
        reference=reference,
        static=static,
        weather=weather,
    )
    for name, shape in dict(
        encoder=(9,), observed=(9,), reference=(21,), static=(3,), weather=(9, 7)
    ).items():
        x = arrays[name]
        if (
            x.shape != (len(points), *shape)
            or np.isinf(x).any()
            or (name not in ("observed", "reference") and np.isnan(x).any())
        ):
            raise ValueError("Invalid " + name)
    valid = np.isfinite(observed)
    np.testing.assert_allclose(encoder[valid], observed[valid], rtol=1e-6)
    return dict(**arrays, assignment=u["config"]["assignmentSha256"])


def export(folder, arrays, daily):
    if not np.array_equal(inventory(folder).PointID, arrays["ids"]):
        raise ValueError("Unexpected point order")
    days = daily.loc[daily.daysAfterSowing.between(0, 146)].pivot(
        index="PointID", columns="daysAfterSowing", values="solarRadiation"
    )
    if not np.isfinite(days.loc[arrays["ids"], range(147)]).all().all():
        raise ValueError("Missing radiation")
    (folder / "cache").mkdir(exist_ok=True)
    tmp = folder / "pointInputs.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    save(daily, folder / "pointWeather.parquet")
    tmp.replace(folder / "pointInputs.npz")

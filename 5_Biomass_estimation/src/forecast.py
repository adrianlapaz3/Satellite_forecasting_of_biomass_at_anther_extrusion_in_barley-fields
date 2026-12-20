"""Frozen NDVI models applied to the common set of biomass sampling points."""

from importlib import import_module
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

EXPERIMENTS = ("E1", "E2", "E3", "E4")
TRAIN_SEASONS = list(range(2019, 2024))
SEASONS = {"train": TRAIN_SEASONS, "validation": [2026], "test": [2024, 2025]}


def module(name):
    return import_module("3_NDVI_Seq2Seq_modelling.src." + name)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def loadInputs(samplingDirectory, compactDirectory):
    """Only predictor metadata is read here. No endpoint or response is loaded."""
    with np.load(samplingDirectory / "pointInputs.npz", allow_pickle=False) as f:
        a = dict(f)
    p = pd.read_parquet(samplingDirectory / "pointIndex.parquet")
    p = p.set_index("PointID", verify_integrity=True).loc[a["ids"]].reset_index()
    if (
        len(p) != 119
        or len(set(a["ids"])) != 119
        or p.season.value_counts().to_dict() != {2024: 64, 2025: 55}
    ):
        raise ValueError("Unexpected sampling inventory.")
    p.SowingDate = pd.to_datetime(p.SowingDate).dt.normalize()
    if not p.SowingDate.dt.year.eq(p.season).all():
        raise ValueError("Inconsistent sowing dates.")
    for name, tail in dict(
        encoder=(9,), observed=(9,), reference=(21,), static=(3,), weather=(9, 7)
    ).items():
        v = a[name]
        if (
            v.shape != (119, *tail)
            or np.isinf(v).any()
            or (name not in ("observed", "reference") and not np.isfinite(v).all())
        ):
            raise ValueError(f"Invalid {name} array.")
    valid = np.isfinite(a["observed"])
    np.testing.assert_allclose(a["encoder"][valid], a["observed"][valid], rtol=1e-6)
    cfg = read(compactDirectory / "datasetConfiguration.json")
    if (
        str(a["assignment"]) != cfg["assignmentSha256"]
        or cfg["partitionPolicy"] != "temporalHoldout2026"
        or cfg["partitionSeasons"] != SEASONS
        or cfg["encoderBins"] != list(range(9))
        or cfg["decoderBins"] != list(range(9, 21))
        or cfg["testReconstruction"]
    ):
        raise ValueError("Point inputs and trained models use different protocols.")
    # The compact manifest identifies the final Module 2 transformations.
    metadata = (
        samplingDirectory.parent.parent
        / "2_Satellite_data_preparation/data/forecastingDatasets/retrospective"
    )
    for name in ("forecastingDatasetConfiguration.json", "auxiliaryNormalization.json"):
        expected = cfg["sourceMetadataSha256"][name]
        if sha(metadata / name) != expected:
            raise ValueError(
                f"Module 2 metadata changed: {name}. Repeat preparation with the matching parameters."
            )
    return p, a, cfg


def features(a, experiment, flat=False):
    if experiment not in EXPERIMENTS:
        raise ValueError("Unknown experiment.")
    n = len(a["encoder"])
    blocks = [a["encoder"] if flat else a["encoder"][..., None]]
    if experiment in ("E2", "E4"):
        blocks.append(
            a["static"] if flat else np.broadcast_to(a["static"][:, None, :], (n, 9, 3))
        )
    if experiment in ("E3", "E4"):
        blocks.append(a["weather"].reshape(n, 63) if flat else a["weather"])
    return np.concatenate(blocks, axis=-1).astype("float32")


def seqPredict(directory, experiment, seed, x, digest):
    import tensorflow as tf

    path = directory / "3_3_Model_training/data" / experiment
    protocol = read(path / "trainingProtocol.json")
    if (
        protocol["experiment"] != experiment
        or protocol["primarySeed"] != 42
        or protocol["dataProvenance"]["compactConfigurationSha256"] != digest
    ):
        raise ValueError(f"Training provenance mismatch: {experiment}.")
    folder = path / f"seed_{seed}"
    module("modelTraining").readCompletedSeed(folder, protocol, seed)
    tf.keras.backend.clear_session()
    try:
        encoder, decoder = [
            tf.keras.models.load_model(folder / f"{name}.keras", compile=False)
            for name in ("encoder", "decoder")
        ]
        result = module("seq2seq").forecastAutoregressively(
            x, encoder, decoder, 12, showProgress=False
        )
    finally:
        tf.keras.backend.clear_session()
    return result


def forecast(directory, compactDirectory, a, seeds, includeSecondary=True):
    """Return raw weekly predictions, a completion report and artifact fingerprints."""
    digest = sha(compactDirectory / "datasetConfiguration.json")
    base = directory / "3_3_Model_training/data"
    bench = directory / "3_5_Benchmark_models/data"
    pred, report, fingerprints = {}, [], {}

    def frozen(path):
        p = read(path)
        if (
            p["compactConfigurationSha256"] != digest
            or p["trainSeasons"] != TRAIN_SEASONS
        ):
            raise ValueError(f"Incompatible benchmark: {path}")
        fingerprints[str(path.relative_to(directory))] = sha(path)
        return p

    def record(name, seed, status, detail=""):
        report.append(dict(model=name, seed=seed, status=status, detail=detail))

    # Only complete four-experiment seed groups enter the seed comparison.
    if not seeds or seeds[0] != 42 or len(seeds) != len(set(seeds)):
        raise ValueError("Seed 42 must be the primary model.")
    for seed in seeds:
        missing = [
            e
            for e in EXPERIMENTS
            if not (base / e / f"seed_{seed}" / "result.json").is_file()
        ]
        if missing:
            if seed == 42:
                raise FileNotFoundError(f"Primary seed 42 missing for {missing}")
            for e in EXPERIMENTS:
                record(e, seed, "unavailable", f"Incomplete seed group: {missing}")
            continue
        for e in EXPERIMENTS:
            pred[e, seed] = seqPredict(directory, e, seed, features(a, e), digest)
            record(e, seed, "complete")
            for f in (
                base / e / "trainingProtocol.json",
                base / e / f"seed_{seed}" / "result.json",
            ):
                fingerprints[str(f.relative_to(directory))] = sha(f)

    ref = module("referenceModels")
    protocol = frozen(bench / "Reference_models/referenceProtocol.json")
    c = pd.DataFrame(protocol["climatology"]).sort_values("weeklyBin")
    if c.weeklyBin.tolist() != list(range(8, 21)) or (c["count"] <= 0).any():
        raise ValueError("Expected observed Train climatology for bins 8–20.")
    for name in ref.REFERENCE_MODELS:
        pred[name, -1] = ref.forecastReference(
            name, a["encoder"], c.meanNdvi.to_numpy()
        )
        record(name, -1, "complete")

    if includeSecondary:
        p = bench / "Parametric_curve/parametricProtocol.json"
        if p.exists():
            protocol = frozen(p)
            pred["Parametric_curve", -1] = module("parametricCurve").forecastParametric(
                a["encoder"],
                protocol["populationCurve"],
                protocol["selectedAdaptation"],
            )
            record("Parametric_curve", -1, "complete")
        else:
            record("Parametric_curve", -1, "unavailable", str(p))
        p = bench / "LightGBM/lightgbmTrainingProtocol.json"
        for e in EXPERIMENTS:
            target = bench / "LightGBM/trained" / e
            name = "LightGBM_" + e
            if p.exists() and (target / "result.json").exists():
                protocol = frozen(p)
                gb = module("lightgbmBenchmark")
                gb.readTrained(target, protocol, e)
                fingerprints[str((target / "result.json").relative_to(directory))] = (
                    sha(target / "result.json")
                )
                pred[name, -1] = gb.forecastLightGBM(
                    features(a, e, True), gb.loadBoosters(target, e)
                )
                record(name, -1, "complete")
            else:
                record(name, -1, "unavailable", "Missing frozen model")
    for key, v in pred.items():
        if np.shape(v) != (len(a["encoder"]), 12) or not np.isfinite(v).all():
            raise ValueError(f"Invalid forecast: {key}")
    return pred, pd.DataFrame(report), fingerprints


def trajectories(a, pred, includeObserved=True):
    """Full raw weekly sequences. The diagnostic reference never enters forecasts."""
    result = {k: np.column_stack([a["encoder"], v]) for k, v in pred.items()}
    if includeObserved:
        ref = a["reference"].copy()
        keep = np.isfinite(ref[:, 9:]).any(axis=1) & (np.isfinite(ref).sum(axis=1) >= 2)
        for i in np.flatnonzero(keep):
            mask = np.isfinite(ref[i])
            ref[i] = np.interp(np.arange(21), np.flatnonzero(mask), ref[i, mask])
        ref[~keep] = np.nan
        if keep.any():
            result["Observed_reconstructed", -1] = ref
    return result

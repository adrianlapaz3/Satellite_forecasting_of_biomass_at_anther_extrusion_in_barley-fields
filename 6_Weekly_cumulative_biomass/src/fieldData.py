"""Read one held-out field, preserving frozen pixel identities and weather inputs."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pandas as pd

forecast = import_module("5_Biomass_estimation.src.forecast")
radiation = import_module("5_Biomass_estimation.src.radiation")


def canonicalDigest(value):
    # Same canonical JSON definition as Module 3.
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def loadConfiguration(source, compact):
    cfg = forecast.read(source / "configuration.json")
    compactCfg = forecast.read(compact / "datasetConfiguration.json")
    if (cfg["compactHash"] != forecast.sha(compact / "datasetConfiguration.json")
            or compactCfg["partitionPolicy"] != "temporalHoldout2026"
            or compactCfg["partitionSeasons"] != forecast.SEASONS
            or compactCfg["testReconstruction"]
            or compactCfg["encoderBins"] != list(range(9))
            or compactCfg["decoderBins"] != list(range(9, 21))
            or cfg["forecastDAS"] != 62 or cfg["lastDAS"] != 146
            or cfg["interpolationAnchors"] != list(range(0, 141, 7))
            or cfg["primarySeed"] != 42):
        raise ValueError("Module 5 and compact dataset protocols differ.")
    return cfg


def loadField(root, compact, fieldId):
    """Match a single compact Test field to its original polygon and pixel coordinates."""
    geom = import_module("1_Satellite_data_acquisition.src.fieldGeometries")
    storage = import_module("1_Satellite_data_acquisition.src.parquetStorage")
    from pyproj import Transformer
    from shapely.ops import transform

    fieldId = str(fieldId)
    test = compact / "test"
    inventory = pd.read_csv(test / "fieldMetadata.csv", dtype={"fieldId": str})
    row = inventory.loc[inventory.fieldId.eq(fieldId)]
    if len(row) != 1:
        raise ValueError(f"Field {fieldId} is not uniquely available in compact Test. Choose an ID from the inventory.")
    field = row.iloc[0].to_dict()
    if field["partition"] != "test" or field["growingSeason"] not in (2024, 2025):
        raise ValueError("Select a Test field from 2024 or 2025.")
    start, stop = int(field["startRow"]), int(field["endRow"])
    if not 0 <= start < stop or stop - start != int(field["numberForecastPixels"]):
        raise ValueError("Invalid compact field row range.")

    polygonPath = root / "data/fieldPolygonsGeoJson.csv"
    raw = pd.read_csv(polygonPath, encoding="utf-8-sig", dtype={"fieldId": str})
    raw = raw.loc[raw.fieldId.str.strip().eq(fieldId)]
    if len(raw) != 1:
        raise ValueError(f"Field {fieldId} requires exactly one polygon in {polygonPath}.")
    record = raw.iloc[0]
    sowing = pd.Timestamp(record.sowingDate).normalize()
    if sowing.year != int(field["growingSeason"]):
        raise ValueError("Polygon sowing season and compact Test season disagree.")
    geojson = geom.parseGeoJson(record.polygonGeoJson)
    geometry = geom.validateFieldGeometry(geojson)
    crs = geom.getFieldUtmEpsg(geojson)
    project = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    boundary = transform(project.transform, geometry)
    field.update(sowingDate=sowing.strftime("%Y-%m-%d"),
                 polygonGeoJson=geojson, crs=crs)

    def array(name):
        return np.load(test / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    ids = np.asarray(array("pixelId")[start:stop])
    ix = np.asarray(array("fieldIndex")[start:stop])
    encoder = np.asarray(array("ndviEncoder")[start:stop])
    if (len(ids) != stop - start or len(np.unique(ids)) != len(ids)
            or not np.all(ix == int(field["fieldIndex"]))
            or encoder.shape != (len(ids), 9) or not np.isfinite(encoder).all()):
        raise ValueError("Compact field rows or encoder values do not align.")
    ndviPath = storage.getDailyNdviPolygonParquetPath(
        fieldId, root / "1_Satellite_data_acquisition/data/dailyNdvi")
    if not ndviPath.exists():
        raise FileNotFoundError(f"Run Module 1.1 for {fieldId}: {ndviPath}")
    coords = pd.read_parquet(ndviPath, columns=["fieldId", "pixelId", "longitude", "latitude"])
    if not coords.fieldId.astype(str).eq(fieldId).all():
        raise ValueError("Coordinate parquet contains a different field.")
    coords = coords.drop(columns="fieldId").drop_duplicates().set_index("pixelId", verify_integrity=True)
    pixels = coords.reindex(ids).reset_index()
    if not np.isfinite(pixels[["longitude", "latitude"]]).all().all():
        raise ValueError("A compact pixel has no unique original coordinates.")
    pixels["easting"], pixels["northing"] = project.transform(
        pixels.longitude.to_numpy(), pixels.latitude.to_numpy())
    if pixels[["easting", "northing"]].duplicated().any():
        raise ValueError("Duplicated projected pixel centres.")
    field["coordinateFileSha256"] = forecast.sha(ndviPath)
    field["polygonFileSha256"] = forecast.sha(polygonPath)
    return field, pixels, encoder, boundary


def loadForecast(modelDirectory, compact, field, encoder, experiment, cfg, predictionSource="saved"):
    """Use the frozen primary Seq2Seq model; never choose a model on biomass Test."""
    if experiment not in forecast.EXPERIMENTS or predictionSource not in ("saved", "inference"):
        raise ValueError("Select E1–E4 and either saved or inference.")
    seed = cfg["primarySeed"]
    key = f"3_3_Model_training/data/{experiment}"
    training = modelDirectory / key
    trainingProtocol = forecast.read(training / "trainingProtocol.json")
    trainResult = forecast.read(training / f"seed_{seed}/result.json")
    fingerprints = cfg["modelFingerprints"]
    for name in ("trainingProtocol.json", f"seed_{seed}/result.json"):
        if forecast.sha(training / name) != fingerprints[f"{key}/{name}"]:
            raise ValueError(f"Frozen model differs from Module 5: {experiment}/{name}.")
    if trainingProtocol["dataProvenance"]["compactConfigurationSha256"] != cfg["compactHash"]:
        raise ValueError("Training and compact dataset differ.")
    evaluation = modelDirectory / "3_4_Experiment_evaluation/data" / experiment
    test = compact / "test"
    # Evaluation protocol binds the array identity to the frozen forecasts.
    evalProtocolPath = evaluation / "evaluationProtocol.json"
    protocol = forecast.read(evalProtocolPath) if evalProtocolPath.exists() else None
    hashes = {}
    required = ["fieldMetadata.csv", "pixelId.npy", "fieldIndex.npy", "ndviEncoder.npy"]
    if predictionSource == "inference":
        required.extend(["static.npy", "weather.npy"])
    if protocol is not None:
        if (protocol["experiment"] != experiment
                or protocol["compactConfigurationSha256"] != cfg["compactHash"]
                or protocol["trainingProtocolSha256"] != canonicalDigest(trainingProtocol)
                or protocol["modelResultSha256"][str(seed)] != canonicalDigest(trainResult)
                or protocol["encoderView"] != "M3"):
            raise ValueError("Evaluation protocol differs from the frozen model.")
        for name in required:
            hashes[name] = forecast.sha(test / name)
            if hashes[name] != protocol["testFileSha256"][name]:
                raise ValueError(f"Compact Test array changed: {name}")
    elif predictionSource == "saved":
        raise FileNotFoundError(f"Missing {evalProtocolPath}. Run 3.4 or choose predictionSource='inference'.")
    start, stop = int(field["startRow"]), int(field["endRow"])
    if predictionSource == "saved":
        output = evaluation / f"seed_{seed}"
        result = forecast.read(output / "result.json")
        path = output / "predictions.npy"
        digest = forecast.sha(path)
        if (result["status"] != "complete" or result["seed"] != seed
                or result["experiment"] != experiment
                or result["evaluationProtocolSha256"] != canonicalDigest(protocol)
                or digest != result["artifactSha256"]["predictions.npy"]):
            raise ValueError("Saved Test forecasts do not match their evaluation protocol.")
        predictions = np.load(path, mmap_mode="r", allow_pickle=False)
        if predictions.shape != (int(result["forecastRows"]), 12):
            raise ValueError("Invalid prediction shape.")
        decoder = np.asarray(predictions[start:stop])
        hashes["predictions.npy"] = digest
    else:
        # Only this field enters inference; use Module 5 feature order.
        i, n = int(field["fieldIndex"]), len(encoder)
        static = np.load(test / "static.npy", mmap_mode="r", allow_pickle=False)[i]
        weather = np.load(test / "weather.npy", mmap_mode="r", allow_pickle=False)[i]
        inputs = dict(encoder=encoder, static=np.broadcast_to(static, (n, 3)),
                      weather=np.broadcast_to(weather, (n, 9, 7)))
        if not all(np.isfinite(x).all() for x in inputs.values()):
            raise ValueError("Invalid field predictors.")
        decoder = forecast.seqPredict(modelDirectory, experiment, seed,
                                      forecast.features(inputs, experiment), cfg["compactHash"])
    if decoder.shape != (len(encoder), 12) or not np.isfinite(decoder).all():
        raise ValueError("Missing field forecasts.")
    return decoder, dict(source=predictionSource, seed=seed, experiment=experiment,
                         evaluationProtocolVerified=protocol is not None, hashes=hashes)


def hybridRadiation(root, field, days, cfg, cache, legacyCache, online):
    """Observed field Rs through 62 DAS and historical calendar-day mean thereafter."""
    weather = import_module("1_Satellite_data_acquisition.src.weatherDataDownload")
    fieldId = field["fieldId"]
    path = weather.getDailyWeatherPolygonParquetPath(
        fieldId, root / "1_Satellite_data_acquisition/data/dailyWeather")
    if not path.exists():
        raise FileNotFoundError(f"Run Module 1.2 for {fieldId}: {path}")
    # Match Module 1.2's configured legacy vertex mean.
    lat, lon = weather.calculateWeatherCoordinates(field["polygonGeoJson"], "legacyVertexMean")
    dates = pd.date_range(field["sowingDate"], periods=len(days))
    cutoff = int(cfg["forecastDAS"])
    if not np.array_equal(days, np.arange(len(days))):
        raise ValueError("Expected consecutive days from sowing.")
    earlyDays = days[days <= cutoff]
    table = pd.read_parquet(path, columns=["fieldId", "date", "daysAfterSowing", "solarRadiation"])
    if not table.fieldId.astype(str).eq(str(fieldId)).all():
        raise ValueError("Field weather does not match polygon identity.")
    early = table.loc[table.daysAfterSowing.isin(earlyDays)].set_index(
        "daysAfterSowing", verify_integrity=True).reindex(earlyDays)
    if not pd.DatetimeIndex(pd.to_datetime(early.date)).equals(dates[:len(earlyDays)]):
        raise ValueError("Missing field weather days or inconsistent sowing date.")
    actual = early.solarRadiation.to_numpy(dtype=float)
    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("Invalid observed early radiation.")
    rs = np.empty(len(days))
    rs[:len(earlyDays)] = actual
    historyReport = {}
    if len(days) > len(earlyDays):
        gridLat, gridLon = radiation.gridKey(SimpleNamespace(Latitude=lat, Longitude=lon), cfg["grid"])
        climatology, historyReport = radiation.history(
            gridLat, gridLon, tuple(cfg["years"]), cache, legacyCache, online)
        rs[len(earlyDays):] = climatology.reindex(
            dates[len(earlyDays):].strftime("%m-%d"))["mean"].to_numpy()
    if not np.isfinite(rs).all() or (rs < 0).any():
        raise ValueError("Missing historical calendar-day radiation.")
    values = pd.DataFrame(dict(date=dates, das=days, rs=rs,
                          source=np.where(days <= cutoff, "observed", "climatological")))
    return values, dict(weatherFileSha256=forecast.sha(path), latitude=lat, longitude=lon,
                        coordinateMethod="legacyVertexMean", history=historyReport)


def z65Marker(samplingDirectory, field, cfg):
    """Median sampled Z65 DAS for annotation only, not a model input."""
    pointPath = samplingDirectory / "pointIndex.parquet"
    endPath = samplingDirectory / "endpoints.parquet"
    if not pointPath.exists() or not endPath.exists():
        return None, pd.DataFrame()
    for path in (pointPath, endPath):
        if forecast.sha(path) != cfg["pointFileSha256"][path.name]:
            raise ValueError(f"Module 4 endpoint metadata changed: {path.name}. Rerun Module 5.")
    p = pd.read_parquet(pointPath)
    p = p.loc[p.FieldID.astype(str).eq(str(field["fieldId"]))
              & p.season.eq(field["growingSeason"])]
    if p.empty:
        return None, p
    e = p.merge(pd.read_parquet(endPath), on="PointID", validate="1:1")
    if len(e) != len(p) or not pd.to_datetime(e.SowingDate).eq(pd.Timestamp(field["sowingDate"])).all():
        raise ValueError("Sampled and polygon sowing dates differ; verify field identity.")
    if not e.z65Das.between(63, 146).all():
        raise ValueError("Invalid Z65 timing.")
    return float(e.z65Das.median()), e[["PointID", "z65Das", "SamplingDate"]]

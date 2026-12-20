"""Reuse module 1 daily extractions and frozen modules 2–3. No legacy pickle."""

from importlib import import_module
import numpy as np
import pandas as pd
from pyproj import Transformer
import json, hashlib


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def upstream(root):
    a = root / "1_Satellite_data_acquisition" / "data"
    b = root / "2_Satellite_data_preparation" / "data"
    c = (
        root
        / "3_NDVI_Seq2Seq_modelling"
        / "3_1_Horizon_construction"
        / "data"
        / "compactDatasetJointDevelopmentV3"
    )
    gap = b / "reconstructedNdvi/retrospective/gapFillingConfiguration.json"
    out = b / "forecastingDatasets/retrospective/forecastingDatasetConfiguration.json"
    g, f, t = map(read, [gap, out, c / "datasetConfiguration.json"])
    if (
        len({v["assignmentSha256"] for v in (g, f, t)}) != 1
        or t.get("partitionPolicy") != "temporalHoldout2026"
        or t["partitionSeasons"]
        != {
            "train": [2019, 2020, 2021, 2022, 2023],
            "validation": [2026],
            "test": [2024, 2025],
        }
        or g["selectedMethod"] != "M3"
        or t["testReconstruction"]
        or sorted(map(int, g["fitSeasons"])) != list(range(2019, 2024))
    ):
        raise ValueError("Incompatible temporal protocol or gap filling")
    if hashlib.sha256(gap.read_bytes()).hexdigest() != f["ndviConfigurationSha256"]:
        raise ValueError("Stale M3 configuration")
    norm = out.parent / "auxiliaryNormalization.json"
    for p in (norm, out):
        if (
            hashlib.sha256(p.read_bytes()).hexdigest()
            != t["sourceMetadataSha256"][p.name]
        ):
            raise ValueError(f"Stale {p}")
    table = lambda p: pd.read_csv(p).sort_values("weeklyBin")
    return dict(
        a=a,
        c=c,
        config=t,
        norm=read(norm),
        cfg=g["cleaningConfiguration"],
        earlyLimit=g["selectedEarlyThreshold"],
        threshold=table(gap.parent / "referenceIqrThresholds.csv").iloc[:9],
        ref=table(gap.parent / "referenceIqrThresholds.csv"),
        clim=table(gap.parent / "ndviClimatologies.csv")
        .query("sowingMonth==0")
        .ndviClimatology.to_numpy(),
        bounds=table(gap.parent / "encoderReconstructionBounds.csv")[
            ["minimum", "maximum"]
        ]
        .to_numpy()
        .T,
    )


def api(n, name):
    package = {
        1: "1_Satellite_data_acquisition",
        2: "2_Satellite_data_preparation",
        3: "3_NDVI_Seq2Seq_modelling",
    }[n]
    return import_module(f"{package}.src.{name}")


def getPixel(p, field, a, cache, project):
    file = a / "dailyNdvi" / f"{field}_dailyNdviPolygon.parquet"
    source = "module1"
    if not file.exists():
        source = "ESU footprint"
        key = f"point_{p.PointID}_{p.Latitude}_{p.Longitude}_{p.SowingDate:%Y%m%d}"
        file = cache / f"{key}_dailyNdviPolygon.parquet"
        if not file.exists():
            if not project:
                raise FileNotFoundError(
                    f"{field}: missing daily parquet. Supply a field alias or EE project."
                )
            import ee
            from shapely.geometry import box, mapping
            from shapely.ops import transform

            ee.Initialize(project=project)
            zone = 32700 + int((180 + p.Longitude) // 6) + 1
            xy = Transformer.from_crs(4326, zone, always_xy=True)
            x, y = xy.transform(p.Longitude, p.Latitude)
            geo = transform(
                Transformer.from_crs(zone, 4326, always_xy=True).transform,
                box(x - 10, y - 10, x + 10, y + 10),
            )
            result = api(1, "ndviDataDownload").downloadDailyNdviPolygon(
                key, json.loads(json.dumps(mapping(geo))), p.SowingDate, cache
            )
            if not file.exists():
                raise ValueError(str(result))
    d = pd.read_parquet(file)
    if not ((pd.to_datetime(d.date) - p.SowingDate).dt.days == d.daysAfterSowing).all():
        raise ValueError("Sowing date mismatch")
    u = d[["pixelId", "longitude", "latitude"]].drop_duplicates()
    if not u.pixelId.is_unique:
        raise ValueError("Ambiguous pixel coordinates")
    tr = Transformer.from_crs(
        4326, 32700 + int((180 + p.Longitude) // 6) + 1, always_xy=True
    )
    x, y = tr.transform(p.Longitude, p.Latitude)
    xx, yy = tr.transform(u.longitude.to_numpy(), u.latitude.to_numpy())
    k = np.hypot(xx - x, yy - y).argmin()
    if max(abs(xx[k] - x), abs(yy[k] - y)) > 10.05:
        raise ValueError("No 20 m pixel covers the ESU centre")
    pid = int(u.pixelId.iloc[k])
    return d[d.pixelId == pid], dict(
        pixelId=pid, offsetM=float(np.hypot(xx[k] - x, yy[k] - y)), source=source
    )


def pointNdvi(d, u, audit=None):
    wb = api(1, "weeklyBinning")
    dc = api(2, "dataCleaning")
    flags = api(2, "ndviOutlierDetection")
    gap = api(2, "gapFilling")
    low, high = [u["cfg"][s] for s in ["minimumNdvi", "maximumNdvi"]]

    def screen(frame, n, thresholds):
        values = (
            dc.recoverObservedNdvi(wb.buildWeeklyNdvi(frame))
            .ndviObserved.to_numpy()[:n]
            .copy()[None, :]
        )
        values[
            np.logical_or.reduce(
                flags.classifyNdviOutliers(values, thresholds, low, high)
            )
        ] = np.nan
        return values

    early = screen(d[d.daysAfterSowing <= 62], 9, u["threshold"])
    enc = gap.reconstructNdviTrajectory(early, "M3", u["clim"], low, high, u["bounds"])[
        0
    ]
    if audit is not None:
        raw = dc.recoverObservedNdvi(wb.buildWeeklyNdvi(d)).ndviObserved.to_numpy()[
            None, :
        ]
        f1, f2, f3, keep = api(2, "cropDomainFiltering").classifyCropDomain(
            raw, u["cfg"], u["earlyLimit"]
        )
        audit.update(f1=f1[0], f2=f2[0], f3=f3[0], retrospectiveEligible=bool(keep[0]))
    full = screen(d, 21, u["ref"])[0]
    return enc, early[0], full


def power(lat, lon, start, end, cache, online):
    key = cache / f"power_{lat}_{lon}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    if not key.exists():
        if not online:
            raise FileNotFoundError(f"Enable NASA POWER download or provide {key}")
        data = api(1, "weatherDataDownload").downloadDailyWeather(lat, lon, start, end)
        data.to_parquet(key, index=False)
    data = pd.read_parquet(key)
    if not pd.DatetimeIndex(data.date).equals(pd.date_range(start, end)):
        raise ValueError("Incomplete weather cache")
    return data


from pathlib import Path
import traceback


class IncompletePoints(ValueError):
    def __init__(self, coverage, folder):
        self.coverage = coverage
        failed = coverage[coverage.status != "ok"]
        summary = failed.groupby(["stage", "errorType"]).size().to_dict()
        super().__init__(
            f'{len(failed)}/{len(coverage)} points failed. {summary}. First failure: {failed.iloc[0].status}. See {folder / "coverage.csv"}. No new model inputs exported.'
        )


def weatherFile(cache, point):
    return cache / f"clima_punto_{point.PointID}.parquet"


def findWeather(cache, point, legacy):
    local = weatherFile(cache, point)
    if not local.exists() and legacy is not None:
        return weatherFile(Path(legacy).expanduser(), point)
    return local


def prepare(points, u, folder, aliases, project, online, crs, legacyWeather=None):
    cache = folder / "cache"
    cache.mkdir(exist_ok=True)
    norm = api(2, "auxiliaryInputNormalization").applyNormalization
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    if points.empty or points.PointID.duplicated().any():
        raise ValueError("Expected a nonempty table of unique PointID values")
    audit = []
    rows = []
    weather = []
    firstError = None
    report = folder / "coverage.csv"
    if report.exists():
        (folder / "coverage.previous.csv").write_bytes(report.read_bytes())
    for p in points.itertuples():
        field = aliases.get(p.FieldID, p.FieldID)
        rec = dict(
            PointID=p.PointID,
            FieldID=p.FieldID,
            fieldKey=field,
            stage="Sentinel-2",
            errorType="",
            detail="",
        )
        try:
            d, info = getPixel(p, field, u["a"], cache, project)
            rec.update(info)
            rec["stage"] = "NDVI screening and M3"
            enc, obs, full = pointNdvi(d, u, rec)
            rec["observedBins"] = int(np.isfinite(obs).sum())
            start, end = p.SowingDate - pd.Timedelta(
                days=10
            ), p.SowingDate + pd.Timedelta(days=146)
            rec["stage"] = "NASA POWER"
            old = findWeather(cache, p, legacyWeather)
            if old.exists():
                raw = (
                    pd.read_parquet(old)
                    .rename(
                        columns={
                            "fecha": "date",
                            "temperaturaMedia": "meanTemperature",
                            "precipitacion": "precipitation",
                            "radiacion": "solarRadiation",
                        }
                    )[["date", "meanTemperature", "precipitation", "solarRadiation"]]
                    .copy()
                )
                raw.date = pd.to_datetime(raw.date)
                raw = raw[raw.date.between(start, end)].sort_values("date").copy()
                if not pd.DatetimeIndex(raw.date).equals(pd.date_range(start, end)):
                    raise ValueError("Incomplete original weather cache")
                rec["weatherSource"] = "legacy POWER cache"
            else:
                raw = power(p.Latitude, p.Longitude, start, end, cache, online)
                rec["weatherSource"] = "POWER"
            if (
                not np.isfinite(
                    raw[["meanTemperature", "precipitation", "solarRadiation"]]
                )
                .all()
                .all()
                or (raw.solarRadiation < 0).any()
            ):
                raise ValueError("Incomplete POWER data")
            raw["daysAfterSowing"] = (raw.date - p.SowingDate).dt.days
            rec["stage"] = "Weather encoder"
            daily = api(1, "agroclimaticVariables").calculateAgroclimaticVariables(
                raw[raw.daysAfterSowing <= 62], p.Latitude
            )
            w = api(2, "auxiliaryInputPreparation").prepareWeatherEncoder(
                api(1, "weeklyBinning").buildWeeklyWeather(daily)
            )
            rec["stage"] = "Static inputs and normalization"
            x, y = tr.transform(p.Longitude, p.Latitude)
            static = pd.DataFrame(
                [
                    dict(
                        utmEasting=x,
                        utmNorthing=y,
                        sowingDayOfYear=p.SowingDate.dayofyear,
                    )
                ]
            )
            s = norm(static, u["norm"]["static"])[
                u["config"]["staticDescriptors"]
            ].to_numpy()[0]
            w = norm(w, u["norm"]["weather"])[
                u["config"]["weatherPredictors"]
            ].to_numpy()
            if w.shape != (9, 7) or not np.isfinite(np.r_[w.ravel(), s, enc]).all():
                raise ValueError("Invalid auxiliaries")
            rows.append((p.PointID, enc, obs, full, s, w))
            weather.append(raw.assign(PointID=p.PointID))
            rec.update(status="ok", stage="complete")
        except Exception as ex:
            if firstError is None:
                firstError = ex
            frame = traceback.extract_tb(ex.__traceback__)[-1]
            rec.update(
                status=f"{type(ex).__name__}: {ex}",
                errorType=type(ex).__name__,
                detail=f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})",
            )
        audit.append(rec)
        pd.DataFrame(audit).to_csv(folder / "coverage.csv", index=False)
    if firstError is not None:
        raise IncompletePoints(pd.DataFrame(audit), folder) from firstError
    out = {
        k: np.asarray(v)
        for k, v in zip(
            ["ids", "encoder", "observed", "reference", "static", "weather"], zip(*rows)
        )
    }
    np.savez_compressed(
        folder / "pointInputs.npz", **out, assignment=u["config"]["assignmentSha256"]
    )
    pd.concat(weather, ignore_index=True).to_parquet(
        folder / "pointWeather.parquet", index=False
    )
    return pd.DataFrame(audit)

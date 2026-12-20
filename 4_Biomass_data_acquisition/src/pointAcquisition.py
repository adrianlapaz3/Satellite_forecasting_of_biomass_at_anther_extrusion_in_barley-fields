"""Acquire and aggregate ESU observations using Module 1."""

from importlib import import_module
import hashlib, json
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from time import monotonic


def source(name):
    return import_module("1_Satellite_data_acquisition.src." + name)


def inventory(folder):
    pts = pd.read_parquet(
        folder / "pointIndex.parquet",
        columns=["PointID", "season", "Longitude", "Latitude", "SowingDate"],
    )
    pts.SowingDate = pd.to_datetime(pts.SowingDate).dt.normalize()
    if (
        pts.isna().any().any()
        or not pts.PointID.is_unique
        or pts.season.value_counts().to_dict() != {2024: 64, 2025: 55}
        or not pts.SowingDate.dt.year.eq(pts.season).all()
        or not pts.Longitude.between(-180, 180).all()
        or not pts.Latitude.between(-90, 90).all()
    ):
        raise ValueError("Check the sampling inventory from Notebook 4.1.")
    return pts


def sentinel(p, end, settings, stage):
    """Sample one GPS point per acquisition without field-level statistics."""
    import ee

    s2 = source("sentinel2Processing")
    ndvi = source("ndviDataDownload")
    date = p.SowingDate.strftime("%Y-%m-%d")
    point = ee.Geometry.Point([float(p.Longitude), float(p.Latitude)])
    _, first, last = s2.calculateAcquisitionDateRange(
        date, settings["startDaysAfterSowing"], end, includeFinalDay=True
    )
    reflectance = s2.getSentinel2Collection(
        point,
        first,
        last,
        collectionId=settings["collectionId"],
        maximumCloudCoverage=settings["maximumCloudCoverage"],
        spatialResolution=settings["spatialResolution"],
        qa60Policy=settings["qa60Policy"],
    ).sort("system:time_start")

    def band(image):
        image = ee.Image(image)
        timestamp = ee.Date(image.get("system:time_start")).format(
            "YYYY-MM-dd_HH-mm-ss"
        )
        return ndvi.calculateNdvi(image, decimals=settings["ndviDecimals"]).rename(
            timestamp
        )

    # Use the first B4 grid at the Module 1 resolution, also in tile overlaps.
    grid = ee.Image(reflectance.first()).select("B4").projection()
    stack = reflectance.map(band).toBands()
    stage("sample")
    response = stack.sample(
        region=point, projection=grid, geometries=True, dropNulls=False, tileScale=4
    ).getInfo()
    stage("decode")
    if len(response.get("features", [])) != 1:
        raise ValueError("Expected one pixel at the ESU center.")
    frame = ndvi.pixelSamplesToDataFrame(response, str(p.PointID), date).dropna(
        subset=["ndvi"]
    )
    if frame.empty:
        raise ValueError("No valid NDVI at the GPS point.")
    # Same-day overlaps are resolved before the two independent valley filters.
    return (
        frame.sort_values(["date", "ndvi"], ascending=[True, False])
        .drop_duplicates("date")
        .reset_index(drop=True)
    )


def splitDaily(frames, forecastDAS=62):
    """Separate daily inputs BEFORE any temporal filtering or interpolation."""
    if forecastDAS != 62:
        raise ValueError("The trained encoder ends at 62 DAS.")
    early = {
        i: d.loc[d.daysAfterSowing <= forecastDAS].copy() for i, d in frames.items()
    }
    missing = [
        i
        for i, d in early.items()
        if not d.daysAfterSowing.between(0, forecastDAS).any()
    ]
    if missing:
        raise ValueError(
            f"No usable NDVI between sowing and day 62 for PointID {missing}"
        )
    return early


def power(p, start, end):
    first, last = [p.SowingDate + pd.Timedelta(days=i) for i in (start, end)]
    frame = source("weatherDataDownload").downloadDailyWeather(
        p.Latitude, p.Longitude, first, last
    )
    frame["daysAfterSowing"] = (pd.to_datetime(frame.date) - p.SowingDate).dt.days
    return frame


def save(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def acquire(
    points,
    folder,
    kind,
    end,
    settings,
    *,
    project=None,
    online=True,
    maximumWorkers=5,
):
    satellite = kind == "gpsDailyV1"
    if (kind, end) not in [
        ("gpsDailyV1", 160),
        ("power", 160),
    ] or settings["spatialResolution"] != 20:
        raise ValueError("Expected 20 m and the defined acquisition windows.")
    start = settings["startDaysAfterSowing"]
    directory = folder / "esu" / kind
    directory.mkdir(parents=True, exist_ok=True)
    frames, report = {}, []
    if maximumWorkers < 1 or not points.PointID.is_unique:
        raise ValueError("Expected positive worker count and unique PointID.")

    def cachePath(p):
        key = [
            kind,
            p.PointID,
            p.Longitude,
            p.Latitude,
            str(p.SowingDate),
            start,
            end,
            settings if satellite else None,
        ]
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[
            :20
        ]
        path = directory / f"{p.PointID}_{digest}.parquet"
        return path

    jobs = [(p, cachePath(p)) for p in points.itertuples()]
    missing = sum(not path.exists() for _, path in jobs)
    print(f"{kind}: {len(jobs)-missing} cached, {missing} missing", flush=True)
    if satellite and missing and online:
        import ee

        print("Initializing Earth Engine...", flush=True)
        ee.Initialize(project=project)
        print("Earth Engine initialized.", flush=True)
    stages = {}

    def process(p, path):
        startTime = monotonic()

        def stage(label):
            stages[p.PointID] = label

        stage("cache")
        rec = dict(PointID=p.PointID, source=kind, cache=path.exists(), error="")
        try:
            if path.exists():
                d = pd.read_parquet(path)
            else:
                if not online:
                    raise FileNotFoundError(path)
                if satellite:
                    stage("collection")
                    d = sentinel(p, end, settings, stage)
                else:
                    stage("POWER")
                    d = power(p, start, end)
            stage("validation")
            days = (pd.to_datetime(d.date) - p.SowingDate).dt.days
            if (
                d.empty
                or not days.eq(d.daysAfterSowing).all()
                or not days.between(start, end).all()
            ):
                raise ValueError("Empty series or inconsistent acquisition dates.")
            if satellite:
                if d.pixelId.nunique() != 1 or not np.isfinite(d.ndvi).all():
                    raise ValueError("Invalid NDVI series.")
            elif (
                days.tolist() != list(range(start, end + 1))
                or not np.isfinite(
                    d[["meanTemperature", "precipitation", "solarRadiation"]]
                )
                .all()
                .all()
                or (d.solarRadiation < 0).any()
            ):
                raise ValueError("Incomplete or invalid POWER series.")
            if not path.exists():
                save(d, path)

            rec.update(records=len(d), firstDAS=days.min(), lastDAS=days.max())
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            d = None
        rec.update(seconds=round(monotonic() - startTime, 2), stage=stages[p.PointID])
        return rec, d

    workers = maximumWorkers if satellite else 1
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        pending = {pool.submit(process, p, path): p.PointID for p, path in jobs}
        with tqdm(total=len(jobs), desc=kind, unit="point") as bar:
            while pending:
                done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                for job in done:
                    i = pending.pop(job)
                    rec, d = job.result()
                    report.append(rec)
                    if d is not None:
                        frames[i] = d
                    else:
                        bar.write(f"Point {i} ({rec['stage']}): {rec['error']}")
                    bar.update()
                active = [f"{i}:{stages[i]}" for i in pending.values() if i in stages]
                bar.set_postfix_str(" ".join(active[:workers]))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    order = {p.PointID: k for k, (p, _) in enumerate(jobs)}
    report.sort(key=lambda item: order[item["PointID"]])
    frames = {i: frames[i] for i in order if i in frames}
    result = pd.DataFrame(report)
    result.to_csv(directory / "coverage.csv", index=False)
    return frames, result


def climate(points, weather, baseTemperature, epsilon):
    calc = source("agroclimaticVariables").calculateAgroclimaticVariables
    return {
        p.PointID: calc(
            weather[p.PointID].query("daysAfterSowing <= 62").copy(),
            p.Latitude,
            baseTemperature,
            epsilon,
        )
        for p in points.itertuples()
    }


def descriptors(points, crs):
    mod = source("staticDescriptors")
    data = mod.projectStaticDescriptors(
        points.rename(columns={"Latitude": "latitude", "Longitude": "longitude"}), crs
    )
    data["sowingDayOfYear"] = data.SowingDate.map(mod.calculateSowingDayOfYear)
    return data


def combine(frames):
    return pd.concat(
        [d.assign(PointID=i) for i, d in frames.items()], ignore_index=True
    )


def weekly(early, full, meteo, parameters):
    wb = source("weeklyBinning")

    def bins(frames, end):
        return combine(
            {
                i: wb.buildWeeklyNdvi(
                    d.loc[d.daysAfterSowing <= end].copy(),
                    applyPixelValleyFiltering=True,
                    pixelValleyParameters=parameters,
                )
                for i, d in frames.items()
            }
        )

    return dict(
        early=bins(early, 62),
        reference=bins(full, 160),
        weather=combine(
            {
                i: wb.buildWeeklyWeather(d).query("weeklyBin < 9")
                for i, d in meteo.items()
            }
        ),
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(folder, points, tables, settings):
    directory = folder / "esu"
    directory.mkdir(exist_ok=True)
    hashes = {"pointIndex": digest(folder / "pointIndex.parquet")}
    for name, d in tables.items():
        if set(d.PointID) != set(points.PointID):
            raise ValueError(f"Incomplete {name}")
        path = directory / (name + ".parquet")
        save(d, path)
        hashes[name] = digest(path)
    (directory / "manifest.json").write_text(
        json.dumps(dict(settings=settings, hashes=hashes), indent=2), encoding="utf8"
    )

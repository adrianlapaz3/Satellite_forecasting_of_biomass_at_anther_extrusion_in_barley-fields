"""Immutable field-level experimental partitions; no NDVI cleaning or model fitting."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np
import pandas as pd

from .spatialOverlap import projectFieldGeometries, buildSpatialGroups, calculateSpatialOverlap

fileSuffixes = {"dailyNdvi": "_dailyNdviPolygon.parquet", "dailyWeather": "_dailyWeatherPolygon.parquet",
                "weeklyNdvi": "_weeklyNdviPolygon.parquet", "weeklyWeather": "_weeklyWeatherPolygon.parquet"}


def buildDataAvailability(fields, acquisitionDataDirectory, validateFooters=True):
    """Inventory only: no eligibility or split decisions depend on file availability."""
    root = Path(acquisitionDataDirectory)
    if validateFooters:
        import pyarrow.parquet as pq
    records = pd.DataFrame({"fieldId": fields.fieldId.astype(str).to_numpy()})
    required = {"dailyNdvi": {"pixelId", "ndvi", "daysAfterSowing", "longitude", "latitude"},
                "dailyWeather": {"daysAfterSowing", "meanTemperature", "precipitation", "solarRadiation"},
                "weeklyNdvi": {"pixelId", "weeklyBin", "ndvi", "isInterpolated"},
                "weeklyWeather": {"weeklyBin", "meanTemperature", "precipitation", "solarRadiation"}}
    def inspect(path, columns):
        if not path.is_file():
            return "missing"
        if not validateFooters:
            return "existsUnchecked"
        try:
            parquet = pq.ParquetFile(path)
            return "readable" if parquet.metadata.num_rows > 0 and columns.issubset(parquet.schema_arrow.names) else "invalid"
        except (OSError, ValueError, RuntimeError):
            return "invalid"
    for name, suffix in fileSuffixes.items():
        records[name + "Status"] = [inspect(root / name / f"{fieldId}{suffix}", required[name]) for fieldId in records.fieldId]
    staticPath = root / "staticDescriptors" / "fieldStaticDescriptors.parquet"
    staticStatus = inspect(staticPath, {"fieldId", "utmEasting", "utmNorthing", "sowingDayOfYear"})
    if staticStatus == "readable":
        staticIds = pd.read_parquet(staticPath, columns=["fieldId"]).fieldId.astype(str).str.strip()
        if staticIds.duplicated().any():
            raise ValueError("Duplicate field IDs in static descriptors.")
        records["staticDescriptorsStatus"] = np.where(records.fieldId.isin(staticIds), "readable", "missingField")
    else:
        records["staticDescriptorsStatus"] = staticStatus
    return records


def assignGroupedPartitions(developmentFields, spatialGroups, validationFraction=.20, randomSeed=42,
                            stratifyBy=("growingSeason",), groupBy="spatialGroupId"):
    """Allocate indivisible groups using a seeded greedy search and local moves.

    stratifyBy: column name, sequence of column names (joint strata), or None
    for overall allocation only. The objective equally weights the mean squared
    deviation across strata and the overall squared deviation. groupBy may use
    a coarser grouping but must never split an existing spatial component.
    Training retains at least one field from each development season.
    """
    if not 0 < validationFraction < 1:
        raise ValueError("validationFraction must be between zero and one.")
    strata = [] if stratifyBy is None else ([stratifyBy] if isinstance(stratifyBy, str) else list(stratifyBy))
    if len(set(strata)) != len(strata):
        raise ValueError("Duplicate stratification columns.")
    if not isinstance(groupBy, str):
        raise ValueError("groupBy must be a column name.")
    fields = pd.DataFrame(developmentFields.drop(columns=["geometry"], errors="ignore")).copy()
    if "sowingMonth" not in fields and "sowingDate" in fields:
        fields["sowingMonth"] = pd.to_datetime(fields.sowingDate).dt.month
    table = fields.merge(spatialGroups, on="fieldId", validate="one_to_one")
    if len(table) != len(fields) or len(table) != len(spatialGroups):
        raise ValueError("Spatial group membership must cover every development field exactly once.")
    required = list(dict.fromkeys([groupBy, "spatialGroupId", "growingSeason"] + strata))
    missing = [column for column in required if column not in table]
    if missing:
        raise ValueError(f"Unknown grouping or stratification columns: {missing}")
    if table[required].isna().any().any():
        raise ValueError("Missing values in grouping or stratification columns.")
    if table.groupby("spatialGroupId")[groupBy].nunique().gt(1).any():
        raise ValueError("groupBy would split a spatial component; use spatialGroupId or a coarser grouping.")
    table = table.sort_values("fieldId").reset_index(drop=True)
    groupIds = pd.Index(table[groupBy].unique()).sort_values()
    if len(groupIds) < 2:
        raise ValueError("At least two allocation groups are required.")
    groupCodes = groupIds.get_indexer(table[groupBy])
    if strata:
        stratumKeys = pd.MultiIndex.from_frame(table[strata])
        stratumCodes, stratumLabels = pd.factorize(stratumKeys, sort=True)
        matrix = np.zeros((len(groupIds), len(stratumLabels)), dtype=float)
        np.add.at(matrix, (groupCodes, stratumCodes), 1)
    else:
        matrix = np.bincount(groupCodes, minlength=len(groupIds)).astype(float)[:, None]
    seasonCodes, seasonLabels = pd.factorize(table.growingSeason, sort=True)
    seasonMatrix = np.zeros((len(groupIds), len(seasonLabels)), dtype=int)
    np.add.at(seasonMatrix, (groupCodes, seasonCodes), 1)
    seasonTotals = seasonMatrix.sum(axis=0)
    totals = matrix.sum(axis=0)
    total = totals.sum()

    def score(values):
        overall = (values.sum() / total - validationFraction)**2
        return overall + np.mean((values / totals - validationFraction)**2) if strata else overall

    rng = np.random.default_rng(randomSeed)
    order = np.lexsort((rng.random(len(matrix)), -matrix.sum(axis=1)))
    chosen = np.zeros(len(matrix), dtype=bool)
    values = np.zeros(len(totals))
    seasonValues = np.zeros(len(seasonTotals), dtype=int)
    for i in order:
        if (seasonValues + seasonMatrix[i] < seasonTotals).all() and score(values + matrix[i]) < score(values):
            chosen[i] = True
            values += matrix[i]
            seasonValues += seasonMatrix[i]
    for _ in range(20):
        changed = False
        for i in order:
            direction = -1 if chosen[i] else 1
            candidate = values + direction * matrix[i]
            candidateSeasons = seasonValues + direction * seasonMatrix[i]
            if candidate.sum() <= 0 or (candidateSeasons >= seasonTotals).any():
                continue
            if score(candidate) < score(values) - 1e-14:
                chosen[i] = not chosen[i]
                values = candidate
                seasonValues = candidateSeasons
                changed = True
        if not changed:
            break
    if not chosen.any():
        feasible = [i for i in order if (seasonMatrix[i] < seasonTotals).all()]
        if not feasible:
            raise ValueError("No nonempty validation allocation preserves training data in every development season.")
        chosen[min(feasible, key=lambda i: score(matrix[i]))] = True
    assignment = pd.Series(np.where(chosen, "validation", "train"), index=groupIds)
    table["partition"] = table[groupBy].map(assignment)
    if set(table.loc[table.partition == "train", "growingSeason"]) != set(seasonLabels):
        raise ValueError("At least one development season has no train fields.")
    return table[["fieldId", "spatialGroupId", "spatialGroupSize", "partition"]]


def createFieldPartitions(fields, developmentSeasons=(2019,2020,2021,2022,2023), testSeasons=(2024,2025),
                          validationFraction=.20, randomSeed=42, minimumOverlapFraction=.50,
                          minimumOverlapArea=1., equalAreaCrs="EPSG:6933",
                          stratifyBy=("growingSeason",), groupBy="spatialGroupId"):
    """Return partitions, group membership, qualifying edges, and overlap diagnostics."""
    development, test = set(developmentSeasons), set(testSeasons)
    if not development or not test or development & test:
        raise ValueError("Development and testing seasons must be nonempty and disjoint.")
    if fields.fieldId.duplicated().any():
        raise ValueError("Duplicate field IDs.")
    if not (development | test).issubset(set(fields.growingSeason)):
        raise ValueError("Missing requested seasons.")
    projected = projectFieldGeometries(fields[fields.growingSeason.isin(development | test)], equalAreaCrs)
    dev = projected[projected.growingSeason.isin(development)].copy()
    held = projected[projected.growingSeason.isin(test)].copy()
    groups, edges = buildSpatialGroups(dev, minimumOverlapFraction, minimumOverlapArea)
    assignments = assignGroupedPartitions(dev, groups, validationFraction, randomSeed,
                                          stratifyBy=stratifyBy, groupBy=groupBy)
    # Test geometries never influence the development grouping or allocation.
    base = pd.DataFrame(projected.drop(columns=["geometry", "polygonGeoJson"], errors="ignore"))
    base["fieldAreaHectares"] = projected.geometry.area.to_numpy() / 10000
    base["sowingMonth"] = pd.to_datetime(base.sowingDate).dt.month
    partitions = base.merge(assignments, on="fieldId", how="left", validate="one_to_one")
    testMask = partitions.growingSeason.isin(test)
    partitions.loc[testMask, "partition"] = "test"
    partitions["spatialGroupSize"] = partitions.spatialGroupSize.astype("Int64")
    partitions = partitions.sort_values(["growingSeason", "fieldId"]).reset_index(drop=True)
    validatePartitions(partitions, developmentSeasons, testSeasons, edges)
    trainIds = set(partitions.loc[partitions.partition == "train", "fieldId"])
    validationIds = set(partitions.loc[partitions.partition == "validation", "fieldId"])
    train = dev[dev.fieldId.isin(trainIds)]
    validation = dev[dev.fieldId.isin(validationIds)]
    overlaps = []
    for reference, query, label in [(dev, held, "developmentToTest"), (train, held, "trainToTest"),
                                    (train, validation, "trainToValidation")]:
        overlap = calculateSpatialOverlap(reference, query, minimumOverlapArea, minimumOverlapFraction)
        overlap.insert(0, "comparison", label)
        overlaps.append(overlap)
    overlapTable = pd.concat(overlaps, ignore_index=True)
    if overlapTable.loc[overlapTable.comparison == "trainToValidation", "hasIdentityOverlap"].any():
        raise AssertionError("Qualifying spatial overlap crosses development partitions.")
    return partitions, groups, edges, overlapTable


def validatePartitions(partitions, developmentSeasons, testSeasons, edges):
    """Fail on illegal temporal allocation or split spatial components."""
    if partitions.fieldId.duplicated().any() or partitions.partition.isna().any():
        raise AssertionError("Missing or duplicate assignment.")
    dev = partitions[partitions.growingSeason.isin(developmentSeasons)]
    test = partitions[partitions.growingSeason.isin(testSeasons)]
    if set(dev.partition) != {"train", "validation"} or not test.partition.eq("test").all():
        raise AssertionError("Invalid temporal partition.")
    if len(dev) + len(test) != len(partitions) or dev.spatialGroupId.isna().any():
        raise AssertionError("Unexpected season or missing group.")
    if dev.groupby("spatialGroupId").partition.nunique().gt(1).any():
        raise AssertionError("A spatial group is split.")
    byId = dev.set_index("fieldId").partition
    if len(edges) and not edges.fieldIdA.map(byId).eq(edges.fieldIdB.map(byId)).all():
        raise AssertionError("An overlap edge crosses partitions.")


def summarizePartitions(partitions, groupColumns=("growingSeason", "partition")):
    return (partitions.groupby(list(groupColumns), dropna=False, observed=True)
            .agg(numberOfFields=("fieldId", "size"), fieldAreaHectares=("fieldAreaHectares", "sum"),
                 numberOfSpatialGroups=("spatialGroupId", "nunique")).reset_index())


def assignmentDigest(partitions):
    canonical = partitions[["fieldId", "growingSeason", "partition", "spatialGroupId"]].sort_values("fieldId")
    return hashlib.sha256(canonical.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def fileDigest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exportPartitions(outputDirectory, partitions, groups, edges, overlaps, availability, rejected, configuration, metadataPath):
    """Publish outputs; refuse to change an already frozen assignment or input/configuration.

    Availability is separate and may be refreshed without changing membership.
    All files are staged before replacement; manifest is committed last.
    """
    output = Path(outputDirectory)
    output.mkdir(parents=True, exist_ok=True)
    manifestPath = output / "partitionConfiguration.json"
    manifest = {"protocolVersion": 1, "configuration": configuration,
                "metadataSha256": fileDigest(metadataPath), "assignmentSha256": assignmentDigest(partitions),
                "numberOfFields": len(partitions)}
    frozenPath = output / "fieldPartitions.parquet"
    if manifestPath.exists():
        previous = json.loads(manifestPath.read_text())
        if previous != manifest or not frozenPath.exists() or assignmentDigest(pd.read_parquet(frozenPath)) != manifest["assignmentSha256"]:
            raise RuntimeError("Frozen partition differs or is damaged. Use a new versioned output directory; do not overwrite it.")
    elif frozenPath.exists():
        raise RuntimeError("Partition exists without a manifest; inspect it before exporting.")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        tables = {"fieldPartitions": partitions, "spatialGroups": groups, "spatialGroupEdges": edges,
                  "spatialOverlap": overlaps, "fieldDataAvailability": availability}
        for name, table in tables.items():
            table.to_parquet(stage / f"{name}.parquet", index=False, compression="zstd")
        summarizePartitions(partitions).to_csv(stage / "partitionSummary.csv", index=False)
        summarizePartitions(partitions, ("growingSeason", "partition", "source")).to_csv(stage / "partitionBySource.csv", index=False)
        summarizePartitions(partitions, ("growingSeason", "partition", "sowingMonth")).to_csv(stage / "partitionBySowingMonth.csv", index=False)
        rejected.to_csv(stage / "rejectedFieldMetadata.csv", index=False)
        (stage / manifestPath.name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for path in sorted(stage.iterdir()):
            if path.name != manifestPath.name:
                os.replace(path, output / path.name)
        os.replace(stage / manifestPath.name, manifestPath)
    return manifest


TEMPORAL_POLICY = "temporalHoldout2026"
TEMPORAL_SEASONS = {"train": [2019, 2020, 2021, 2022, 2023],
                    "validation": [2026], "test": [2024, 2025]}


def validateTemporalPartitions(partitions, seasonRoles=TEMPORAL_SEASONS):
    """Require entire seasons, unique fields and exactly the prescribed roles."""
    if set(seasonRoles) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test roles.")
    allYears = [year for years in seasonRoles.values() for year in years]
    if any(not years for years in seasonRoles.values()) or len(allYears) != len(set(allYears)):
        raise ValueError("Season roles must be nonempty and disjoint.")
    if partitions.fieldId.isna().any() or partitions.fieldId.duplicated().any():
        raise ValueError("Missing or duplicate field IDs.")
    if set(partitions.partition) != set(seasonRoles) or partitions.growingSeason.isna().any():
        raise ValueError("Missing or unexpected partition/season.")
    for role, years in seasonRoles.items():
        actual = set(partitions.loc[partitions.partition.eq(role), "growingSeason"])
        if actual != set(years):
            raise ValueError(f"{role}: expected {years}, got {sorted(actual)}.")
    if "spatialGroupId" in partitions:
        if partitions.loc[partitions.partition.ne("test"), "spatialGroupId"].isna().any():
            raise ValueError("Missing development spatial diagnostic group.")
        if partitions.loc[partitions.partition.eq("test"), "spatialGroupId"].notna().any():
            raise ValueError("Test geometries must not influence development grouping.")


def createTemporalFieldPartitions(fields, minimumOverlapFraction=.50, minimumOverlapArea=1.,
                                  equalAreaCrs="EPSG:6933"):
    """Fixed temporal allocation; spatial overlap is diagnostic, never an allocation rule."""
    if fields.fieldId.isna().any() or fields.fieldId.duplicated().any():
        raise ValueError("Missing or duplicate field IDs.")
    roles = {year: role for role, years in TEMPORAL_SEASONS.items() for year in years}
    if not set(roles).issubset(set(fields.growingSeason)):
        raise ValueError("Missing requested seasons.")
    projected = projectFieldGeometries(fields[fields.growingSeason.isin(roles)], equalAreaCrs)
    train = projected[projected.growingSeason.isin(TEMPORAL_SEASONS["train"])].copy()
    validation = projected[projected.growingSeason.isin(TEMPORAL_SEASONS["validation"])].copy()
    held = projected[projected.growingSeason.isin(TEMPORAL_SEASONS["test"])].copy()
    dev = projected[projected.growingSeason.isin(TEMPORAL_SEASONS["train"] + TEMPORAL_SEASONS["validation"])].copy()
    groups, edges = buildSpatialGroups(dev, minimumOverlapFraction, minimumOverlapArea)
    base = pd.DataFrame(projected.drop(columns=["geometry", "polygonGeoJson"], errors="ignore"))
    base["fieldAreaHectares"] = projected.geometry.area.to_numpy() / 10000
    base["sowingMonth"] = pd.to_datetime(base.sowingDate).dt.month
    partitions = base.merge(groups, on="fieldId", how="left", validate="one_to_one")
    partitions["partition"] = partitions.growingSeason.map(roles)
    partitions["spatialGroupSize"] = partitions.spatialGroupSize.astype("Int64")
    partitions = partitions.sort_values(["growingSeason", "fieldId"]).reset_index(drop=True)
    validateTemporalPartitions(partitions)
    overlaps = []
    for reference, query, label in [
        (dev, held, "developmentToTest"), (train, held, "trainToTest"),
        (train, validation, "trainToValidation"), (validation, held, "validationToTest")]:
        overlap = calculateSpatialOverlap(reference, query, minimumOverlapArea, minimumOverlapFraction)
        overlap.insert(0, "comparison", label)
        overlaps.append(overlap)
    return partitions, groups, edges, pd.concat(overlaps, ignore_index=True)

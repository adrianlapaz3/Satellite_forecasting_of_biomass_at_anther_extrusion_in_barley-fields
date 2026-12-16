"""Spatial grouping and overlap diagnostics in an equal-area CRS."""
import hashlib
import numpy as np
import pandas as pd
from shapely.ops import unary_union


def projectFieldGeometries(fields, equalAreaCrs="EPSG:6933"):
    """Project validated polygons once; do not modify acquisition geometries."""
    projected = fields.to_crs(equalAreaCrs).sort_values("fieldId").reset_index(drop=True)
    areas = projected.geometry.area.to_numpy()
    if not np.isfinite(areas).all() or (areas <= 0).any():
        raise ValueError("Invalid projected field area.")
    return projected


def buildSpatialGroups(projectedFields, minimumOverlapFraction=0.50, minimumOverlapArea=1.0):
    """Connected components using intersection / area of smaller polygon.

    Includes same-season and cross-season pairs, across all polygon sources.
    The caller must pass development fields only for train/validation grouping.
    """
    if not 0 < minimumOverlapFraction <= 1 or minimumOverlapArea < 0:
        raise ValueError("Invalid overlap thresholds.")
    fields = projectedFields.sort_values("fieldId").reset_index(drop=True)
    ids = fields.fieldId.astype(str).to_numpy()
    areas = fields.geometry.area.to_numpy()
    parent = np.arange(len(fields))
    size = np.ones(len(fields), dtype=int)

    def find(position):
        while parent[position] != position:
            parent[position] = parent[parent[position]]
            position = parent[position]
        return position

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            if size[left] < size[right]:
                left, right = right, left
            parent[right] = left
            size[left] += size[right]

    edges = []
    index = fields.sindex
    for i, geometry in enumerate(fields.geometry):
        for j in sorted(index.query(geometry, predicate="intersects")):
            if j <= i:
                continue
            area = geometry.intersection(fields.geometry.iloc[j]).area
            fraction = min(1.0, area / min(areas[i], areas[j]))
            if area > minimumOverlapArea and fraction >= minimumOverlapFraction:
                union(i, j)
                edges.append((ids[i], ids[j], area, fraction))
    components = {}
    for i, fieldId in enumerate(ids):
        components.setdefault(find(i), []).append(fieldId)
    records = []
    for members in components.values():
        groupId = "spatial_" + hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()[:20]
        records.extend((fieldId, groupId, len(members)) for fieldId in members)
    groups = pd.DataFrame(records, columns=["fieldId", "spatialGroupId", "spatialGroupSize"])
    edgeTable = pd.DataFrame(edges, columns=["fieldIdA", "fieldIdB", "intersectionAreaSquareMeters", "fractionOfSmallerField"])
    return groups.sort_values("fieldId").reset_index(drop=True), edgeTable


def calculateSpatialOverlap(referenceFields, queryFields, minimumOverlapArea=1.0, minimumOverlapFraction=0.50):
    """Maximum pairwise and union coverage of each query field by reference fields.

    The union avoids double-counting recurrent polygons. Overlap fraction uses
    query area; the identity criterion instead uses the smaller polygon area.
    Both inputs must already share the same projected equal-area CRS.
    """
    if referenceFields.crs != queryFields.crs:
        raise ValueError("CRS mismatch.")
    reference = referenceFields.sort_values("fieldId").reset_index(drop=True)
    index = reference.sindex
    referenceAreas = reference.geometry.area.to_numpy()
    records = []
    for row in queryFields.sort_values("fieldId").itertuples(index=False):
        area = row.geometry.area
        maximumArea = 0.0
        bestId = None
        bestSeason = None
        pieces = []
        identityOverlap = False
        for j in sorted(index.query(row.geometry, predicate="intersects")):
            intersection = row.geometry.intersection(reference.geometry.iloc[j])
            intersectionArea = intersection.area
            if intersectionArea <= 0:
                continue
            pieces.append(intersection)
            if intersectionArea > maximumArea:
                maximumArea = intersectionArea
                bestId = reference.fieldId.iloc[j]
                bestSeason = int(reference.growingSeason.iloc[j])
            if intersectionArea > minimumOverlapArea and intersectionArea / min(area, referenceAreas[j]) >= minimumOverlapFraction:
                identityOverlap = True
        unionArea = unary_union(pieces).area if pieces else 0.0
        maximumFraction = min(1., maximumArea / area)
        unionFraction = min(1., unionArea / area)
        records.append({"fieldId": row.fieldId, "growingSeason": int(row.growingSeason),
                        "overlappingFieldId": bestId, "overlappingSeason": bestSeason,
                        "maximumOverlapAreaSquareMeters": maximumArea,
                        "maximumOverlapFraction": maximumFraction,
                        "unionOverlapAreaSquareMeters": unionArea,
                        "unionOverlapFraction": unionFraction,
                        "hasOverlap": unionArea > minimumOverlapArea,
                        "hasIdentityOverlap": identityOverlap,
                        "overlapAbove10Percent": maximumFraction > .10,
                        "overlapAbove50Percent": maximumFraction > .50})
    result = pd.DataFrame(records)
    result["overlappingFieldId"] = result.overlappingFieldId.astype("string")
    result["overlappingSeason"] = result.overlappingSeason.astype("Int64")
    return result


def calculateOverlapBetweenSeasons(fields, developmentSeasons, testSeasons,
                                   minimumOverlapArea=1.0, equalAreaCrs="EPSG:6933"):
    """Compatibility with the original acquisition-module diagnostic."""
    development, test = set(developmentSeasons), set(testSeasons)
    if not development or not test or development & test:
        raise ValueError("Invalid season sets.")
    projected = projectFieldGeometries(fields, equalAreaCrs)
    if not (development | test).issubset(set(projected.growingSeason)):
        raise ValueError("Requested season absent.")
    return calculateSpatialOverlap(projected[projected.growingSeason.isin(development)],
                                   projected[projected.growingSeason.isin(test)],
                                   minimumOverlapArea).rename(columns={"growingSeason": "testSeason"})


def summarizeSpatialOverlap(overlapTable):
    return pd.Series({"numberOfTestFields": len(overlapTable),
                      "fieldsWithOverlap": int(overlapTable.hasOverlap.sum()),
                      "fieldsAbove10Percent": int(overlapTable.overlapAbove10Percent.sum()),
                      "fieldsAbove50Percent": int(overlapTable.overlapAbove50Percent.sum()),
                      "medianMaximumOverlapFraction": overlapTable.maximumOverlapFraction.median()})

"""Maximum pairwise field overlap across growing seasons."""
import pandas as pd


def calculateOverlapBetweenSeasons(
    fields,
    developmentSeasons,
    testSeasons,
    minimumOverlapArea=1.0,
    equalAreaCrs="EPSG:6933"
):
    """
    Calculate the maximum spatial overlap between each test field
    and the fields belonging to the development seasons.

    Parameters
    ----------
    fields : geopandas.GeoDataFrame
        Field polygons and their associated growing seasons.

    developmentSeasons : iterable of int
        Growing seasons used for model training and validation.

    testSeasons : iterable of int
        Growing seasons reserved for model testing.

    minimumOverlapArea : float, default=1.0
        Minimum intersection area in square meters required
        to classify two fields as overlapping.

    equalAreaCrs : str, default="EPSG:6933"
        Equal-area coordinate reference system.

    Returns
    -------
    pandas.DataFrame
        Maximum spatial overlap for each test field.
    """

    developmentSeasons = set(developmentSeasons)
    testSeasons = set(testSeasons)

    # Validate growing season configuration

    if not developmentSeasons or not testSeasons:
        raise ValueError(
            "Development and test seasons cannot be empty."
        )

    sharedSeasons = developmentSeasons.intersection(testSeasons)

    if sharedSeasons:
        raise ValueError(
            f"Seasons assigned to both partitions: "
            f"{sorted(sharedSeasons)}"
        )

    availableSeasons = set(fields["growingSeason"])

    requestedSeasons = developmentSeasons.union(testSeasons)

    missingSeasons = requestedSeasons - availableSeasons

    if missingSeasons:
        raise ValueError(
            f"Growing seasons not found: {sorted(missingSeasons)}"
        )

    # Project geometries to an equal-area CRS

    projectedFields = fields.to_crs(equalAreaCrs)

    # Select development and test fields

    developmentFields = projectedFields.loc[
        projectedFields["growingSeason"].isin(developmentSeasons)
    ].reset_index(drop=True)

    testFields = projectedFields.loc[
        projectedFields["growingSeason"].isin(testSeasons)
    ].reset_index(drop=True)

    # Build spatial index

    spatialIndex = developmentFields.sindex

    overlapRecords = []

    # Calculate maximum overlap for each test field

    for testField in testFields.itertuples(index=False):

        testFieldArea = float(testField.geometry.area)

        maximumOverlapArea = 0.0
        overlappingFieldId = None
        overlappingSeason = None

        candidatePositions = spatialIndex.query(
            testField.geometry,
            predicate="intersects"
        )

        for candidatePosition in candidatePositions:

            developmentField = developmentFields.iloc[
                int(candidatePosition)
            ]

            intersectionArea = float(
                testField.geometry.intersection(
                    developmentField.geometry
                ).area
            )

            if intersectionArea > maximumOverlapArea:

                maximumOverlapArea = intersectionArea

                overlappingFieldId = developmentField.fieldId

                overlappingSeason = int(
                    developmentField.growingSeason
                )

        maximumOverlapFraction = (
            maximumOverlapArea / testFieldArea
            if testFieldArea > 0
            else float("nan")
        )

        overlapRecords.append({
            "fieldId": testField.fieldId,
            "testSeason": int(testField.growingSeason),
            "overlappingFieldId": overlappingFieldId,
            "overlappingSeason": overlappingSeason,
            "maximumOverlapAreaSquareMeters": maximumOverlapArea,
            "maximumOverlapFraction": maximumOverlapFraction,
            "hasOverlap": maximumOverlapArea > minimumOverlapArea,
            "overlapAbove10Percent": maximumOverlapFraction > 0.10,
            "overlapAbove50Percent": maximumOverlapFraction > 0.50
        })

    return pd.DataFrame(overlapRecords)

def summarizeSpatialOverlap(overlapTable):
    return pd.Series({'numberOfTestFields':len(overlapTable), 'fieldsWithOverlap':int(overlapTable.hasOverlap.sum()), 'fieldsAbove10Percent':int(overlapTable.overlapAbove10Percent.sum()), 'fieldsAbove50Percent':int(overlapTable.overlapAbove50Percent.sum()), 'medianMaximumOverlapFraction':overlapTable.maximumOverlapFraction.median()})

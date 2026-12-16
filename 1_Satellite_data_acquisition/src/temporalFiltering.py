"""Retrospective field- and pixel-level temporal quality control."""


def filterCloudValleys(
    satelliteTimeSeries,
    indexPropertyName="ndvi",
    maximumIterations=3,
    previousDropThreshold=0.12,
    nextDropThreshold=0.12,
    meanDropThreshold=0.10,
    maximumNeighborGapDays=60,
    enableNegativeValleyRule=True,
    highNeighborThreshold=0.30,
    deduplicateSameDay=True,
    dailyDateFormat="YYYY-MM-dd",
    overwriteOriginalIndex=False,
):
    """Deduplicate by daily maximum and iteratively flag transient NDVI valleys."""
    import ee

    sortedSeries = ee.FeatureCollection(satelliteTimeSeries).sort("system:time_start")
    sortedSeries = sortedSeries.filter(
        ee.Filter.And(
            ee.Filter.notNull(["system:time_start"]),
            ee.Filter.notNull([indexPropertyName]),
        )
    ).sort("system:time_start")

    previousDropThreshold = ee.Number(previousDropThreshold)
    nextDropThreshold = ee.Number(nextDropThreshold)
    meanDropThreshold = ee.Number(meanDropThreshold)
    maximumNeighborGapDays = ee.Number(maximumNeighborGapDays)
    highNeighborThreshold = ee.Number(highNeighborThreshold)

    filteredPropertyName = f"{indexPropertyName}Filtered"
    def deduplicateDailyImages(inputFeatures):
        def addDayKey(feature):
            feature = ee.Feature(feature)
            dayKey = ee.Date(feature.get("system:time_start")).format(dailyDateFormat)
            return feature.set({"claveDia": dayKey})

        collectionWithDayKey = ee.FeatureCollection(inputFeatures.map(addDayKey))
        collectionWithDayKey = collectionWithDayKey.filter(
            ee.Filter.And(
                ee.Filter.notNull(["claveDia"]),
                ee.Filter.notNull([indexPropertyName]),
            )
        )

        featureCount = ee.Number(collectionWithDayKey.size())
        def emptyCollection():
            return ee.FeatureCollection([])

        def deduplicateNonempty():
            features = collectionWithDayKey.toList(featureCount)

            def iterateIndex(index, accumulator):
                accumulator = ee.Dictionary(accumulator)
                currentFeature = ee.Feature(features.get(index))

                dayKey = ee.String(currentFeature.get("claveDia"))
                currentValue = ee.Number(currentFeature.get(indexPropertyName))

                keyExists = accumulator.contains(dayKey)

                def updateIfHigher():
                    priorFeature = ee.Feature(accumulator.get(dayKey))
                    priorValue = ee.Number(priorFeature.get(indexPropertyName))
                    isHigher = currentValue.gt(priorValue)
                    return ee.Algorithms.If(isHigher, accumulator.set(dayKey, currentFeature), accumulator)

                return ee.Dictionary(
                    ee.Algorithms.If(keyExists, updateIfHigher(), accumulator.set(dayKey, currentFeature))
                )

            finalDictionary = ee.Dictionary(
                ee.List.sequence(0, featureCount.subtract(1)).iterate(iterateIndex, ee.Dictionary({}))
            )

            return (
                ee.FeatureCollection(finalDictionary.values())
                .map(lambda feature: ee.Feature(feature).set({"isDailyDuplicate": 0}))
                .sort("system:time_start")
            )

        return ee.FeatureCollection(ee.Algorithms.If(featureCount.eq(0), emptyCollection(), deduplicateNonempty()))

    sortedSeries = ee.FeatureCollection(
        ee.Algorithms.If(deduplicateSameDay, deduplicateDailyImages(sortedSeries), sortedSeries)
    ).sort("system:time_start")
    def buildOutputFeature(
        feature,
        finalValue,
        originalValue,
        isCloud,
        daysFromPrevious,
        daysToNext,
        maximumNeighborGap,
        dropFromPrevious,
        dropFromNext,
        dropFromNeighborMean,
    ):
        outputProperties = {
            "originalValue": originalValue,
            "isCloud": ee.Number(ee.Algorithms.If(isCloud, 1, 0)),
            "daysFromPrevious": daysFromPrevious,
            "daysToNext": daysToNext,
            "maximumNeighborGap": maximumNeighborGap,
            "dropFromPrevious": dropFromPrevious,
            "dropFromNext": dropFromNext,
            "dropFromNeighborMean": dropFromNeighborMean,
        }

        if overwriteOriginalIndex:
            outputProperties[indexPropertyName] = finalValue
        else:
            outputProperties[filteredPropertyName] = finalValue

        return ee.Feature(feature).set(outputProperties)

    def addShortSeriesMetadata(inputSeries):
        def addMetadata(feature):
            feature = ee.Feature(feature)
            value = ee.Number(feature.get(indexPropertyName))
            return buildOutputFeature(
                feature=feature,
                finalValue=value,
                originalValue=value,
                isCloud=False,
                daysFromPrevious=None,
                daysToNext=None,
                maximumNeighborGap=None,
                dropFromPrevious=None,
                dropFromNext=None,
                dropFromNeighborMean=None,
            )

        return ee.FeatureCollection(inputSeries.map(addMetadata)).sort("system:time_start")

    def applyOneIteration(inputSeries):
        inputSeries = ee.FeatureCollection(inputSeries).sort("system:time_start")
        count = ee.Number(inputSeries.size())

        def applyNormal():
            featureList = inputSeries.toList(count)

            firstFeature = ee.Feature(featureList.get(0))
            lastFeature = ee.Feature(featureList.get(count.subtract(1)))

            def markEndpoint(feature):
                feature = ee.Feature(feature)
                value = ee.Number(feature.get(indexPropertyName))
                return buildOutputFeature(
                    feature=feature,
                    finalValue=value,
                    originalValue=value,
                    isCloud=False,
                    daysFromPrevious=None,
                    daysToNext=None,
                    maximumNeighborGap=None,
                    dropFromPrevious=None,
                    dropFromNext=None,
                    dropFromNeighborMean=None,
                )

            firstOutput = markEndpoint(firstFeature)
            lastOutput = markEndpoint(lastFeature)

            interiorIndices = ee.List.sequence(1, count.subtract(2))

            def iterateFeature(index, accumulator):
                accumulator = ee.List(accumulator)
                index = ee.Number(index)

                previousFeature = ee.Feature(featureList.get(index.subtract(1)))
                currentFeature = ee.Feature(featureList.get(index))
                nextFeature = ee.Feature(featureList.get(index.add(1)))

                previousValue = ee.Number(previousFeature.get(indexPropertyName))
                currentValue = ee.Number(currentFeature.get(indexPropertyName))
                nextValue = ee.Number(nextFeature.get(indexPropertyName))

                previousTimeMs = ee.Date(previousFeature.get("system:time_start")).millis()
                currentTimeMs = ee.Date(currentFeature.get("system:time_start")).millis()
                nextTimeMs = ee.Date(nextFeature.get("system:time_start")).millis()

                daysFromPrevious = currentTimeMs.subtract(previousTimeMs).divide(86400000)
                daysToNext = nextTimeMs.subtract(currentTimeMs).divide(86400000)
                maximumNeighborGap = daysFromPrevious.max(daysToNext)

                acceptableGaps = daysFromPrevious.lte(maximumNeighborGapDays).And(
                    daysToNext.lte(maximumNeighborGapDays)
                )

                dropFromPrevious = previousValue.subtract(currentValue)
                dropFromNext = nextValue.subtract(currentValue)

                neighborMean = previousValue.add(nextValue).divide(2)
                dropFromNeighborMean = neighborMean.subtract(currentValue)

                dropsFromPrevious = dropFromPrevious.gte(previousDropThreshold)
                dropsFromNext = dropFromNext.gte(nextDropThreshold)
                dropsFromMean = dropFromNeighborMean.gte(meanDropThreshold)

                isCloud = dropsFromPrevious.And(dropsFromNext).And(dropsFromMean).And(acceptableGaps)

                if enableNegativeValleyRule:
                    highNeighbors = previousValue.gt(highNeighborThreshold).And(nextValue.gt(highNeighborThreshold))
                    dropsBelowZero = currentValue.lt(0)
                    isCloud = isCloud.Or(highNeighbors.And(dropsBelowZero).And(acceptableGaps))

                finalValue = ee.Algorithms.If(isCloud, None, currentValue)

                output = buildOutputFeature(
                    feature=currentFeature,
                    finalValue=finalValue,
                    originalValue=currentValue,
                    isCloud=isCloud,
                    daysFromPrevious=daysFromPrevious,
                    daysToNext=daysToNext,
                    maximumNeighborGap=maximumNeighborGap,
                    dropFromPrevious=dropFromPrevious,
                    dropFromNext=dropFromNext,
                    dropFromNeighborMean=dropFromNeighborMean,
                )

                return accumulator.add(output)

            interiorFeatures = ee.List(interiorIndices.iterate(iterateFeature, ee.List([])))

            return ee.FeatureCollection(ee.List([firstOutput]).cat(interiorFeatures).cat(ee.List([lastOutput])))

        return ee.FeatureCollection(
            ee.Algorithms.If(count.lt(3), addShortSeriesMetadata(inputSeries), applyNormal())
        )
    localMaximumIterations = ee.Number(max(1, int(maximumIterations or 1)))
    def emptyFinalCollection():
        return ee.FeatureCollection([])

    def applyIterations():
        baseSeries = applyOneIteration(sortedSeries)

        initialState = ee.Dictionary(
            {
                "validSeries": ee.FeatureCollection(baseSeries).filter(ee.Filter.eq("isCloud", 0)).sort("system:time_start"),
                "cloudSeries": ee.FeatureCollection(baseSeries).filter(ee.Filter.eq("isCloud", 1)).sort("system:time_start"),
            }
        )

        extraPassCount = localMaximumIterations.subtract(1).max(0)

        def iteratePasses(_, state):
            state = ee.Dictionary(state)

            validSeries = ee.FeatureCollection(state.get("validSeries")).sort("system:time_start")
            cloudSeries = ee.FeatureCollection(state.get("cloudSeries")).sort("system:time_start")

            def runPass():
                flaggedSeries = applyOneIteration(validSeries)

                rejectedThisPass = ee.FeatureCollection(flaggedSeries).filter(ee.Filter.eq("isCloud", 1))
                validThisPass = ee.FeatureCollection(flaggedSeries).filter(ee.Filter.eq("isCloud", 0))

                return ee.Dictionary(
                    {
                        "validSeries": ee.FeatureCollection(validThisPass).sort("system:time_start"),
                        "cloudSeries": ee.FeatureCollection(cloudSeries.merge(rejectedThisPass)).sort("system:time_start"),
                    }
                )

            return ee.Dictionary(ee.Algorithms.If(ee.Number(validSeries.size()).lt(3), state, runPass()))

        finalState = ee.Dictionary(
            ee.Algorithms.If(
                extraPassCount.eq(0),
                initialState,
                ee.List.sequence(1, extraPassCount).iterate(iteratePasses, initialState),
            )
        )

        return ee.FeatureCollection(
            ee.FeatureCollection(finalState.get("validSeries"))
            .merge(ee.FeatureCollection(finalState.get("cloudSeries")))
            .sort("system:time_start")
        )

    return ee.FeatureCollection(
        ee.Algorithms.If(ee.Number(sortedSeries.size()).eq(0), emptyFinalCollection(), applyIterations())
    )


def filterInvalidAcquisitions(
    imageCollection,
    regionGeometry,
    fieldGeometry=None,
    spatialResolution=20,
    useMedian=True,
    cloudDropThreshold=0.10,
    maximumNeighborGapDays=60,
    minimumValidPixelFraction=0.60,
    pixelsPerSide=64,
    statisticPropertyName="fieldNdviStatistic",
):
    """Filter by field statistic, temporal valleys and valid-pixel fraction."""
    import ee

    imageCollection = ee.ImageCollection(imageCollection).sort("system:time_start")
    reducer = ee.Reducer.median() if useMedian else ee.Reducer.mean()
    minimumValidPixelFraction = ee.Number(minimumValidPixelFraction)
    if fieldGeometry is not None:
        insideFieldMask = ee.Image.constant(1).clip(fieldGeometry).rename("insideField")
        totalFieldPixelCount = ee.Number(
            insideFieldMask.reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=regionGeometry,
                scale=spatialResolution,
                maxPixels=1e13,
            ).get("insideField")
        )
    else:
        totalFieldPixelCount = ee.Number(pixelsPerSide).multiply(pixelsPerSide)

    def imageToFeature(image):
        image = ee.Image(image)
        bandName = ee.String(image.bandNames().get(0))
        if fieldGeometry is not None:
            fieldMask = ee.Image.constant(1).clip(fieldGeometry)
            image = image.updateMask(fieldMask)

        statisticValue = image.reduceRegion(
            reducer=reducer,
            geometry=regionGeometry,
            scale=spatialResolution,
            maxPixels=1e13,
        ).get(bandName)

        validMask = image.select(bandName).mask()
        validPixelCount = ee.Number(
            validMask.reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=regionGeometry,
                scale=spatialResolution,
                maxPixels=1e13,
            ).get(bandName)
        )

        validPixelFraction = ee.Algorithms.If(
            totalFieldPixelCount.gt(0),
            validPixelCount.divide(totalFieldPixelCount),
            0,
        )

        return ee.Feature(
            None,
            {
                "system:time_start": image.get("system:time_start"),
                "daysAfterSowing": image.get("daysAfterSowing"),
                statisticPropertyName: statisticValue,
                "baseValue": statisticValue,
                "validPixelFraction": validPixelFraction,
            },
        )
    statisticSeries = ee.FeatureCollection(imageCollection.map(imageToFeature))
    statisticSeries = statisticSeries.filter(
        ee.Filter.And(
            ee.Filter.notNull(["system:time_start"]),
            ee.Filter.notNull([statisticPropertyName]),
        )
    ).sort("system:time_start")
    filteredSeries = filterCloudValleys(
        satelliteTimeSeries=statisticSeries,
        indexPropertyName=statisticPropertyName,
        maximumIterations=3,
        previousDropThreshold=cloudDropThreshold,
        nextDropThreshold=cloudDropThreshold,
        maximumNeighborGapDays=maximumNeighborGapDays,
    )
    validSeries = filteredSeries.filter(
        ee.Filter.And(
            ee.Filter.eq("isCloud", 0),
            ee.Filter.gte("validPixelFraction", minimumValidPixelFraction),
            ee.Filter.notNull([statisticPropertyName]),
        )
    )

    validTimestamps = validSeries.aggregate_array("system:time_start")
    filteredCollection = imageCollection.filter(
        ee.Filter.inList("system:time_start", validTimestamps)
    )
    rejectedTimestamps = filteredSeries.filter(
        ee.Filter.inList("system:time_start", validTimestamps).Not()
    ).aggregate_array("system:time_start")

    return filteredCollection, filteredSeries, rejectedTimestamps


def filterPixelNdviValleys(
    pixelData,
    previousDropThreshold=0.10,
    nextDropThreshold=0.10,
    meanDropThreshold=0.10,
    maximumNeighborGapDays=60,
    maximumIterations=3,
    enableNegativeValleyRule=True,
    highNeighborThreshold=0.30,
    minimumValleyDetectionDas=20,
):
    """
    Detect transient NDVI valleys in a single pixel trajectory.

    Observations before minimumValleyDetectionDas are protected
    from rejection but may serve as temporal neighbors.

    The procedure preserves the original NDVI values and flags
    rejected observations without removing rows or interpolating
    missing values.
    """
    import numpy as np

    # Sort observations chronologically.
    result = (
        pixelData.copy()
        .sort_values("daysAfterSowing")
        .reset_index(drop=True)
    )

    ndviValues = result["ndvi"].to_numpy(dtype=float)
    daysAfterSowing = result["daysAfterSowing"].to_numpy(dtype=float)

    # Identify valid observations.
    validPositions = np.flatnonzero(
        np.isfinite(ndviValues)
        & np.isfinite(daysAfterSowing)
    )

    # Check for duplicate acquisition days.
    if result.iloc[validPositions]["daysAfterSowing"].duplicated().any():
        raise ValueError("Duplicate acquisition days in pixel trajectory")

    # Track the iteration in which each valley is detected.
    valleyIterations = np.zeros(len(result), dtype=np.int8)

    # Iterative temporal valley detection.
    for iteration in range(1, maximumIterations + 1):

        if len(validPositions) < 3:
            break

        # Identify consecutive valid observations.
        previousPositions = validPositions[:-2]
        currentPositions = validPositions[1:-1]
        nextPositions = validPositions[2:]

        previousValues = ndviValues[previousPositions]
        currentValues = ndviValues[currentPositions]
        nextValues = ndviValues[nextPositions]

        # Calculate NDVI differences.
        dropFromPrevious = previousValues - currentValues
        dropFromNext = nextValues - currentValues

        dropFromMean = (
            (previousValues + nextValues) / 2
            - currentValues
        )

        # Calculate temporal distances between observations.
        daysFromPrevious = (
            daysAfterSowing[currentPositions]
            - daysAfterSowing[previousPositions]
        )

        daysToNext = (
            daysAfterSowing[nextPositions]
            - daysAfterSowing[currentPositions]
        )

        # Check temporal proximity.
        acceptableGaps = (
            (daysFromPrevious <= maximumNeighborGapDays)
            & (daysToNext <= maximumNeighborGapDays)
        )

        # Detect conventional temporal valleys.
        isValley = (
            (dropFromPrevious >= previousDropThreshold)
            & (dropFromNext >= nextDropThreshold)
            & (dropFromMean >= meanDropThreshold)
            & acceptableGaps
        )

        # Detect negative NDVI valleys.
        if enableNegativeValleyRule:
            isNegativeValley = (
                (previousValues > highNeighborThreshold)
                & (nextValues > highNeighborThreshold)
                & (currentValues < 0)
                & acceptableGaps
            )

            isValley |= isNegativeValley

        # Protect observations during sowing and early establishment.
        isValley &= (
            daysAfterSowing[currentPositions]
            >= minimumValleyDetectionDas
        )

        # Identify rejected observations.
        rejectedPositions = currentPositions[isValley]

        # Stop when no additional valleys are detected.
        if len(rejectedPositions) == 0:
            break

        # Record the detection iteration.
        valleyIterations[rejectedPositions] = iteration

        # Update valid observations for the next iteration.
        validPositions = validPositions[
            valleyIterations[validPositions] == 0
        ]

    # Preserve original values and store filtering results.
    result["isPixelValley"] = valleyIterations > 0
    result["valleyIteration"] = valleyIterations

    result["ndviFiltered"] = result["ndvi"].mask(
        result["isPixelValley"]
    )

    return result


def filterFieldPixelNdviValleys(
    dailyNdvi,
    previousDropThreshold=0.10,
    nextDropThreshold=0.10,
    meanDropThreshold=0.10,
    maximumNeighborGapDays=60,
    maximumIterations=3,
    enableNegativeValleyRule=True,
    highNeighborThreshold=0.30,
    minimumValleyDetectionDas=20,
):
    """Apply the single-pixel rules to all pixels in one field with NumPy.

    Sort once, then evaluate consecutive valid observations in parallel.
    Pixel boundaries are never crossed. Preserve rows and original NDVI.
    The full supplied time window is retrospective; restrict the input window
    before calling this function for forecast-specific processing.
    """
    import numpy as np
    import pandas as pd

    required = {'pixelId', 'daysAfterSowing', 'ndvi'}
    if not required.issubset(dailyNdvi.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(dailyNdvi.columns))}')
    if not isinstance(maximumIterations, (int, np.integer)) or not 0 <= maximumIterations <= 127:
        raise ValueError('maximumIterations must be an integer from 0 to 127')
    for threshold in (previousDropThreshold, nextDropThreshold, meanDropThreshold, maximumNeighborGapDays):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError('Drop thresholds and maximum neighbor gap must be finite and nonnegative')
    if not np.isfinite(minimumValleyDetectionDas) or not np.isfinite(highNeighborThreshold):
        raise ValueError('DAS and high-neighbor thresholds must be finite')
    result = dailyNdvi.copy()
    if result['pixelId'].isna().any():
        raise ValueError('Missing pixel identifiers')
    result['daysAfterSowing'] = pd.to_numeric(result['daysAfterSowing'], errors='coerce')
    result['ndvi'] = pd.to_numeric(result['ndvi'], errors='coerce')
    result = result.sort_values(['pixelId', 'daysAfterSowing'], kind='stable').reset_index(drop=True)
    pixelCodes = pd.factorize(result['pixelId'], sort=False)[0]
    days = result['daysAfterSowing'].to_numpy(dtype=float)
    values = result['ndvi'].to_numpy(dtype=float)
    validPositions = np.flatnonzero(np.isfinite(days) & np.isfinite(values))
    if result.iloc[validPositions].duplicated(['pixelId', 'daysAfterSowing']).any():
        raise ValueError('Duplicate acquisition days within a pixel trajectory')
    valleyIterations = np.zeros(len(result), dtype=np.int8)
    for iteration in range(1, maximumIterations + 1):
        if len(validPositions) < 3:
            break
        previousPositions = validPositions[:-2]
        currentPositions = validPositions[1:-1]
        nextPositions = validPositions[2:]
        samePixel = ((pixelCodes[previousPositions] == pixelCodes[currentPositions])
                     & (pixelCodes[nextPositions] == pixelCodes[currentPositions]))
        previousValues = values[previousPositions]
        currentValues = values[currentPositions]
        nextValues = values[nextPositions]
        acceptableGaps = ((days[currentPositions] - days[previousPositions] <= maximumNeighborGapDays)
                          & (days[nextPositions] - days[currentPositions] <= maximumNeighborGapDays))
        isValley = ((previousValues - currentValues >= previousDropThreshold)
                    & (nextValues - currentValues >= nextDropThreshold)
                    & ((previousValues + nextValues) / 2 - currentValues >= meanDropThreshold))
        if enableNegativeValleyRule:
            isValley |= ((previousValues > highNeighborThreshold)
                         & (nextValues > highNeighborThreshold) & (currentValues < 0))
        isValley &= samePixel & acceptableGaps & (days[currentPositions] >= minimumValleyDetectionDas)
        rejectedPositions = currentPositions[isValley]
        if not len(rejectedPositions):
            break
        valleyIterations[rejectedPositions] = iteration
        validPositions = validPositions[valleyIterations[validPositions] == 0]
    result['isPixelValley'] = valleyIterations > 0
    result['valleyIteration'] = valleyIterations
    result['ndviFiltered'] = result['ndvi'].mask(result['isPixelValley'])
    return result

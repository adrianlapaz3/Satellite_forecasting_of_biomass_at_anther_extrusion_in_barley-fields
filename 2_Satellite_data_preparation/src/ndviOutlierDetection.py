"""Training-fitted NDVI bounds and branch-specific outlier flags."""
import numpy as np
import pandas as pd


def estimateIqrThresholds(valuesByBin, moderateMultiplier=1.5, severeMultiplier=3., minimumFitValues=2):
    if not 0 < moderateMultiplier < severeMultiplier or minimumFitValues < 2:
        raise ValueError('Invalid IQR settings.')
    records = []
    for binIndex, values in enumerate(valuesByBin):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < minimumFitValues:
            raise ValueError(f'Insufficient fitting observations in bin {binIndex}: {len(values)}')
        q1, q3 = np.quantile(values, [.25, .75])
        iqr = q3-q1
        # A zero IQR is reported; strict fences flag deviations from a constant.
        records.append(dict(weeklyBin=binIndex, numberOfFitValues=len(values), q1=q1, q3=q3, iqr=iqr,
            moderateLower=q1-moderateMultiplier*iqr, moderateUpper=q3+moderateMultiplier*iqr,
            severeLower=q1-severeMultiplier*iqr, severeUpper=q3+severeMultiplier*iqr))
    return pd.DataFrame(records)


def classifyNdviOutliers(values, thresholds, minimumNdvi=.05, maximumNdvi=1.):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(thresholds) or not -1 <= minimumNdvi < maximumNdvi <= 1:
        raise ValueError('Invalid NDVI matrix or bounds.')
    observed = np.isfinite(values)
    domain = observed & ((values < minimumNdvi) | (values > maximumNdvi))
    comparable = observed & ~domain
    moderateOrSevere = comparable & ((values < thresholds.moderateLower.to_numpy()) | (values > thresholds.moderateUpper.to_numpy()))
    severe = comparable & ((values < thresholds.severeLower.to_numpy()) | (values > thresholds.severeUpper.to_numpy()))
    moderate = moderateOrSevere & ~severe
    return domain, moderate, severe


def longestConsecutiveFlags(flags):
    flags = np.asarray(flags, dtype=bool)
    run = np.zeros(len(flags), dtype=np.int16)
    longest = run.copy()
    for column in flags.T:
        run = np.where(column, run+1, 0)
        longest = np.maximum(longest, run)
    return longest

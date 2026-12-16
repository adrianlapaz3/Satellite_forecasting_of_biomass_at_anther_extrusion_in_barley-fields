"""Crop-domain rules evaluated on observed, retrospectively quality-controlled NDVI."""
import numpy as np
import pandas as pd

withinDomain = 'withinDomain'
outsideDomain = 'outsideDomain'
insufficientEvidence = 'insufficientEvidence'


def classifyThreshold(values, threshold, direction):
    """Three-bin conjunction: one counterexample disproves it; missing is unknown."""
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(float)
    threshold = np.asarray(threshold, dtype=values.dtype)
    if values.ndim != 2 or values.shape[1] != 3 or direction not in ('high', 'low'):
        raise ValueError('Expected three columns and high or low direction.')
    observed = np.isfinite(values)
    condition = values > threshold if direction == 'high' else values < threshold
    outside = (observed & condition).all(axis=1)
    within = (observed & ~condition).any(axis=1)
    return np.where(outside, outsideDomain, np.where(within, withinDomain, insufficientEvidence))


def applyHighEarlyNdviFilter(encoder, threshold=.40):
    return classifyThreshold(encoder[:, :3], threshold, 'high')


def applyLowLateNdviFilter(reference, threshold=.40):
    return classifyThreshold(reference[:, 13:16], threshold, 'low')


def applyLowEarlyNdviFilter(encoder, threshold):
    if threshold is None:
        return np.full(len(encoder), 'notApplied', dtype=object)
    return classifyThreshold(encoder[:, 6:9], threshold, 'low')


def evaluateEarlyNdviThresholds(encoder, reference, candidates, highEarlyThreshold=.40, lowLateThreshold=.40):
    """Counts for a single TRAIN field. F2 is an imperfect retrospective proxy.

    The comparison population has not been excluded by F1 and has at least two
    observed encoder bins. Unknown F2 is reported, never treated as a negative.
    Unknown F3 is treated as a non-exclusion (including in the recall denominator).
    """
    base = (applyHighEarlyNdviFilter(encoder, highEarlyThreshold) != outsideDomain) & (np.isfinite(encoder).sum(axis=1) >= 2)
    f2 = applyLowLateNdviFilter(reference, lowLateThreshold)
    positive = base & (f2 == outsideDomain)
    negative = base & (f2 == withinDomain)
    unknown = base & (f2 == insufficientEvidence)
    records = []
    for threshold in candidates:
        f3 = applyLowEarlyNdviFilter(encoder, threshold)
        flagged = f3 == outsideDomain
        records.append(dict(threshold=float(threshold), numberOfBasePixels=int(base.sum()),
            numberOfF2Outside=int(positive.sum()), numberOfF2Within=int(negative.sum()),
            numberOfF2Unknown=int(unknown.sum()), numberOfCapturedF2Outside=int((positive & flagged).sum()),
            numberOfExcludedF2Within=int((negative & flagged).sum()),
            numberOfExcludedF2Unknown=int((unknown & flagged).sum()),
            numberOfF3Unknown=int((base & (f3 == insufficientEvidence)).sum()),
            numberOfF3Outside=int((base & flagged).sum())))
    return pd.DataFrame(records)


def summarizeThresholdEvaluation(counts):
    table = counts.groupby('threshold', as_index=False).sum(numeric_only=True)
    table['captureFraction'] = table.numberOfCapturedF2Outside / table.numberOfF2Outside.replace(0, np.nan)
    table['extraExclusionFraction'] = table.numberOfExcludedF2Within / table.numberOfF2Within.replace(0, np.nan)
    return table


def selectEarlyNdviThreshold(table, minimumCapture=.80, maximumExtraExclusion=.05):
    """Select the smallest feasible threshold; disable F3 if none qualifies."""
    if not 0 <= minimumCapture <= 1 or not 0 <= maximumExtraExclusion <= 1:
        raise ValueError('Invalid F3 selection criteria.')
    feasible = table.captureFraction.ge(minimumCapture) & table.extraExclusionFraction.le(maximumExtraExclusion)
    return float(table.loc[feasible, 'threshold'].min()) if feasible.any() else None


def classifyCropDomain(reference, configuration, selectedEarlyThreshold):
    """Apply a single crop-domain decision to the entire pixel trajectory.

    Retrospective mode uses F1 and F2. Early mode uses F1 and the train-fitted
    F3 surrogate, without consulting future NDVI. Unknown is not exclusion.
    Neither mode independently establishes land-cover identity.
    """
    mode = configuration['cropDomainMode']
    encoder = reference[:, :9]
    f1 = applyHighEarlyNdviFilter(encoder, configuration['highEarlyThreshold'])
    f3 = applyLowEarlyNdviFilter(encoder, selectedEarlyThreshold)
    if mode == 'retrospective':
        f2 = applyLowLateNdviFilter(reference, configuration['lowLateThreshold'])
        excluded = (f1 == outsideDomain) | (f2 == outsideDomain)
    elif mode == 'early':
        f2 = np.full(len(reference), 'notApplied', dtype=object)
        excluded = (f1 == outsideDomain) | (f3 == outsideDomain)
    else:
        raise ValueError(f'Unknown crop-domain mode: {mode}')
    return f1, f2, f3, ~excluded

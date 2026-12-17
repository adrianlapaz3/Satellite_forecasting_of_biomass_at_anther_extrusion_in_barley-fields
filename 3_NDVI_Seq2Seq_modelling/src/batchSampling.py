"""Reproducible global mixed-field sampling without materializing model inputs."""
import numpy as np


def buildSamplingIndices(dataset, fraction=1.0, seed=42, minimumPerField=1):
    """Select a fixed fraction within each field from supervised development rows.

    Selection is proportional except for rounding and the minimum per field.
    Test selection is intentionally not supported by this function.
    """
    if dataset.partition not in ('train','validation') or not 0 < fraction <= 1 or minimumPerField < 0:
        raise ValueError('Invalid development sampling configuration.')
    rng = np.random.default_rng(seed)
    mask = dataset.arrays['isSupervisedEligible']
    selected = []
    for field in dataset.fields.itertuples(index=False):
        rows = np.flatnonzero(mask[field.startRow:field.endRow]) + field.startRow
        k = min(len(rows), max(minimumPerField, int(np.floor(fraction*len(rows)))))
        if k:
            selected.append(rows if k == len(rows) else rng.choice(rows, k, replace=False))
    return np.sort(np.concatenate(selected)).astype(np.int64) if selected else np.empty(0,np.int64)


def iterBatchIndices(rows, batchSize, seed=42, epoch=0, shuffle=True):
    """Shuffle the global row index, rather than iterating field shards."""
    rows = np.asarray(rows)
    if rows.ndim != 1 or rows.dtype.kind not in 'iu' or batchSize <= 0:
        raise ValueError('Invalid indices or batch size.')
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(rows) if shuffle else rows
    for start in range(0, len(order), batchSize):
        yield order[start:start+batchSize]

"""Nine-bin NDVI reconstruction. All fitting and application use encoder values only."""
import numpy as np

methodNames = ('M1', 'M2', 'M3', 'M4', 'M5', 'M6')
numberOfBins = 9
bitWeights = 2 ** np.arange(numberOfBins, dtype=np.int16)
patternSizes = np.array([int(x).bit_count() for x in range(512)])


def validateEncoder(values, minimumNdvi=.05, maximumNdvi=1.):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != numberOfBins:
        raise ValueError('Expected an n × 9 encoder matrix, not a reference trajectory.')
    if np.isinf(values).any() or (np.isfinite(values) & ((values < minimumNdvi-1e-7) | (values > maximumNdvi+1e-7))).any():
        raise ValueError('Invalid observed encoder NDVI.')
    return values


def missingPatternCodes(values):
    return (~np.isfinite(values)).astype(np.int16) @ bitWeights


def patternMask(code):
    return (int(code) & bitWeights) != 0


def reconstructNdviTrajectory(values, method, climatology=None, minimumNdvi=.05, maximumNdvi=1., reconstructionBounds=None):
    """Vectorized by observation pattern. Only missing entries are replaced.

    M3/M4 use additive anchoring at endpoints; M5/M6 interpolate anomalies.
    The supplied climatology must already be selected (pooled or sowing-month).
    """
    data = validateEncoder(values, minimumNdvi, maximumNdvi)
    if method not in methodNames:
        raise ValueError(f'Unknown method {method}')
    if (np.isfinite(data).sum(axis=1) < 2).any():
        raise ValueError('All methods require at least two observed bins.')
    if method in ('M3','M4','M5','M6'):
        climatology = np.asarray(climatology, dtype=float)
        if climatology.shape != (9,) or not np.isfinite(climatology).all():
            raise ValueError('A finite nine-bin climatology is required.')
    lower, upper = validateReconstructionBounds(reconstructionBounds, minimumNdvi, maximumNdvi)
    result = data.copy()
    codes = missingPatternCodes(data)
    for code in np.unique(codes):
        if code == 0:
            continue
        rows = np.flatnonzero(codes == code)
        missing = np.flatnonzero(patternMask(code))
        known = np.flatnonzero(~patternMask(code))
        observed = data[np.ix_(rows, known)]
        for k in missing:
            leading, trailing = k < known[0], k > known[-1]
            if leading or trailing:
                j = 0 if leading else -1
                if method == 'M2':
                    a, b = (0, 1) if leading else (-2, -1)
                    estimate = observed[:, a] + (observed[:, b]-observed[:, a])*(k-known[a])/(known[b]-known[a])
                elif method == 'M1':
                    estimate = observed[:, j]
                else:
                    estimate = observed[:, j] + climatology[k]-climatology[known[j]]
            else:
                b = np.searchsorted(known, k)
                a = b-1
                weight = (k-known[a])/(known[b]-known[a])
                estimate = (1-weight)*observed[:, a] + weight*observed[:, b]
                if method in ('M5','M6'):
                    estimate += climatology[k] - ((1-weight)*climatology[known[a]] + weight*climatology[known[b]])
            result[rows,k] = np.clip(estimate, lower[k], upper[k])
    if not np.isfinite(result).all() or not np.array_equal(result[np.isfinite(data)], data[np.isfinite(data)]):
        raise AssertionError('Reconstruction changed known values or left missing values.')
    return result


def createClimatologyAccumulator():
    return {month: {'sum':np.zeros(9), 'count':np.zeros(9,dtype=np.int64), 'fields':np.zeros(9,dtype=np.int64)} for month in range(13)}


def updateClimatology(accumulator, values, sowingMonth):
    month = int(sowingMonth)
    if month not in range(1,13):
        raise ValueError('Invalid sowing month.')
    values = np.asarray(values,dtype=float)
    if values.ndim != 2 or values.shape[1] != 9 or np.isinf(values).any():
        raise ValueError('Invalid climatology encoder.')
    count = np.isfinite(values).sum(axis=0)
    for key in (0,month):
        accumulator[key]['sum'] += np.nansum(values,axis=0)
        accumulator[key]['count'] += count
        accumulator[key]['fields'] += count > 0


def estimateNdviClimatology(accumulator, minimumMonthlyValues=30, minimumMonthlyFields=2):
    """Pixel-weighted pooled/monthly means; fallback per unsupported monthly bin."""
    pooled = accumulator[0]
    if (pooled['count'] == 0).any():
        raise ValueError('Pooled climatology has an unsupported encoder bin.')
    pooledMean = pooled['sum']/pooled['count']
    records = []
    monthly = {}
    for month in range(1,13):
        group = accumulator[month]
        use = (group['count'] >= minimumMonthlyValues) & (group['fields'] >= minimumMonthlyFields)
        mean = pooledMean.copy()
        mean[use] = group['sum'][use]/group['count'][use]
        monthly[month] = mean
        for k in range(9):
            records.append(dict(sowingMonth=month,weeklyBin=k,ndviClimatology=float(mean[k]),numberOfValues=int(group['count'][k]),numberOfFields=int(group['fields'][k]),usesPooledFallback=bool(not use[k])))
    for k in range(9):
        records.append(dict(sowingMonth=0,weeklyBin=k,ndviClimatology=float(pooledMean[k]),numberOfValues=int(pooled['count'][k]),numberOfFields=int(pooled['fields'][k]),usesPooledFallback=False))
    return {'pooled':pooledMean,'monthly':monthly,'records':records}


def climatologyForMethod(method, climatology, sowingMonth):
    if method in ('M3','M5'):
        return climatology['pooled']
    if method in ('M4','M6'):
        return climatology['monthly'][int(sowingMonth)]
    return None


def validateReconstructionBounds(bounds, minimumNdvi=.05, maximumNdvi=1.):
    """Empirical limits constrain missing estimates only, never observations."""
    if bounds is None:
        return np.full(9,minimumNdvi),np.full(9,maximumNdvi)
    limits=np.asarray(bounds,dtype=float)
    if (limits.shape!=(2,9) or not np.isfinite(limits).all()
            or (limits[0]>limits[1]).any() or (limits[0]<minimumNdvi-1e-7).any()
            or (limits[1]>maximumNdvi+1e-7).any()):
        raise ValueError('Invalid empirical reconstruction bounds (expected 2 x 9).')
    return np.clip(limits[0],minimumNdvi,maximumNdvi),np.clip(limits[1],minimumNdvi,maximumNdvi)


def createReconstructionBoundsAccumulator():
    return dict(minimum=np.full(9,np.inf),maximum=np.full(9,-np.inf),numberOfValues=np.zeros(9,dtype=np.int64),numberOfFields=np.zeros(9,dtype=np.int64))


def updateReconstructionBounds(accumulator, values):
    """Streaming min/max of the same cleaned fitting trajectories as climatology."""
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[1]!=9 or np.isinf(values).any():
        raise ValueError('Expected a cleaned encoder matrix.')
    if not len(values): return
    known=np.isfinite(values)
    accumulator['minimum']=np.minimum(accumulator['minimum'],np.where(known,values,np.inf).min(axis=0))
    accumulator['maximum']=np.maximum(accumulator['maximum'],np.where(known,values,-np.inf).max(axis=0))
    count=known.sum(axis=0)
    accumulator['numberOfValues']+=count
    accumulator['numberOfFields']+=count>0


def finalizeReconstructionBounds(accumulator, minimumNdvi=.05, maximumNdvi=1.):
    if (accumulator['numberOfValues']==0).any():
        raise ValueError('At least one cleaned fitting observation is required in every encoder bin.')
    limits=np.stack([accumulator['minimum'],accumulator['maximum']])
    lower,upper=validateReconstructionBounds(limits,minimumNdvi,maximumNdvi)
    records=[dict(weeklyBin=k,minimum=float(lower[k]),maximum=float(upper[k]),
        numberOfValues=int(accumulator['numberOfValues'][k]),numberOfFields=int(accumulator['numberOfFields'][k])) for k in range(9)]
    return np.stack([lower,upper]),records

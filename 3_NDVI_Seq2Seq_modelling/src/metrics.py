"""Mergeable accuracy statistics for observed NDVI references.

Statistics are pooled by valid pixel-week position, never by averaging RMSEs.
Undefined ratios, R2 and KGE are NaN. Bias is prediction minus observation.
"""
import numpy as np

STAT_NAMES = ('count', 'sumObserved', 'sumPredicted', 'sumObservedSquared',
              'sumPredictedSquared', 'sumCrossProduct', 'sumError',
              'sumSquaredError', 'sumAbsoluteError', 'sumSymmetricRelativeError')
METRIC_NAMES = ('count', 'meanObserved', 'meanPredicted', 'R2', 'KGE', 'MAE',
                'RMSE', 'RRMSE', 'SMAPE', 'MBE', 'PBIAS')


def referenceStatistics(observed, predicted, mask, axis=None):
    """Return additive float64 statistics, with last axis indexing STAT_NAMES."""
    y, p, m = np.asarray(observed), np.asarray(predicted), np.asarray(mask)
    if y.shape != p.shape or y.shape != m.shape or m.dtype != np.bool_:
        raise ValueError('Expected aligned observations, predictions and Boolean mask.')
    if not np.isfinite(p).all() or not np.isfinite(y[m]).all():
        raise ValueError('Nonfinite predictions or observed references are not permitted.')
    y = np.where(m, y, 0).astype(np.float64)
    p = np.where(m, p, 0).astype(np.float64)
    e = p-y
    d = np.abs(y)+np.abs(p)
    smape = np.divide(2*np.abs(e), d, out=np.zeros_like(d), where=d>0)
    return np.stack([np.sum(v, axis=axis, dtype=np.float64) for v in
                     (m,y,p,y*y,p*p,y*p,e,e*e,np.abs(e),smape)], axis=-1)


def metricsFromStatistics(stats):
    """Compute metrics over arbitrary leading dimensions of additive statistics."""
    s = np.asarray(stats, dtype=np.float64)
    if s.shape[-1] != len(STAT_NAMES):
        raise ValueError('Unexpected statistic dimensions.')
    n, sy, sp, syy, spp, syp, se, sse, sae, ss = np.moveaxis(s,-1,0)
    def ratio(a,b,valid):
        return np.divide(a,b,out=np.full_like(n,np.nan),where=valid)
    my,mp = ratio(sy,n,n>0),ratio(sp,n,n>0)
    vy = np.maximum(syy-sy* np.nan_to_num(my),0)
    vp = np.maximum(spp-sp* np.nan_to_num(mp),0)
    cov = syp-sy*np.nan_to_num(mp)
    # Ignore roundoff residuals for constant series (relative to raw sums).
    yVar = vy > 64*np.finfo(float).eps*np.maximum(syy, np.finfo(float).tiny)
    pVar = vp > 64*np.finfo(float).eps*np.maximum(spp, np.finfo(float).tiny)
    validMean = (n>0)&(my>0)
    rmse = np.sqrt(ratio(sse,n,n>0))
    r = np.clip(ratio(cov,np.sqrt(vy*vp),(n>1)&yVar&pVar),-1,1)
    alpha = np.sqrt(ratio(vp,vy,(n>1)&yVar))
    beta = ratio(mp,my,validMean)
    return dict(count=n.astype(np.int64),meanObserved=my,meanPredicted=mp,
                R2=1-ratio(sse,vy,(n>1)&yVar),KGE=1-np.sqrt((r-1)**2+(alpha-1)**2+(beta-1)**2),
                MAE=ratio(sae,n,n>0),RMSE=rmse,RRMSE=100*ratio(rmse,my,validMean),
                SMAPE=100*ratio(ss,n,n>0),MBE=ratio(se,n,n>0),PBIAS=100*ratio(se,sy,validMean))

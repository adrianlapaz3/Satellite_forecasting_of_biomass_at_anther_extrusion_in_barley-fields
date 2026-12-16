"""Exploratory randomized complete block ANOVA and protected Fisher LSD."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from .gapFilling import methodNames


def fitRandomizedBlockAnova(metrics, response='RMSE', logTransform=True, alpha=.05):
    if not 0 < alpha < 1: raise ValueError('Invalid significance level.')
    if metrics.growingSeason.isna().any() or not metrics.method.isin(methodNames).all():
        raise ValueError('Invalid season or method in annual metrics.')
    seasons=sorted(metrics.growingSeason.unique())
    matrix=metrics.pivot(index='growingSeason',columns='method',values=response).reindex(index=seasons,columns=methodNames)
    values=matrix.to_numpy(dtype=float)
    numberOfSeasons, numberOfMethods = values.shape
    if numberOfSeasons < 2:
        raise ValueError('At least two seasons are required.')
    methodDf = numberOfMethods - 1
    seasonDf = numberOfSeasons - 1
    residualDf = methodDf * seasonDf
    totalDf = values.size - 1
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError('A complete season-by-method metric matrix is required.')
    if logTransform and (values<=0).any():
        raise ValueError('Log ANOVA requires positive responses; do not silently add an epsilon.')
    y=np.log(values) if logTransform else values
    grand=y.mean(); methodMeans=y.mean(axis=0); yearMeans=y.mean(axis=1)
    residuals=y-methodMeans[None,:]-yearMeans[:,None]+grand
    ssMethod=numberOfSeasons*np.sum((methodMeans-grand)**2)
    ssYear=numberOfMethods*np.sum((yearMeans-grand)**2)
    ssResidual=np.sum(residuals**2)
    mse=ssResidual/residualDf
    fMethod=ssMethod/methodDf/mse if mse>0 else (np.inf if ssMethod>0 else 0.)
    fYear=ssYear/seasonDf/mse if mse>0 else (np.inf if ssYear>0 else 0.)
    pMethod=float(stats.f.sf(fMethod,methodDf,residualDf))
    table=pd.DataFrame([('Method',methodDf,ssMethod,ssMethod/methodDf,fMethod,pMethod),('Growing season',seasonDf,ssYear,ssYear/seasonDf,fYear,float(stats.f.sf(fYear,seasonDf,residualDf))),('Residual',residualDf,ssResidual,mse,np.nan,np.nan),('Total',totalDf,ssMethod+ssYear+ssResidual,np.nan,np.nan,np.nan)],columns=['source','df','sumSquares','meanSquare','F','pValue'])
    means=pd.DataFrame(dict(method=methodNames,arithmeticMean=values.mean(axis=0),analysisMean=methodMeans,backTransformedMean=np.exp(methodMeans) if logTransform else methodMeans))
    residualTable=pd.DataFrame(residuals,index=matrix.index,columns=matrix.columns).stack().rename('residual').reset_index()
    residualTable['fitted']= (methodMeans[None,:]+yearMeans[:,None]-grand).ravel()
    return dict(anova=table,means=means,residuals=residualTable,residualMse=float(mse),pMethod=pMethod,alpha=float(alpha),response=response,logTransform=bool(logTransform),numberOfSeasons=numberOfSeasons,numberOfMethods=numberOfMethods,residualDf=residualDf)


def calculateProtectedLsd(anovaResult):
    """No pairwise rejection or grouping if omnibus test is not significant."""
    protected=anovaResult['pMethod']<anovaResult['alpha']
    mse=anovaResult['residualMse']
    lsd=float(stats.t.ppf(1-anovaResult['alpha']/2,anovaResult['residualDf'])*np.sqrt(2*mse/anovaResult['numberOfSeasons'])) if protected else None
    means=anovaResult['means'].set_index('method').analysisMean
    records=[]
    for a,b in combinations(methodNames,2):
        diff=float(means[a]-means[b])
        records.append(dict(methodA=a,methodB=b,difference=diff,ratio=float(np.exp(diff)) if anovaResult['logTransform'] else np.nan,LSD=lsd,significant=(abs(diff)>lsd) if protected else None))
    return pd.DataFrame(records),lsd


def compactLetters(means, comparisons, lsd):
    """Maximal nonsignificant cliques; no letters when protected test is unavailable."""
    if lsd is None: return {m:'' for m in methodNames}
    nonSignificant={frozenset([r.methodA,r.methodB]) for r in comparisons.itertuples() if not r.significant}
    cliques=[]
    for size in range(6,0,-1):
        for group in combinations(methodNames,size):
            members=set(group)
            if any(members<=previous for previous in cliques): continue
            if all(frozenset(pair) in nonSignificant for pair in combinations(group,2)):
                cliques.append(members)
    cliques.sort(key=lambda group:min(means[m] for m in group))
    return {m:''.join(chr(97+i) for i,group in enumerate(cliques) if m in group) for m in methodNames}


def selectGapFillingMethod(anovaResult):
    """Significant omnibus: simplest within LSD of best mean; otherwise lowest mean.

    A nonsignificant difference is not evidence of equivalence. Complexity order
    M1–M6 is a prespecified practical tie-break, not a statistical ranking.
    """
    comparisons,lsd=calculateProtectedLsd(anovaResult)
    means=anovaResult['means'].copy().sort_values('analysisMean',kind='stable')
    best=means.iloc[0].method
    minimum=float(means.iloc[0].analysisMean)
    candidates=means.loc[means.analysisMean.le(minimum+lsd),'method'].tolist() if lsd is not None else [best]
    selected=next(m for m in methodNames if m in candidates)
    letters=compactLetters(means.set_index('method').analysisMean,comparisons,lsd)
    means['group']=means.method.map(letters)
    means['selected']=means.method.eq(selected)
    selection=dict(selectedMethod=selected,lowestMeanMethod=best,candidateMethods=candidates,protectedLSD=lsd,pMethod=anovaResult['pMethod'],response=anovaResult['response'],logTransform=anovaResult['logTransform'],selectionRule='simplestWithinProtectedLSD' if lsd is not None else 'lowestMeanWhenOmnibusNotSignificant')
    return selection,means,comparisons

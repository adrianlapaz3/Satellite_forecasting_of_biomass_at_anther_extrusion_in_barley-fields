"""Scientific diagnostics for the encoder gap-filling experiment."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from tqdm.auto import tqdm
from .gapFilling import methodNames, climatologyForMethod, reconstructNdviTrajectory
from .gapFillingEvaluation import cleanedEncoder
from .cleaningDiagnostics import calculateBoxplotStatistics


def plotGapFillingExamples(values, climatology, month=6):
    values=np.asarray(values,dtype=float)
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey=True)
    for ax,method in zip(axes.flat,methodNames):
        result=reconstructNdviTrajectory(values[None,:],method,climatologyForMethod(method,climatology,month))[0]
        ax.plot(range(9),result,'--',color='#EEAA44',linewidth=1.5,label='Reconstructed trajectory')
        ax.scatter(np.flatnonzero(np.isfinite(values)),values[np.isfinite(values)],color='#4477AA',zorder=3,label='Observed NDVI')
        ax.scatter(np.flatnonzero(~np.isfinite(values)),result[~np.isfinite(values)],color='#EEAA44',s=20,zorder=3)
        ax.set(title=method,xticks=range(9),ylim=(0,1.02))
    for ax in axes[:,0]: ax.set_ylabel('NDVI')
    for ax in axes[-1,:]: ax.set_xlabel('Encoder weekly bin')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1))
    return fig


def plotClimatologies(table, year):
    data=table.loc[table.growingSeason.eq(year)]
    fig,ax=plt.subplots(figsize=(8,4.5))
    for month,g in data.groupby('sowingMonth'):
        if month!=0 and g.usesPooledFallback.all(): continue
        ax.plot(g.weeklyBin,g.ndviClimatology,'o-',label='Pooled' if month==0 else f'Month {month}',linewidth=2.5 if month==0 else 1.3)
    ax.set(xlabel='Encoder weekly bin',ylabel='Mean observed NDVI',xticks=range(9),ylim=(0,1.02),title=f'Fitting climatologies — held-out {year}')
    ax.legend(frameon=False,ncol=2); fig.tight_layout(); return fig


def plotEvaluationSupport(support):
    summary=support.groupby('growingSeason')[['numberAtLeastSeven','numberAtLeastEight','numberComplete']].sum()
    fig,ax=plt.subplots(figsize=(8,4.5))
    summary.rename(columns={'numberAtLeastSeven':'≥7 observed','numberAtLeastEight':'≥8 observed','numberComplete':'9 observed'}).plot.bar(ax=ax,color=['#4477AA','#EEAA44','#228833'])
    ax.set(xlabel='Held-out growing season',ylabel='Forecast-eligible pixels'); ax.tick_params(axis='x',rotation=0); ax.legend(frameon=False); fig.tight_layout(); return fig


def plotPatternSupport(patternSupport):
    numerator=patternSupport.eligibleWeight.where(patternSupport.commonSupport,0).groupby(patternSupport.growingSeason).sum()
    denominator=patternSupport.groupby('growingSeason').eligibleWeight.sum()
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(numerator.index.astype(str),100*numerator/denominator,color='#4477AA')
    ax.set(xlabel='Held-out growing season',ylabel='Fitting missing-value weight retained (%)',ylim=(0,100)); fig.tight_layout(); return fig


def plotAnnualPerformance(metrics,response='RMSE'):
    fig,ax=plt.subplots(figsize=(8,4.5))
    for method in methodNames:
        g=metrics.loc[metrics.method.eq(method)].sort_values('growingSeason')
        ax.plot(g.growingSeason,g[response],'o-',label=method)
    ax.set(xlabel='Held-out growing season',ylabel='RRMSE (%)' if response=='RRMSE' else 'RMSE (NDVI)',xticks=sorted(metrics.growingSeason.unique()))
    ax.legend(frameon=False,ncol=3); fig.tight_layout(); return fig


def plotMethodMeans(means,response='RMSE',logTransform=True):
    means=means.sort_values('method')
    fig,ax=plt.subplots(figsize=(8,4.5))
    bars=ax.bar(means.method,means.backTransformedMean,color=np.where(means.selected,'#228833','#4477AA'))
    for bar,letter in zip(bars,means.group):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),letter,ha='center',va='bottom')
    ax.set(xlabel='Gap-filling method',ylabel=('Geometric mean ' if logTransform else 'Mean ')+response+(' (%)' if response=='RRMSE' else ' (NDVI)'))
    ax.margins(y=.15); fig.tight_layout(); return fig


def plotGapPositionPerformance(metrics):
    fig,ax=plt.subplots(figsize=(8,4.5))
    pivot=metrics.pivot(index='method',columns='gapPosition',values='RMSE').reindex(index=methodNames,columns=['leading','internal','trailing'])
    pivot.plot.bar(ax=ax,color=['#4477AA','#EEAA44','#228833'])
    ax.set(xlabel='Gap-filling method',ylabel='Pooled RMSE (NDVI)'); ax.tick_params(axis='x',rotation=0); ax.legend(title='Gap position',frameon=False); fig.tight_layout(); return fig


def plotAnovaResiduals(residuals):
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    axes[0].scatter(residuals.fitted,residuals.residual,color='#4477AA'); axes[0].axhline(0,color='0.5',linestyle='--'); axes[0].set(xlabel='Fitted response',ylabel='Residual')
    (theoretical,observed),(slope,intercept,_)=stats.probplot(residuals.residual,dist='norm')
    axes[1].scatter(theoretical,observed,color='#4477AA'); axes[1].plot(theoretical,slope*theoretical+intercept,color='0.5'); axes[1].set(xlabel='Theoretical normal quantile',ylabel='Ordered residual')
    fig.tight_layout(); return fig


def collectReconstructedDistributionStatistics(inventory, weeklyNdviDirectory, fitted, climatology, method, showProgress=True):
    """Exact boxplot statistics for matched forecast-eligible encoder trajectories."""
    records=[]; cfg=fitted['configuration']
    for partition in ('train','validation','test'):
        fields=inventory.loc[inventory.partition.eq(partition)&inventory.status.eq('readable')]
        samples={(stage,k):[] for stage in ('before','after') for k in range(9)}
        for row in tqdm(fields.itertuples(index=False),total=len(fields),disable=not showProgress,desc=f'Reconstruction distributions: {partition}'):
            _, values=cleanedEncoder(row,weeklyNdviDirectory,fitted)
            if not len(values): continue
            reconstructed=reconstructNdviTrajectory(values,method,climatologyForMethod(method,climatology,row.sowingMonth),cfg['minimumNdvi'],cfg['maximumNdvi'],climatology.get('reconstructionBounds'))
            for stage,matrix in [('before',values),('after',reconstructed)]:
                for k in range(9): samples[stage,k].append(matrix[np.isfinite(matrix[:,k]),k].astype(np.float32))
        for (stage,k),chunks in samples.items():
            records.append(dict(partition=partition,stage=stage,weeklyBin=k,**calculateBoxplotStatistics(np.concatenate(chunks) if chunks else [],200)))
            chunks.clear()
    return pd.DataFrame(records)


def plotReconstructedDistributions(table):
    fig,axes=plt.subplots(3,2,figsize=(9,9),sharex=True,sharey=True)
    for i,partition in enumerate(('train','validation','test')):
        for j,stage in enumerate(('before','after')):
            ax=axes[i,j]; g=table.loc[table.partition.eq(partition)&table.stage.eq(stage)&table.numberOfObservations.gt(0)].sort_values('weeklyBin')
            if len(g):
                artists=ax.bxp(g[['q1','med','q3','whislo','whishi','fliers']].to_dict('records'),positions=g.weeklyBin.tolist(),patch_artist=True,manage_ticks=False,flierprops=dict(marker='.',markersize=1.5,alpha=.2))
                for box in artists['boxes']: box.set_facecolor('#C2D9E9' if j==0 else '#F4DBBD')
            ax.set(ylim=(0,1.02),xlim=(-.6,8.6),xticks=range(9))
            if i==2: ax.set_xlabel('Encoder weekly bin')
        axes[i,0].set_ylabel(f'{partition.capitalize()} NDVI')
    axes[0,0].set_title('Observed before gap filling'); axes[0,1].set_title('After gap filling'); fig.tight_layout(); return fig


def plotWeeklyBinPerformance(metrics):
    """Pooled (not season- or pattern-weighted) RMSE for each encoder bin."""
    from .gapFillingEvaluation import calculateDescriptiveMetrics
    pooled=calculateDescriptiveMetrics(metrics,['method','weeklyBin'])
    fig,ax=plt.subplots(figsize=(8,4.5))
    for method in methodNames:
        g=pooled.loc[pooled.method.eq(method)].sort_values('weeklyBin')
        ax.plot(g.weeklyBin,g.RMSE,'o-',label=method)
    ax.set(xlabel='Encoder weekly bin',ylabel='Pooled RMSE (NDVI)',xticks=range(9),ylim=(0,None))
    ax.legend(frameon=False,ncol=3); fig.tight_layout(); return fig


def plotTrajectoryReconstructionExamples(examples, example):
    """Real held-out LOYO draw; missing reference values are never invented."""
    g=examples.loc[examples.example.eq(example)].sort_values('weeklyBin')
    if g.weeklyBin.tolist()!=list(range(9)): raise ValueError('Expected one complete nine-bin example record.')
    x=g.weeklyBin.to_numpy(); original=g.originalObservedNdvi.to_numpy(); retained=g.retainedNdvi.to_numpy()
    hidden=g.observationStatus.eq('artificiallyMasked').to_numpy(); natural=g.observationStatus.eq('preExistingMissing').to_numpy()
    known=np.isfinite(retained)
    fig,axes=plt.subplots(3,2,figsize=(10,9),sharex=True,sharey=True)
    for ax,method in zip(axes.flat,methodNames):
        prediction=g[method].to_numpy()
        for k in x[natural]: ax.axvspan(k-.36,k+.36,color='0.85',alpha=.6,zorder=0)
        ax.plot(x,original,':',color='0.40',linewidth=1.3,label='Observed before artificial masking')
        ax.plot(x,prediction,'--',color='#EEAA44',linewidth=1.5,label='Reconstructed trajectory')
        ax.scatter(x[known],retained[known],color='#4477AA',s=30,zorder=5,label='Retained observations')
        ax.scatter(x[hidden],original[hidden],facecolors='none',edgecolors='0.25',s=40,zorder=5,label='Artificially masked observations')
        ax.scatter(x[hidden],prediction[hidden],color='#EEAA44',s=24,zorder=4,label='Reconstructed masked values')
        ax.scatter(x[natural],prediction[natural],color='#EEAA44',marker='x',s=35,zorder=4,label='Reconstructed pre-existing gaps')
        rmse=np.sqrt(np.mean((prediction[hidden]-original[hidden])**2))
        ax.set(title=f'{method}  |  RMSE = {rmse:.3f}',xticks=range(9),ylim=(0,1.02),xlim=(-.5,8.5))
    for ax in axes[:,0]: ax.set_ylabel('NDVI')
    for ax in axes[-1,:]: ax.set_xlabel('Encoder weekly bin')
    from matplotlib.patches import Patch
    handles,labels=axes[0,0].get_legend_handles_labels()
    if natural.any(): handles.append(Patch(facecolor='0.85',alpha=.6)); labels.append('Pre-existing gaps (no reference)')
    else: handles=handles[:-1]; labels=labels[:-1]
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=9)
    first=g.iloc[0]
    fig.suptitle(f'{example.capitalize()} observed trajectory — held-out {first.growingSeason}\nField {first.fieldId}, pixel {first.pixelId}, mask {first.missingPatternCode}',fontsize=12)
    fig.tight_layout(rect=(0,.11,1,.94)); return fig


def plotObservedVersusReconstructed(sample, annualMetrics):
    """Matched graphic sample; annotations use full pattern-weighted annual metrics."""
    fig,axes=plt.subplots(3,2,figsize=(10,11),sharex=True,sharey=True)
    seasons=sorted(annualMetrics.growingSeason.unique())
    if len(seasons)<2 or not set(sample.growingSeason).issubset(seasons):
        raise ValueError('Invalid diagnostic seasons.')
    palette=['#4477AA','#EEAA44','#228833','#AA3377','#66CCEE','#CC6677']
    colors=dict(zip(seasons,palette if len(seasons)<=len(palette) else plt.get_cmap('tab20',len(seasons))(range(len(seasons)))))
    for ax,method in zip(axes.flat,methodNames):
        ax.plot([0,1],[0,1],':',color='0.4',linewidth=1,zorder=1)
        for year,g in sample.groupby('growingSeason'):
            ax.scatter(g.observedNdvi,g[method],s=7,alpha=.23,linewidths=0,color=colors[int(year)],label=str(year),rasterized=True,zorder=2)
        m=annualMetrics.loc[annualMetrics.method.eq(method)]
        if (len(m)!=len(seasons) or set(m.growingSeason)!=set(seasons)
                or not np.isfinite(m.RMSE).all() or (m.RMSE<=0).any()):
            raise ValueError('Expected one positive annual RMSE per season and method.')
        text=(f'GM RMSE = {np.exp(np.log(m.RMSE).mean()):.4f}\n'
              f'Mean RRMSE = {m.RRMSE.mean():.2f}%\n'
              f'Mean MAE = {m.MAE.mean():.4f}\nMean bias = {m.bias.mean():+.4f}')
        ax.text(.035,.965,text,transform=ax.transAxes,ha='left',va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=3))
        ax.set(title=method,xlim=(0,1.02),ylim=(0,1.02),xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6),aspect='equal')
    for ax in axes[:,0]: ax.set_ylabel('Reconstructed NDVI')
    for ax in axes[-1,:]: ax.set_xlabel('Observed NDVI')
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],linestyle='none',marker='o',markersize=6,color=colors[int(y)],label=str(y)) for y in sorted(sample.growingSeason.unique())]
    handles.append(Line2D([],[],linestyle=':',color='0.4',label='1:1'))
    fig.legend(handles=handles,loc='lower center',ncol=min(len(handles),7),frameon=False)
    fig.suptitle(f'Observed versus reconstructed NDVI — {len(sample):,} paired target occurrences per panel\nAnnotations: full annual pattern-weighted metrics (equal weight across seasons)',fontsize=11)
    fig.tight_layout(rect=(0,.045,1,.94)); return fig


def plotReconstructionBounds(bounds, climatologies):
    """Fold-specific empirical observed range and fitting climatology."""
    years=sorted(bounds.growingSeason.unique())
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey=True)
    for ax,year in zip(axes.flat,years):
        g=bounds.loc[bounds.growingSeason.eq(year)].sort_values('weeklyBin')
        c=climatologies.loc[climatologies.growingSeason.eq(year)&climatologies.sowingMonth.eq(0)].sort_values('weeklyBin')
        ax.fill_between(g.weeklyBin.to_numpy(),g.minimum.to_numpy(),g.maximum.to_numpy(),color='#4477AA',alpha=.20,label='Observed fitting range')
        ax.plot(g.weeklyBin,g.minimum,'--',color='#4477AA',linewidth=1)
        ax.plot(g.weeklyBin,g.maximum,'--',color='#4477AA',linewidth=1)
        ax.plot(c.weeklyBin,c.ndviClimatology,'o-',color='#228833',label='Pooled climatology')
        ax.axhline(.05,color='.55',linestyle=':',linewidth=1,label='Original lower limit')
        ax.set(title=f'Held-out {year}',xticks=range(9),ylim=(0,1.02),xlabel='Encoder weekly bin')
    for ax in axes.flat[len(years):]: ax.set_visible(False)
    for ax in axes[:,0]: ax.set_ylabel('NDVI')
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.07,1,1)); return fig

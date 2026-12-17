"""Publication figures using the supplied historical graphical style."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.colors import Normalize
from .modelComparison import EXPERIMENTS, MODEL_ORDER, mainRows

FIG_SIZE=(6,5.5)
DPI_SAVED=1300
FS_FIGURE=12; FS_SUBPLOT=11; FS_AXIS=9; FS_TICKS=8; FS_LEGEND=8; FS_METRICS=8; FS_COLORBAR=9
LW=1.5; MS=3
COLORS=dict(zip(EXPERIMENTS,['tab:blue','tab:orange','tab:green','tab:red']))


def saveFigure(fig,directory,name,dpi=DPI_SAVED):
    """High-resolution PNG and vector PDF; no rasterization of line/text panels."""
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    fig.savefig(directory/f'{name}.png',dpi=dpi,bbox_inches='tight',facecolor='white')
    fig.savefig(directory/f'{name}.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)


def styleAxis(ax):
    ax.tick_params(labelsize=FS_TICKS); ax.xaxis.label.set_size(FS_AXIS); ax.yaxis.label.set_size(FS_AXIS); ax.title.set_fontsize(FS_SUBPLOT)


def scientific(value,_):
    if value==0: return '0'
    exp=int(np.floor(np.log10(abs(value))))
    return rf'{value/10**exp:.1f}$\times10^{{{exp}}}$'


def lossCurves(histories,directory,dpi=DPI_SAVED):
    fig,axes=plt.subplots(2,2,figsize=FIG_SIZE,sharex=True,sharey=True,layout='constrained')
    for i,(e,ax) in enumerate(zip(EXPERIMENTS,axes.flat)):
        h=histories[e]; epoch=h['epoch'].to_numpy()+1 if 'epoch' in h else np.arange(1,len(h)+1)
        ax.plot(epoch,h.loss,color='darkgreen',lw=LW,label='Training'); ax.plot(epoch,h.val_loss,color='darkred',lw=LW,label='Validation')
        ax.set(title=e,xlabel='Epoch' if i>=2 else '',ylabel='Huber loss' if i%2==0 else ''); ax.yaxis.set_major_formatter(FuncFormatter(scientific)); styleAxis(ax)
        if i==0: ax.legend(fontsize=FS_LEGEND,frameon=False)
    saveFigure(fig,directory,'lossCurve',dpi)


def _dasAxis(ax,bins,labels):
    top=ax.secondary_xaxis('top'); top.set_xticks(np.arange(bins[0]-.5,bins[-1]+1,1)); top.set_xticklabels([str(7*b) for b in range(bins[0],bins[-1]+2)] if labels else [],rotation=45,ha='left',fontsize=FS_TICKS-1)
    if labels: top.set_xlabel('DAS',fontsize=FS_AXIS)


def horizonFigure(horizon,directory,season='all',family='Seq2Seq',dpi=DPI_SAVED):
    h=mainRows(horizon); h=h[h.referenceSet.eq('primary')&h.growingSeason.eq(str(season))]
    models=list(EXPERIMENTS) if family=='Seq2Seq' else [f'LightGBM_{e}' for e in EXPERIMENTS]
    fig,axes=plt.subplots(3,2,figsize=(5.5,8),sharex=True,layout='constrained')
    for i,(metric,ax) in enumerate(zip(['R2','KGE','RRMSE','SMAPE','MBE','PBIAS'],axes.flat)):
        for e,model in zip(EXPERIMENTS,models):
            g=h[h.model.eq(model)].sort_values('weeklyBin'); ax.plot(g.weeklyBin,g[metric],color=COLORS[e],marker='o',ms=MS,lw=LW,ls='--',label=e)
        if metric in ('MBE','PBIAS'):
            ax.axhline(0,color='black',lw=.6,alpha=.5); lo,hi=ax.get_ylim(); lim=max(abs(lo),abs(hi)); ax.set_ylim(-lim,lim)
        if metric in ('RRMSE','SMAPE'): ax.set_ylim(bottom=0)
        if metric in ('R2','KGE'): ax.set_ylim(top=1.02)
        if metric in ('RRMSE','SMAPE','PBIAS'): ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.0f}%'))
        else: ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.3f}' if metric=='MBE' else f'{x:.2f}'))
        ax.set(ylabel=r'$R^2$' if metric=='R2' else metric,xlim=(8.5,20.5),xticks=[10,12,14,16,18,20]); styleAxis(ax); _dasAxis(ax,list(range(9,21)),i<2)
        if i>=4: ax.set_xlabel('Bin',fontsize=FS_AXIS)
        if i==0: ax.legend(fontsize=FS_LEGEND,frameon=False,loc='best')
    name='temporalEvolutionOfMetricsByExperiment_conSesgo' if family=='Seq2Seq' else 'temporalEvolutionOfMetricsByLightGBM'
    saveFigure(fig,directory,name+('' if season=='all' else f'_{season}'),dpi)


def benchmarkHorizon(horizon,directory,dpi=DPI_SAVED):
    h=mainRows(horizon); h=h[h.referenceSet.eq('primary')&h.growingSeason.eq('all')]
    fig,axes=plt.subplots(2,1,figsize=FIG_SIZE,sharex=True,layout='constrained')
    for ax,metric in zip(axes,['RRMSE','KGE']):
        for i,model in enumerate(MODEL_ORDER):
            g=h[h.model.eq(model)].sort_values('weeklyBin'); exp=model.replace('LightGBM_','')
            col=COLORS.get(exp,['#555555','#8c564b','#9467bd','#17becf'][max(0,i-8)%4]); ls='--' if model.startswith('LightGBM') or model=='Anchored_climatology' else '-'
            ax.plot(g.weeklyBin,g[metric],label=model.replace('_',' '),color=col,ls=ls,lw=LW,marker='o' if i<8 else None,ms=MS)
        ax.set(ylabel=metric,xlim=(8.5,20.5),xticks=[10,12,14,16,18,20]); styleAxis(ax)
        if metric=='RRMSE': ax.set_ylim(bottom=0); ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.0f}%'))
    _dasAxis(axes[0],list(range(9,21)),True); axes[1].set_xlabel('Bin',fontsize=FS_AXIS); axes[0].legend(fontsize=7,ncol=3,frameon=False,loc='upper left')
    saveFigure(fig,directory,'benchmarkHorizonMetrics',dpi)


def _hexCounts(y,p,m,extent,chunkRows=32768):
    """Exact Matplotlib hexbin counts in bounded chunks on a fixed grid."""
    fig,ax=plt.subplots(); total=None; offsets=None; outside=0; n=0
    lo,hi,_,_=extent
    try:
        for start in range(0,len(y),chunkRows):
            stop=min(start+chunkRows,len(y)); mask=m[start:stop]; x=y[start:stop][mask]; z=p[start:stop][mask]
            if not np.isfinite(z).all(): raise ValueError('Nonfinite prediction.')
            inside=(x>=lo)&(x<=hi)&(z>=lo)&(z<=hi); outside+=int((~inside).sum()); n+=len(x)
            hb=ax.hexbin(x[inside],z[inside],gridsize=60,extent=extent,mincnt=0)
            counts=np.asarray(hb.get_array(),dtype=np.int64); off=np.asarray(hb.get_offsets())
            if total is None: total=counts.copy(); offsets=off.copy()
            else:
                if not np.array_equal(off,offsets): raise ValueError('Hexbin grid changed.')
                total+=counts
            hb.remove()
        if total.sum()+outside!=n: raise ValueError('Hexbin counts do not reconcile.')
        return total,offsets,outside
    finally: plt.close(fig)


def densityFigure(test,registry,aggregate,directory,dpi=DPI_SAVED):
    a=test['arrays']; mask=a['targetObservedMask']; y=a['targetObserved']; extent=(-.05,1.05,-.05,1.05); data={}
    for e in EXPERIMENTS:
        path=registry.loc[registry.model.eq(e)&registry.seed.eq(42),'predictionPath'].item(); p=np.load(path,mmap_mode='r'); data[e]=_hexCounts(y,p,mask,extent)
    vmax=max(1,max(d[0].max() for d in data.values())); norm=Normalize(1,max(2,vmax)); fig,axes=plt.subplots(2,2,figsize=FIG_SIZE,sharex=True,sharey=True,layout='constrained')
    for i,(e,ax) in enumerate(zip(EXPERIMENTS,axes.flat)):
        counts,offsets,outside=data[e]
        # Obtain exactly the polygon path used by hexbin, then replace its counts.
        hb=ax.hexbin([],[],gridsize=60,mincnt=0,extent=extent,cmap='nipy_spectral_r',norm=norm)
        if not np.array_equal(hb.get_offsets(),offsets): raise ValueError('Hexbin grid mismatch.')
        hb.set_array(np.ma.masked_where(counts==0,counts)); ax.plot(extent[:2],extent[:2],'k--',lw=1,alpha=.7)
        ax.set(xlim=extent[:2],ylim=extent[2:],aspect='equal',title=e,xlabel='Observed NDVI' if i>=2 else '',ylabel='Predicted NDVI' if i%2==0 else '')
        r=aggregate.loc[aggregate.model.eq(e)&aggregate.seed.eq(42)&aggregate.growingSeason.eq('all')&aggregate.referenceSet.eq('primary')].iloc[0]
        txt=f"n = {int(r['count']):,}\nR² = {r.R2:.2f} | KGE = {r.KGE:.2f}\nMAE = {r.MAE:.3f} | SMAPE = {r.SMAPE:.1f}%\nRMSE = {r.RMSE:.3f} | RRMSE = {r.RRMSE:.1f}%"
        if outside: txt+=f'\nOutside plot: {outside:,}'
        ax.text(.98,.02,txt,transform=ax.transAxes,ha='right',va='bottom',fontsize=FS_METRICS,bbox=dict(facecolor='white',alpha=.8,edgecolor='none')); styleAxis(ax)
    cb=fig.colorbar(hb,ax=axes,shrink=.65,pad=.02); cb.set_label('Pixel-week count',fontsize=FS_COLORBAR); cb.ax.tick_params(labelsize=FS_TICKS)
    saveFigure(fig,directory,'observedPredictedNdvi',dpi)
    return pd.DataFrame([dict(model=e,displayedPositions=int(data[e][0].sum()),outsidePlot=data[e][2]) for e in EXPERIMENTS])


def pixelExample(test,registry,directory,row=None,dpi=DPI_SAVED):
    a=test['arrays']; masks=a['targetObservedMask'];
    if row is None:
        # Fixed rule based on observation support only, not forecast accuracy.
        row=next((i for i in range(test['size']) if masks[i].sum()>=8),None)
        if row is None: row=int(np.argmax(masks.sum(axis=1)))
    if not 0<=row<test['size']: raise ValueError('Invalid example row.')
    fig,axes=plt.subplots(2,2,figsize=FIG_SIZE,sharex=True,sharey=True,layout='constrained'); x=a['ndviEncoder'][row]; y=a['targetObserved'][row]; m=masks[row]; rec=a['isReconstructed'][row]
    for i,(e,ax) in enumerate(zip(EXPERIMENTS,axes.flat)):
        p=np.load(registry.loc[registry.model.eq(e)&registry.seed.eq(42),'predictionPath'].item(),mmap_mode='r')[row]
        ax.plot(range(9),x,'o--',color='tab:blue',ms=MS,lw=LW,label='M3 encoder'); ax.scatter(np.arange(9)[rec],x[rec],color='tab:gray',s=15,zorder=4,label='Reconstructed encoder')
        ax.plot(np.arange(9,21),np.where(m,y,np.nan),'o-',color='tab:green',ms=MS,lw=LW,label='Observed'); ax.plot(range(8,21),np.r_[x[-1],p],'o--',color='tab:red',ms=MS,lw=LW,label='Forecast')
        ax.axvline(8.5,color='black',ls=':',lw=1,alpha=.5); ax.set(title=e,xlabel='Bin' if i>=2 else '',ylabel='NDVI' if i%2==0 else '',xlim=(-.5,20.5),xticks=[0,4,8,12,16,20]); styleAxis(ax); _dasAxis(ax,list(range(21)),i<2)
        # Limit labels to every second bin on this denser upper axis.
        top=ax.child_axes[-1]; top.set_xticks(np.arange(-.5,21,2)); top.set_xticklabels([str(i*7) for i in range(0,22,2)] if i<2 else [],rotation=45,ha='left',fontsize=7)
        if i==0: ax.legend(fontsize=7,frameon=False)
    saveFigure(fig,directory,'singlePixelNdviTimeSeries',dpi)
    f=test['fields'].iloc[int(a['fieldIndex'][row])]; return dict(row=int(row),fieldId=str(f.fieldId),pixelId=int(a['pixelId'][row]),growingSeason=int(f.growingSeason),validDecoderReferences=int(m.sum()))


def seedFigure(aggregate,directory,dpi=DPI_SAVED):
    f=aggregate[aggregate.referenceSet.eq('primary')&aggregate.growingSeason.eq('all')&aggregate.model.isin(EXPERIMENTS)]
    fig,ax=plt.subplots(figsize=(6,3.5),layout='constrained')
    for i,e in enumerate(EXPERIMENTS):
        g=f[f.model.eq(e)]; r=g[g.role.eq('replicate')].RRMSE.to_numpy(); main=g[g.seed.eq(42)].RRMSE.item()
        ax.scatter(np.full(len(r),i)+np.linspace(-.12,.12,len(r)),r,color=COLORS[e],s=18,alpha=.75); ax.errorbar(i,r.mean(),yerr=r.std(ddof=1),fmt='s',color='black',capsize=3,ms=4,label='Replicate mean ± SD' if i==0 else None)
        ax.scatter(i,main,marker='D',facecolors='none',edgecolors=COLORS[e],s=45,label='Primary model' if i==0 else None)
    ax.set(xticks=range(4),xticklabels=EXPERIMENTS,ylabel='RRMSE (%)'); styleAxis(ax); ax.legend(fontsize=FS_LEGEND,frameon=False); saveFigure(fig,directory,'trainingSeedVariability',dpi)


def fieldPerformanceFigure(summary,directory,dpi=DPI_SAVED):
    g=summary[summary.growingSeason.eq('all')].set_index('model').loc[list(MODEL_ORDER)]; y=np.arange(len(g)); fig,ax=plt.subplots(figsize=(6,5.5),layout='constrained')
    # Percentile intervals need not contain the point estimate; draw independent segments.
    ax.hlines(y,g.ciLower,g.ciUpper,color='#555555',lw=LW); ax.scatter(g.meanRRMSE,y,color='#4477AA',s=18); ax.set(yticks=y,yticklabels=[x.replace('_',' ') for x in g.index],xlabel='Field-mean RRMSE (%)'); ax.invert_yaxis(); styleAxis(ax); saveFigure(fig,directory,'fieldMeanRrmseBootstrap',dpi)


def overlapFigure(rows,directory,dpi=DPI_SAVED):
    f=rows[rows.growingSeason.eq('all')&rows.threshold.eq(.10)]
    if f.empty: return False
    fig,ax=plt.subplots(figsize=FIG_SIZE,layout='constrained'); labels=[]; values=[]
    for c in ['E2 − E1','E4 − E3','E4 − E1']:
        for group in ['low','high']:
            labels.append(f'{c}\n{group}'); values.append(f.loc[f.contrast.eq(c)&f.overlapGroup.eq(group),'differenceRRMSEpp'].to_numpy())
    ax.boxplot(values,showmeans=True,showfliers=False,labels=labels); ax.axhline(0,color='grey',lw=.8); ax.set_ylabel('Paired RRMSE difference (pp)'); styleAxis(ax); saveFigure(fig,directory,'contrastes_pareados_overlap',dpi); return True


def spatialFigure(test,registry,acquisitionDirectory,directory,fieldId='17999',dpi=DPI_SAVED):
    """Join actual pixel coordinates; never derive geometry from the local pixel ID."""
    fields=test['fields']; a=test['arrays']; chosen=fields[fields.fieldId.eq(str(fieldId))]
    if chosen.empty: return {'status':'skipped','reason':f'Field {fieldId} is not in Test; set exampleFieldId explicitly.'}
    f=chosen.iloc[0]; source=Path(acquisitionDirectory)/'data'/'dailyNdvi'/f'{fieldId}_dailyNdviPolygon.parquet'
    if not source.is_file(): return {'status':'skipped','reason':f'Missing coordinate file {source}'}
    coords=pd.read_parquet(source,columns=['pixelId','longitude','latitude']).dropna().drop_duplicates(); sl=slice(int(f.startRow),int(f.endRow)); ids=a['pixelId'][sl]
    coords=coords[coords.pixelId.isin(ids)]
    if coords.pixelId.duplicated().any(): return {'status':'skipped','reason':'A pixel ID maps to multiple distinct coordinates; no map produced.'}
    coords=pd.DataFrame({'pixelId':ids}).merge(coords,on='pixelId',how='left',validate='one_to_one')
    if coords[['longitude','latitude']].isna().any().any() or coords[['longitude','latitude']].duplicated().any(): return {'status':'skipped','reason':'Incomplete or ambiguous pixel coordinates.'}
    from pyproj import Transformer
    lon,lat=coords.longitude.mean(),coords.latitude.mean(); zone=min(60,max(1,int((lon+180)/6)+1)); crs=(32700 if lat<0 else 32600)+zone
    x,y=Transformer.from_crs(4326,crs,always_xy=True).transform(coords.longitude.to_numpy(),coords.latitude.to_numpy());
    from .metrics import referenceStatistics,metricsFromStatistics
    fig,axes=plt.subplots(2,2,figsize=(6,5),layout='constrained'); cmap=plt.get_cmap('RdYlGn_r').copy(); cmap.set_bad('white'); overflow={}
    for e,ax in zip(EXPERIMENTS,axes.flat):
        p=np.load(registry.loc[registry.model.eq(e)&registry.seed.eq(42),'predictionPath'].item(),mmap_mode='r')[sl]; r=metricsFromStatistics(referenceStatistics(a['targetObserved'][sl],p,a['targetObservedMask'][sl],axis=1))['RRMSE']; overflow[e]=int(np.sum(r>20));
        sc=ax.scatter(x,y,c=r,s=9,marker='s',cmap=cmap,vmin=0,vmax=20,linewidths=0); ax.set(title=e,aspect='equal'); ax.set_xticks([]); ax.set_yticks([]); styleAxis(ax)
    cb=fig.colorbar(sc,ax=axes,shrink=.7,extend='max'); cb.set_label('RRMSE (%)',fontsize=FS_COLORBAR); cb.ax.tick_params(labelsize=FS_TICKS); saveFigure(fig,directory,f'pixelLevelRrmseMap_field_{fieldId}',dpi)
    # Historical predicted/observed panels: four bins per page to retain readable text.
    # Show complete predictions and observed references only; white means missing observation.
    ndviCmap=plt.get_cmap('RdYlGn').copy(); ndviCmap.set_bad('white')
    predictionByModel={e:np.load(registry.loc[registry.model.eq(e)&registry.seed.eq(42),'predictionPath'].item(),mmap_mode='r')[sl] for e in EXPERIMENTS}
    observed=np.where(a['targetObservedMask'][sl],a['targetObserved'][sl],np.nan)
    for start in (9,13,17):
        fig,axes=plt.subplots(5,4,figsize=(7.2,8.75),layout='constrained')
        for i,name in enumerate((*EXPERIMENTS,'Observed')):
            for j,b in enumerate(range(start,start+4)):
                ax=axes[i,j]; vals=observed[:,b-9] if name=='Observed' else predictionByModel[name][:,b-9]
                valid=np.isfinite(vals); sc=ax.scatter(x[valid],y[valid],c=vals[valid],marker='s',s=5,cmap=ndviCmap,vmin=0,vmax=1,linewidths=0)
                ax.set(xlim=(x.min()-20,x.max()+20),ylim=(y.min()-20,y.max()+20),aspect='equal'); ax.set_xticks([]); ax.set_yticks([])
                if i==0: ax.set_title(f'Bin {b}\n{7*b}–{7*b+6} DAS',fontsize=FS_TICKS)
                if j==0: ax.set_ylabel(name,fontsize=FS_AXIS)
        cb=fig.colorbar(sc,ax=axes,shrink=.65,extend='both'); cb.set_label('NDVI',fontsize=FS_COLORBAR); cb.ax.tick_params(labelsize=FS_TICKS)
        saveFigure(fig,directory,f'predictedAndObservedNdviMaps_field_{fieldId}_bins{start:02d}_{start+3:02d}',dpi)
    from .modelComparison import sha256File
    return dict(status='complete',fieldId=str(fieldId),coordinateSource=str(source),coordinateSha256=sha256File(source),above20Percent=overflow,projection=f'EPSG:{crs}')

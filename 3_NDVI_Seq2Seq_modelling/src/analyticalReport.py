"""Read-only reporting for a verified analytical subset of frozen forecasts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import modelComparison as cmp

def verifyLineage(module,parent,derived):
    module=Path(module)
    proof=cmp.readJson(module/'analysisLineage.json')
    compact=module/'3_1_Horizon_construction/data/compactDatasetJointDevelopmentV3'
    if not (proof['parent']==parent==cmp.sha256File(module/'parentCompact.json')
            and proof['derived']==derived==cmp.sha256File(compact/'datasetConfiguration.json')):return False
    cfg=cmp.readJson(compact/'datasetConfiguration.json')
    frozen=cmp.readJson(module/'parentCompact.json')
    for k in ('partitionPolicy','partitionSeasons','encoderBins','decoderBins','staticDescriptors','testReconstruction'):
        if cfg[k]!=frozen[k]:return False
    if frozen['partitionCounts']['test']-cfg['partitionCounts']['test']!=proof['removedRows']:return False
    expected={str(p.relative_to(module.parent)) for part in ('train','validation') for p in (compact/part).glob('*') if p.is_file()}
    expected.update(str(p.relative_to(module.parent)) for p in (compact.parent/'samplingV3').glob('*Rows.npy'))
    if not expected or not expected.issubset(proof['development']):return False
    for k,v in proof['development'].items():
        if cmp.sha256File(module.parent/k)!=v:return False
    if set(proof['test'])!=set(cfg['arrayFiles']['test'])|{'fieldMetadata.csv'}:return False
    return all(cmp.sha256File(compact/'test'/k)==v for k,v in proof['test'].items())

def show(module,stem):
    from IPython.display import display
    from matplotlib import pyplot as plt
    seq=stem.startswith('3_4_')
    root=module/('3_4_Experiment_evaluation' if seq else '3_5_Benchmark_models')
    group=stem.split('_')[-1] if seq else {'1':'Reference_models','2':'Parametric_curve','3':'LightGBM'}[stem.split('_')[2]]
    path=root/'data'/group
    mf,pr={'Reference_models':('evaluatedReferenceModels','referenceEvaluationProtocol'),
           'Parametric_curve':('evaluatedParametricModel','parametricEvaluationProtocol'),
           'LightGBM':('evaluatedLightGBMModels','lightgbmEvaluationProtocol')}.get(group,('evaluatedModels','evaluationProtocol'))
    m=cmp.readJson(path/(mf+'.json'))
    protocol=cmp.readJson(path/(pr+'.json'))
    proof=cmp.readJson(module/'analysisLineage.json')
    if (cmp.canonicalDigest(protocol)!=m['evaluationProtocolSha256'] or
        protocol["analysisLineageSha256"]!=cmp.sha256File(module/'analysisLineage.json') or
        m["testFileSha256"]!=proof["test"] or not verifyLineage(module,proof['parent'],protocol['compactConfigurationSha256'])):
        raise ValueError("Invalid analytical lineage")
    print(group, 'Test trajectories', m['forecastRows'])
    tables={k:[] for k in cmp.TABLES[:3]}
    for key,entry in m['models'].items():
        folder=(path/entry['predictions']).parent
        result=cmp.readJson(folder/'result.json')
        if result['evaluationProtocolSha256']!=m['evaluationProtocolSha256'] or result['artifactSha256']!=entry['artifactSha256']:raise ValueError(key)
        for name,h in entry['artifactSha256'].items():
            if cmp.sha256File(folder/name)!=h:raise ValueError(name)
        print(key,'below 0',result['belowZero'],'above 1',result['aboveOne'])
        for k in tables:
            t=pd.read_csv(path/entry[k],dtype={'growingSeason':str,'fieldId':str})
            tables[k].append(t.assign(model=group if seq else key,seed=int(key) if seq else -1,role=entry['role']))
    a,h,f=[pd.concat(x,ignore_index=True) for x in tables.values()]
    display(a.loc[a.role.ne('replicate')].round(5))
    display(f.loc[f.role.ne('replicate')&f.referenceSet.eq('primary')].groupby(['model','growingSeason']).RRMSE.agg(['count','mean','median','std']))
    plot=h[h.referenceSet.eq('primary')&h.role.ne('replicate')]
    if not seq:plot=plot.loc[plot.growingSeason.eq('all')]
    out=root/'figures'/stem
    out.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.show()
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
    for ax,metric in zip(axes.flat,['R2','KGE','RRMSE','SMAPE','MBE','PBIAS']):
        for label,g in plot.groupby('growingSeason' if seq else 'model'):
            g=g.sort_values('weeklyBin')
            ax.plot(g.weeklyBin,g[metric],marker='o',label=label)
        if metric in ('MBE','PBIAS'):ax.axhline(0,color='grey',linewidth=.8)
        ax.set(xlabel='Decoder bin',ylabel=metric,xticks=[9,12,15,18,20])
    axes.flat[0].legend()
    save(fig,'primaryHorizonMetrics')
    if seq:
        display(a[a.role.eq('replicate')&a.referenceSet.eq('primary')].round(5))
        r=h[h.role.eq('replicate')&h.referenceSet.eq('primary')&h.growingSeason.eq('all')].groupby('weeklyBin').RRMSE.agg(['mean','std'])
        fig,ax=plt.subplots(figsize=(8,4))
        ax.plot(r.index,r['mean'],label='Replicate mean')
        ax.fill_between(r.index.to_numpy(),(r['mean']-r['std']).to_numpy(),(r['mean']+r['std']).to_numpy(),alpha=.2,label='±1 SD')
        ax.set(xlabel='Decoder bin',ylabel='RRMSE (%)')
        ax.legend()
        save(fig,'replicateHorizonRRMSE')

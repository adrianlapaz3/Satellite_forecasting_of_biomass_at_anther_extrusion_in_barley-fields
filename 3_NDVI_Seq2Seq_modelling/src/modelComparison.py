"""Read frozen evaluation artifacts and compare models without fitting or selection."""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
import pandas as pd

EXPERIMENTS = ('E1','E2','E3','E4')
REPLICATE_SEEDS = (11,22,33,44,55)
METRICS = ('R2','KGE','MAE','RMSE','RRMSE','SMAPE','MBE','PBIAS')
MODEL_ORDER = (*EXPERIMENTS, *(f'LightGBM_{e}' for e in EXPERIMENTS), 'Parametric_curve','Persistence','Climatological_mean','Anchored_climatology')
TABLES = ('aggregateMetrics','horizonMetrics','fieldMetrics','fieldHorizonMetrics')
SEASONS = ('all','2024','2025')


def sha256File(path):
    h = hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda: stream.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def readJson(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def canonicalDigest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def loadTest(compactDirectory):
    """Memory-map Test only; never reconstruct or open development arrays."""
    root = Path(compactDirectory); config = readJson(root/'datasetConfiguration.json'); folder = root/'test'
    if config['testReconstruction'] is not False or config['decoderBins'] != list(range(9,21)):
        raise ValueError('Unexpected Test configuration.')
    names = config['arrayFiles']['test']
    if any('Joint' in n or 'targetReconstructed' in n for n in names):
        raise ValueError('Development reconstruction found in Test.')
    arrays = {Path(n).stem:np.load(folder/n,mmap_mode='r',allow_pickle=False) for n in names}
    fields = pd.read_csv(folder/'fieldMetadata.csv',dtype={'fieldId':str})
    size = len(arrays['pixelId']); offset = 0
    if fields.fieldId.duplicated().any() or set(fields.growingSeason)!={2024,2025} or not fields.partition.eq('test').all():
        raise ValueError('Invalid Test field inventory.')
    counts = []
    for i,f in enumerate(fields.itertuples(index=False)):
        lo,hi = int(f.startRow),int(f.endRow); sl = slice(lo,hi)
        if f.fieldIndex!=i or lo!=offset or hi-lo!=f.numberForecastPixels or not np.all(arrays['fieldIndex'][sl]==i) or len(np.unique(arrays['pixelId'][sl]))!=hi-lo:
            raise ValueError('Invalid field/pixel order.')
        p,u = arrays['targetObservedMask'][sl], arrays['targetUnfilteredMask'][sl]
        y,z = arrays['targetObserved'][sl], arrays['targetUnfiltered'][sl]
        if not np.array_equal(p,np.isfinite(y)) or not np.array_equal(u,np.isfinite(z)) or (p&~u).any() or not np.array_equal(y[p],z[p]) or not np.isfinite(arrays['ndviEncoder'][sl]).all():
            raise ValueError('Invalid Test references.')
        for reference,mask in [('primary',p),('complementary',u)]:
            for j,n in enumerate(mask.sum(axis=0)):
                counts.append(dict(fieldId=str(f.fieldId),fieldIndex=i,growingSeason=str(f.growingSeason),referenceSet=reference,weeklyBin=j+9,count=int(n)))
        offset=hi
    if offset!=size or size!=config['partitionCounts']['test']:
        raise ValueError('Invalid Test row count.')
    hashes={n:sha256File(folder/n) for n in ['fieldMetadata.csv',*names]}
    return dict(root=root,configuration=config,configurationSha256=sha256File(root/'datasetConfiguration.json'),arrays=arrays,fields=fields,size=size,hashes=hashes,counts=pd.DataFrame(counts))


def loadEvaluations(moduleDirectory,test):
    """Require all twelve primary/supplementary models and twenty replicates."""
    module=Path(moduleDirectory); specs=[]
    for e in EXPERIMENTS:
        root=module/'3_4_Experiment_evaluation'/'data'/e
        specs.append((root,'evaluatedModels.json','evaluationProtocol.json',e))
    base=module/'3_5_Benchmark_models'/'data'
    specs += [(base/'Reference_models','evaluatedReferenceModels.json','referenceEvaluationProtocol.json',None),
              (base/'Parametric_curve','evaluatedParametricModel.json','parametricEvaluationProtocol.json',None),
              (base/'LightGBM','evaluatedLightGBMModels.json','lightgbmEvaluationProtocol.json',None)]
    records=[]; provenance={}; tables={t:[] for t in TABLES}
    for root,manifestName,protocolName,e in specs:
        manifest=readJson(root/manifestName); protocol=readJson(root/protocolName)
        if manifest['evaluationProtocolSha256']!=canonicalDigest(protocol) or manifest['testFileSha256']!=test['hashes'] or protocol['testFileSha256']!=test['hashes'] or protocol.get('compactConfigurationSha256',manifest.get('compactConfigurationSha256'))!=test['configurationSha256']:
            raise ValueError(f'Incompatible Test provenance: {root}')
        if manifest['forecastRows']!=test['size'] or manifest['decoderBins']!=list(range(9,21)) or manifest['rowOrder']!='compact Test row order':
            raise ValueError(f'Incompatible forecast layout: {root}')
        if not e:
            upstreamName,upstreamKey = {'Reference_models':('referenceProtocol.json','referenceProtocolSha256'),'Parametric_curve':('parametricProtocol.json','parametricProtocolSha256'),'LightGBM':('lightgbmTrainingProtocol.json','trainingProtocolSha256')}[root.name]
            upstream=readJson(root/upstreamName)
            if protocol[upstreamKey]!=canonicalDigest(upstream) or manifest[upstreamKey]!=canonicalDigest(upstream) or not _compatible_parent(module,upstream['compactConfigurationSha256'],test,protocol):
                raise ValueError(f'Incompatible benchmark training protocol: {root}')
            provenance[str((root/upstreamName).relative_to(module))]=sha256File(root/upstreamName)
        expected = set(map(str,(42,*REPLICATE_SEEDS))) if e else ({'Persistence','Climatological_mean','Anchored_climatology'} if root.name=='Reference_models' else {'Parametric_curve'} if root.name=='Parametric_curve' else {f'LightGBM_{x}' for x in EXPERIMENTS})
        if set(manifest['models'])!=expected or (e and (manifest['primarySeed']!=42 or manifest['replicateSeeds']!=list(REPLICATE_SEEDS))):
            raise ValueError(f'Incomplete model inventory: {root}')
        provenance[str((root/manifestName).relative_to(module))]=sha256File(root/manifestName)
        provenance[str((root/protocolName).relative_to(module))]=sha256File(root/protocolName)
        for key,entry in manifest['models'].items():
            model=e or key; seed=int(key) if e else -1
            role='replicate' if e and seed!=42 else ('supplementary' if model=='Anchored_climatology' else 'main')
            pred=root/entry['predictions']; directory=pred.parent
            result=readJson(directory/'result.json')
            if result['status']!='complete' or result['artifactSha256']!=entry['artifactSha256'] or result['evaluationProtocolSha256']!=manifest['evaluationProtocolSha256']:
                raise ValueError(f'Incomplete or inconsistent result: {directory}')
            for name,digest in entry['artifactSha256'].items():
                if sha256File(directory/name)!=digest: raise ValueError(f'Changed artifact: {directory/name}')
            if any((root/entry[t]).resolve()!=(directory/f'{t}.csv').resolve() or f'{t}.csv' not in entry['artifactSha256'] for t in TABLES) or 'predictions.npy' not in entry['artifactSha256']:
                raise ValueError('Unverified artifact path.')
            prediction=np.load(pred,mmap_mode='r',allow_pickle=False)
            if prediction.shape!=(test['size'],12) or prediction.dtype!=np.float32: raise ValueError('Invalid forecast array.')
            meta=dict(model=model,seed=seed,role=role)
            records.append({**meta,'predictionPath':pred,'directory':directory,'belowZero':result.get('belowZero'), 'aboveOne':result.get('aboveOne')})
            for t in TABLES:
                df=pd.read_csv(root/entry[t],dtype={'growingSeason':str,'fieldId':str})
                verifyCounts(df,t,test['counts'])
                tables[t].append(df.assign(**meta))
    registry=pd.DataFrame(records)
    if set(registry.loc[registry.role!='replicate','model'])!=set(MODEL_ORDER) or len(registry)!=32: raise ValueError('Incorrect evaluation inventory.')
    return registry,{k:pd.concat(v,ignore_index=True) for k,v in tables.items()},provenance


def verifyCounts(table,kind,counts):
    keys=['referenceSet','growingSeason']; fieldKeys=['fieldId','fieldIndex']
    if kind.startswith('field'): keys+=fieldKeys
    if kind in ('horizonMetrics','fieldHorizonMetrics'): keys+=['weeklyBin']
    expected=counts.groupby(keys,as_index=False)['count'].sum()
    if not kind.startswith('field'):
        overall=counts.assign(growingSeason='all').groupby(keys,as_index=False)['count'].sum()
        expected=pd.concat([expected,overall],ignore_index=True)
    actual=table[keys+['count']]
    if actual.duplicated(keys).any(): raise ValueError('Duplicate metric keys.')
    merged=expected.merge(actual,on=keys,how='outer',suffixes=('_expected','_actual'),indicator=True,validate='one_to_one')
    if not merged._merge.eq('both').all() or not merged.count_expected.eq(merged.count_actual).all():
        raise ValueError(f'Reference count mismatch: {kind}')


def mainRows(table):
    return table.loc[table.role.ne('replicate')].copy()


def fieldMatrix(fields,referenceSet='primary',season='all',minimumReferences=5,models=MODEL_ORDER):
    """Equal field weights; require a common set and report excluded fields."""
    f=mainRows(fields); f=f[f.referenceSet.eq(referenceSet)&f.model.isin(models)]
    if season!='all': f=f[f.growingSeason.eq(str(season))]
    index=['growingSeason','fieldId']; count=f.pivot(index=index,columns='model',values='count').reindex(columns=models)
    score=f.pivot(index=index,columns='model',values='RRMSE').reindex(columns=models)
    if count.isna().any().any() or not count.eq(count.iloc[:,0],axis=0).all().all(): raise ValueError('Nonmatching field support.')
    eligible=count.iloc[:,0].ge(minimumReferences)&np.isfinite(score).all(axis=1)
    return score.loc[eligible],dict(totalFields=len(score),eligibleFields=int(eligible.sum()),excludedFields=int((~eligible).sum()),minimumReferences=minimumReferences)


def bootstrapMeans(matrix,nResamples=2000,seed=42):
    """Shared field-season resampling, stratified by season; equal field weights."""
    if nResamples<2 or matrix.empty: raise ValueError('Insufficient bootstrap input.')
    rng=np.random.default_rng(seed); samples=np.zeros((nResamples,matrix.shape[1]))
    for _,group in matrix.groupby(level='growingSeason',sort=True):
        a=group.to_numpy(float); n=len(a)
        for lo in range(0,nResamples,64):
            hi=min(lo+64,nResamples); indices=rng.integers(0,n,size=(hi-lo,n))
            samples[lo:hi]+=a[indices].sum(axis=1)
    return samples/len(matrix)


def compareFields(fields,nResamples=2000,seed=42,minimumReferences=5):
    summaries=[]; contrasts=[]; coverage=[]
    for season in SEASONS:
        matrix,info=fieldMatrix(fields,season=season,minimumReferences=minimumReferences)
        coverage.append(dict(growingSeason=season,**info)); boot=bootstrapMeans(matrix,nResamples,seed)
        for j,model in enumerate(matrix.columns):
            lo,hi=np.percentile(boot[:,j],[2.5,97.5]); x=matrix[model]
            summaries.append(dict(growingSeason=season,model=model,fields=len(x),meanRRMSE=x.mean(),medianRRMSE=x.median(),sdRRMSE=x.std(ddof=1),ciLower=lo,ciUpper=hi))
        for a,b in itertools.combinations(range(len(matrix.columns)),2):
            diff=boot[:,a]-boot[:,b]; lo,hi=np.percentile(diff,[2.5,97.5])
            contrasts.append(dict(growingSeason=season,modelA=matrix.columns[a],modelB=matrix.columns[b],fields=len(matrix),differenceRRMSEpp=matrix.iloc[:,a].mean()-matrix.iloc[:,b].mean(),ciLower=lo,ciUpper=hi,intervalExcludesZero=bool(lo>0 or hi<0)))
    return pd.DataFrame(summaries),pd.DataFrame(contrasts),pd.DataFrame(coverage)


def seedSummary(aggregate,horizon):
    def summarize(table,keys):
        df=table.loc[table.role.eq('replicate')].copy(); rows=[]
        for key,g in df.groupby(keys,sort=False):
            if set(g.seed)!=set(REPLICATE_SEEDS) or len(g)!=5: raise ValueError('Incomplete replicate group.')
            row=dict(zip(keys,key)); row['seeds']=5
            for m in METRICS:
                x=g[m]; row[m+'DefinedSeeds']=int(x.notna().sum()); row[m+'Mean']=x.mean() if x.notna().all() else np.nan; row[m+'SD']=x.std(ddof=1) if x.notna().all() else np.nan
            rows.append(row)
        return pd.DataFrame(rows)
    keys=['model','growingSeason','referenceSet']
    return summarize(aggregate,keys),summarize(horizon,keys+['weeklyBin'])


def screeningSensitivity(aggregate):
    f=mainRows(aggregate); p=f.pivot(index=['model','growingSeason','role'],columns='referenceSet',values=['count',*METRICS]); result=p.index.to_frame(index=False)
    for m in ['count',*METRICS]:
        result[m+'Primary']=p[(m,'primary')].to_numpy(); result[m+'Complementary']=p[(m,'complementary')].to_numpy(); result[m+'Difference']=result[m+'Complementary']-result[m+'Primary']
    return result


def reproducibilityTables(moduleDirectory):
    """Recover settings and histories actually used, not historical manuscript values."""
    module=Path(moduleDirectory); models=[]; settings=[]; histories={}; hashes={}
    for e in EXPERIMENTS:
        root=module/'3_3_Model_training'/'data'/e; path=root/'trainingProtocol.json'; protocol=readJson(path)
        studyRoot=module/'3_2_Hyperparameter_optimization'/'data'/e
        study=readJson(studyRoot/'studyProtocol.json'); selected=readJson(studyRoot/'bestHyperparameters.json')
        if protocol['studyProtocolSha256']!=canonicalDigest(study) or protocol['selectedConfigurationSha256']!=sha256File(studyRoot/'bestHyperparameters.json') or protocol['modelConfiguration']!=selected['modelConfiguration']:
            raise ValueError('Training/optimization provenance mismatch.')
        for p in (path,studyRoot/'studyProtocol.json',studyRoot/'bestHyperparameters.json'):
            hashes[str(p.relative_to(module))]=sha256File(p)
        for group,obj in [('model',protocol['modelConfiguration']),('training',protocol['trainingConfiguration']),('scheduler',protocol['schedulerConfiguration']),('earlyStopping',protocol['earlyStoppingConfiguration']),('software',protocol['software']),('optimization',study)]:
            for key,value in obj.items(): settings.append(dict(experiment=e,group=group,setting=key,value=json.dumps(value,ensure_ascii=False)))
        for seed in (42,*REPLICATE_SEEDS):
            d=root/f'seed_{seed}'; result=readJson(d/'result.json')
            if result['status']!='complete' or result['trainingProtocolSha256']!=canonicalDigest(protocol) or result['seed']!=seed or sha256File(d/'history.csv')!=result['artifactSha256']['history.csv']:
                raise ValueError('Changed training history.')
            hashes[str((d/'result.json').relative_to(module))]=sha256File(d/'result.json'); hashes[str((d/'history.csv').relative_to(module))]=sha256File(d/'history.csv')
            models.append(dict(experiment=e,seed=seed,**{k:protocol['modelConfiguration'][k] for k in ('hiddenSize','learningRate','lambdaL2','encoderFeatures')},**{k:result[k] for k in ('modelParameters','bestEpoch','epochsRun','bestValidationRrmse','trainRows','validationRows','teacherForcedValLossAtBestEpoch')}))
            if seed==42: histories[e]=pd.read_csv(d/'history.csv')
    return pd.DataFrame(models),pd.DataFrame(settings),histories,hashes


def strataAnalysis(fields,inventory):
    """Use original dates/cultivars, never infer them from normalized features."""
    meta=inventory[['fieldId','sowingDate','cultivar']].copy(); meta.fieldId=meta.fieldId.astype(str)
    if meta.fieldId.duplicated().any(): raise ValueError('Duplicate metadata field IDs.')
    date=pd.to_datetime(meta.sowingDate,errors='coerce'); month=date.dt.month; day=date.dt.day
    meta['sowingWindow']=np.select([month.eq(5),month.eq(6)&day.le(15),month.eq(6)&day.gt(15),month.eq(7)],['May','1–15 June','16–30 June','July'],default='Other date')
    meta.loc[date.isna(),'sowingWindow']='Unknown'; meta['sowingDOY']=date.dt.dayofyear
    meta['cultivar']=meta.cultivar.fillna('Unknown').replace('', 'Unknown')
    matrix,_=fieldMatrix(fields,minimumReferences=1,models=MODEL_ORDER)
    df=matrix.reset_index().merge(meta,on='fieldId',how='left',validate='one_to_one',indicator=True)
    coverage=df.groupby(['growingSeason','_merge'],observed=True).size().rename('fields').reset_index()
    df=df[df._merge.eq('both')]; rows=[]; correlations=[]
    for season in SEASONS:
        g=df if season=='all' else df[df.growingSeason.eq(season)]
        for kind in ('sowingWindow','cultivar'):
            for label,s in g.groupby(kind,dropna=False):
                rows.append(dict(growingSeason=season,stratum=kind,category=label,fields=len(s),**s[list(MODEL_ORDER)].mean().to_dict()))
        for model in MODEL_ORDER:
            pairs=g[['sowingDOY',model]].dropna(); correlations.append(dict(growingSeason=season,model=model,fields=len(pairs),spearmanR=pairs.sowingDOY.rank().corr(pairs[model].rank()) if len(pairs)>1 else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(correlations),coverage


def overlapAnalysis(fields,overlap,nResamples=10000,seed=42):
    """Maximum pairwise overlap with development, using actual module-2 inventory."""
    ov=overlap.loc[overlap.comparison.eq('developmentToTest'),['fieldId','growingSeason','maximumOverlapFraction']].copy(); ov.fieldId=ov.fieldId.astype(str); ov.growingSeason=ov.growingSeason.astype(str)
    if ov.duplicated(['fieldId','growingSeason']).any() or not ov.maximumOverlapFraction.between(0,1).all(): raise ValueError('Invalid overlap metadata.')
    matrix,_=fieldMatrix(fields,minimumReferences=1,models=MODEL_ORDER)
    df=matrix.reset_index().merge(ov,on=['fieldId','growingSeason'],how='left',validate='one_to_one',indicator=True)
    coverage=df.groupby(['growingSeason','_merge'],observed=True).size().rename('fields').reset_index(); df=df[df._merge.eq('both')]
    rows=[]; differences=[]; plotRows=[]
    for season in SEASONS:
        g=df if season=='all' else df[df.growingSeason.eq(season)]
        for threshold in (.10,.50):
            groups=[g[g.maximumOverlapFraction.le(threshold)],g[g.maximumOverlapFraction.gt(threshold)]]
            for group,label in zip(groups,('low','high')):
                for model in MODEL_ORDER:
                    x=group[model]; rows.append(dict(growingSeason=season,threshold=threshold,overlapGroup=label,model=model,fields=len(x),meanRRMSE=x.mean(),medianRRMSE=x.median(),sdRRMSE=x.std(ddof=1)))
                for a,b in [('E2','E1'),('E4','E3'),('E4','E1')]:
                    plotRows.extend(dict(growingSeason=season,threshold=threshold,overlapGroup=label,contrast=f'{a} − {b}',differenceRRMSEpp=v) for v in group[a]-group[b])
            if all(len(x)>0 for x in groups):
                # Resample independently within overlap group, stratified by season.
                boots=[bootstrapMeans(x.set_index(['growingSeason','fieldId'])[list(MODEL_ORDER)],nResamples,seed+i) for i,x in enumerate(groups)]
                for j,model in enumerate(MODEL_ORDER):
                    lo,hi=np.percentile(boots[1][:,j]-boots[0][:,j],[2.5,97.5]); differences.append(dict(growingSeason=season,threshold=threshold,model=model,lowFields=len(groups[0]),highFields=len(groups[1]),differenceRRMSEpp=groups[1][model].mean()-groups[0][model].mean(),ciLower=lo,ciUpper=hi))
                for a,b in [('E2','E1'),('E4','E3'),('E4','E1')]:
                    j,k=MODEL_ORDER.index(a),MODEL_ORDER.index(b); diff=(boots[1][:,j]-boots[1][:,k])-(boots[0][:,j]-boots[0][:,k]); lo,hi=np.percentile(diff,[2.5,97.5]); differences.append(dict(growingSeason=season,threshold=threshold,model=f'{a} − {b}',lowFields=len(groups[0]),highFields=len(groups[1]),differenceRRMSEpp=(groups[1][a]-groups[1][b]).mean()-(groups[0][a]-groups[0][b]).mean(),ciLower=lo,ciUpper=hi))
    return pd.DataFrame(rows),pd.DataFrame(differences),pd.DataFrame(plotRows),coverage


def exportTable(table,directory,name,latex=True):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    table.to_csv(directory/f'{name}.csv',index=False)
    if latex:
        # Tabular fragment; manuscript controls captions, labels and placement.
        latexText=table.to_latex(index=False,escape=True,na_rep='--',float_format=lambda x:f'{x:.4f}')
        for rule in ('toprule','midrule','bottomrule'):
            latexText=latexText.replace('\\'+rule,'\\hline')
        (directory/f'{name}.tex').write_text(latexText,encoding='utf-8')


def verifyPartitionInventory(inventory,configuration):
    """Verify the same frozen field assignment as Notebook 2.5."""
    columns=['fieldId','growingSeason','partition','spatialGroupId']
    canonical=inventory[columns].copy(); canonical['fieldId']=canonical.fieldId.astype(str)
    canonical=canonical.sort_values('fieldId')
    digest=hashlib.sha256(canonical.to_csv(index=False,lineterminator='\n').encode()).hexdigest()
    if digest!=configuration['assignmentSha256']:
        raise ValueError('Field inventory differs from the frozen partition assignment.')

def _compatible_parent(module,digest,test,protocol):
    if digest==test["configurationSha256"]:return True
    from .analyticalReport import verifyLineage
    path=module/"analysisLineage.json"
    return (sha256File(path)==protocol.get("analysisLineageSha256")
            and verifyLineage(module,digest,test["configurationSha256"]))

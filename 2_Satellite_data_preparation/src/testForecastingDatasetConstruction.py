import json
import numpy as np
import pandas as pd
import pytest
from src.forecastingDatasetConstruction import (
    availableWeatherPredictors, selectedWeatherPredictors, selectedStaticDescriptors,
    defineCommonPopulation, fitFinalAuxiliary, validateFieldWindows, buildExperimentInput,
    verifyFieldMetadata, validateAuxiliary, experimentFeatures, fingerprintSourceFiles, loadForecastingSources,
)
from src.forecastingDatasetDiagnostics import summarizeModelingPopulation, describeExperimentDimensions
from src.forecastingDatasetExport import exportForecastingDataset, ForecastingDataset


def makeWindows():
    ids = [10,20]
    e = pd.DataFrame([(p,b) for p in ids for b in range(9)],columns=['pixelId','weeklyBin'])
    e['ndviCleaned'] = np.float32(.4)
    e.loc[0,'ndviCleaned'] = np.nan
    e['ndviInput'] = e.ndviCleaned.fillna(np.float32(.3))
    e['isReconstructed'] = e.ndviCleaned.isna()
    r = pd.DataFrame([(p,b) for p in ids for b in range(9,21)],columns=['pixelId','weeklyBin'])
    r['ndviObserved'] = np.float32(np.nan)
    r.loc[0,'ndviObserved'] = np.float32(.6)
    r.loc[1,'ndviObserved'] = np.float32(.02)
    r.loc[12,'ndviObserved'] = np.float32(.03)
    r['ndviCleaned'] = r.ndviObserved.where(r.ndviObserved.ge(.05))
    r['isReferenceTarget'] = r.ndviCleaned.notna()
    r['isReferenceTargetUnfiltered'] = r.ndviObserved.ge(0)
    r['wasPreviouslyInterpolated'] = False
    q = pd.DataFrame(dict(pixelId=[20,10,30],isForecastEligible=[True,True,False],
                          isSupervisedEligible=[False,True,False],numberOfObservedEncoderBins=[9,8,1],
                          numberOfObservedDecoderBins=[0,1,0],numberOfUnfilteredDecoderBins=[1,2,0]))
    return e,r,q


def makeSources():
    ids = ['a','b','c','d','e','f']
    seasons = [2019,2023,2023,2024,2025,2023]
    splits = ['train','train','validation','test','test','train']
    p = pd.DataFrame(dict(fieldId=ids,growingSeason=seasons,partition=splits))
    summary = p.assign(status='readable',numberEligible=2,numberSupervised=1,numberReconstructed=1)
    # f has no primary decoder target; still forecast eligible. b lacks static inputs.
    summary.loc[summary.fieldId.eq('f'),'numberSupervised'] = 0
    a = p.assign(weeklyWeatherStatus='readable',staticStatus='readable',E2AuxiliaryAvailable=True,E3AuxiliaryAvailable=True,E4AuxiliaryAvailable=True)
    a.loc[a.fieldId.eq('b'),['staticStatus','E2AuxiliaryAvailable','E4AuxiliaryAvailable']] = ['missingOrInvalid',False,False]
    w = p.loc[p.index.repeat(9)].reset_index(drop=True)
    w['weeklyBin'] = np.tile(np.arange(9),len(p))
    for i,c in enumerate(availableWeatherPredictors): w[c] = np.arange(len(w),dtype=float)+i+1
    s = p.assign(utmCrs='EPSG:32721',staticStatus=a.staticStatus)
    for i,c in enumerate(selectedStaticDescriptors): s[c] = np.arange(len(s),dtype=float)+i+1
    s.loc[s.fieldId.eq('b'),selectedStaticDescriptors] = np.nan
    return dict(partitions=p,summary=summary,availability=a,weather=w,static=s)


def testAlignmentAndDistinctMasks():
    e,r,q = makeWindows()
    a = validateFieldWindows(e.sample(frac=1,random_state=1),r.sample(frac=1,random_state=2),q,2,1,1)
    assert a['pixelId'].tolist()==[10,20]
    assert a['isSupervisedEligible'].tolist()==[True,False]
    assert a['targetMask'].sum()==1 and a['targetUnfilteredMask'].sum()==3
    assert np.isnan(a['target'][0,1]) and a['targetUnfiltered'][0,1]==np.float32(.02)
    assert a['isReconstructed'].sum()==1


@pytest.mark.parametrize('defect',['duplicate','changed','falseMask','supervised','wrongBin','infinite'])
def testRejectInvalidWindows(defect):
    e,r,q = makeWindows()
    if defect=='duplicate': e=pd.concat([e,e.iloc[:1]])
    elif defect=='changed': e.loc[1,'ndviInput']=.5
    elif defect=='falseMask': r.loc[1,'isReferenceTarget']=True
    elif defect=='supervised': q.loc[q.pixelId.eq(20),'isSupervisedEligible']=True
    elif defect=='wrongBin': r.loc[0,'weeklyBin']=8
    else: e.loc[0,'ndviInput']=np.inf
    with pytest.raises(ValueError): validateFieldWindows(e,r,q,2,1,1)


def testEmptyFieldWindows():
    e,r,q=makeWindows()
    q['isForecastEligible']=False
    q['isSupervisedEligible']=False
    result=validateFieldWindows(e.iloc[:0],r.iloc[:0],q,0,0,0)
    assert result['ndvi'].shape==(0,9) and result['target'].shape==(0,12)


def testCommonEligibilityAndNormalization():
    s=makeSources()
    validateAuxiliary(s['weather'],s['static'],s['availability'])
    f=defineCommonPopulation(s['summary'],s['availability'])
    assert f.commonForecastPixels.sum()==10 and f.commonSupervisedPixels.sum()==4
    assert f.E1ForecastPixels.sum()==12
    w,st,n=fitFinalAuxiliary(s,f)
    assert n['fitFieldIds']==['a']
    assert n['weather']['numberOfRows']==9 and n['static']['numberOfRows']==1
    assert 'photoperiodThermalProduct' not in w
    assert set(w.fieldId)=={'a','c','d','e','f'}
    assert abs(w.loc[w.fieldId.eq('a'),'meanTemperature'].mean())<1e-6
    # Alter test observations; training normalization parameters must not change.
    s['weather'].loc[s['weather'].partition.eq('test'),selectedWeatherPredictors]*=100
    _,_,n2=fitFinalAuxiliary(s,f)
    assert n==n2
    assert summarizeModelingPopulation(f).commonForecastPixels.sum()==10


def testMetadataMismatch():
    s=makeSources(); bad=s['summary'].copy(); bad.loc[0,'partition']='test'
    with pytest.raises(ValueError): verifyFieldMetadata(bad,s['partitions'],'summary',complete=True,unique=True)


@pytest.mark.parametrize('exp,nseq,nflat',[('E1',1,9),('E2',4,12),('E3',8,72),('E4',11,75)])
def testInputShapeAndOrder(exp,nseq,nflat):
    x=np.arange(18,dtype=np.float32).reshape(2,9)
    w=np.arange(63,dtype=np.float32).reshape(9,7)
    s=np.array([100,200,300],dtype=np.float32)
    a=buildExperimentInput(x,w,s,exp)
    b=buildExperimentInput(x,w,s,exp,'flat')
    assert a.shape==(2,9,nseq) and b.shape==(2,nflat)
    np.testing.assert_array_equal(a[:,:,0],x)
    np.testing.assert_array_equal(b[:,:9],x)
    if exp in ('E2','E4'): np.testing.assert_array_equal(a[0,0,1:4],s)
    if exp in ('E3','E4'): np.testing.assert_array_equal(a[0,:,-7:],w)
    assert describeExperimentDimensions().set_index('experiment').loc[exp,'flatFeatures']==nflat


def testExportAndBatchLoader(tmp_path,monkeypatch):
    # Real NPZ/CSV/JSON I/O. Parquet I/O is exercised using a test-only shim when pyarrow is unavailable.
    import importlib.util
    if importlib.util.find_spec('pyarrow') is None and importlib.util.find_spec('fastparquet') is None:
        monkeypatch.setattr(pd.DataFrame,'to_parquet',lambda self,path,**kw:self.to_pickle(path))
        monkeypatch.setattr(pd,'read_parquet',lambda path,**kw:pd.read_pickle(path))
    s=makeSources()
    s['summary'].loc[s['summary'].fieldId.eq('f'),'numberSupervised']=1
    f=defineCommonPopulation(s['summary'],s['availability'])
    w,st,n=fitFinalAuxiliary(s,f)
    root=tmp_path/'ndvi'; root.mkdir()
    manifest={'selectedMethod':'M3','cleaningConfiguration':{'cropDomainMode':'retrospective'}}
    (root/'gapFillingConfiguration.json').write_text(json.dumps(manifest))
    s.update(reconstructionDirectory=root,partitionManifest={'assignmentSha256':'digest','configuration':{'testSeasons':[2024,2025]}},ndviManifest=manifest,auxiliaryManifest={})
    # Upstream fingerprints are mandatory in the production exporter.
    sourcePaths={'gapFillingConfiguration':root/'gapFillingConfiguration.json'}
    for key in ['auxiliaryConfiguration','partitionConfiguration']:
        sourcePaths[key]=root/f'{key}.json'
        sourcePaths[key].write_text('{}')
    s.update(sourcePaths=sourcePaths,sourceFileSha256=fingerprintSourceFiles(sourcePaths))
    for d in ['encoderNdvi','referenceNdvi','trajectoryEligibility']: (root/d).mkdir()
    for row in f.itertuples():
        e,r,q=makeWindows()
        e.to_parquet(root/'encoderNdvi'/f'{row.fieldId}_encoderNdvi.parquet')
        r.to_parquet(root/'referenceNdvi'/f'{row.fieldId}_referenceNdvi.parquet')
        q.to_parquet(root/'trajectoryEligibility'/f'{row.fieldId}_eligibility.parquet')
    dest=tmp_path/'export'
    idx=exportForecastingDataset(s,f,w,st,n,summarizeModelingPopulation(f),{},dest,False)
    assert len(idx)==5
    ds=ForecastingDataset(dest)
    assert ds.fields('test',2025)==['e']
    b=list(ds.iterFieldBatches('e','E4',batchSize=1))
    assert len(b)==1 and b[0]['X'].shape==(1,9,11) and b[0]['pixelId'].tolist()==[10]
    assert len(list(ds.iterFieldBatches('e','E1',batchSize=1,supervisedOnly=False)))==2
    with pytest.raises(FileExistsError): exportForecastingDataset(s,f,w,st,n,summarizeModelingPopulation(f),{},dest,False)
    # Failure must not publish a partial directory.
    (root/'referenceNdvi'/'a_referenceNdvi.parquet').unlink()
    with pytest.raises(FileNotFoundError): exportForecastingDataset(s,f,w,st,n,summarizeModelingPopulation(f),{},tmp_path/'broken',False)
    assert not (tmp_path/'broken').exists()


@pytest.mark.parametrize('selectedMethod',['M1','M3','M5','M6'])
def testLoadSixSeasonManifest(tmp_path,monkeypatch,selectedMethod):
    # Exercise the real source loader, including assignment and source hashes.
    import importlib.util
    from src.dataSplitting import assignmentDigest
    if importlib.util.find_spec('pyarrow') is None and importlib.util.find_spec('fastparquet') is None:
        monkeypatch.setattr(pd.DataFrame,'to_parquet',lambda self,path,**kw:self.to_pickle(path))
        monkeypatch.setattr(pd,'read_parquet',lambda path,**kw:pd.read_pickle(path))
    dev=[2019,2020,2021,2022,2023,2026]
    years=dev+[2026,2024,2025]
    p=pd.DataFrame(dict(fieldId=[f'f{i}' for i in range(len(years))],growingSeason=years,
        partition=['train']*6+['validation','test','test'],spatialGroupId=[f'g{i}' for i in range(7)]+[None,None],
        sowingDate=[f'{y}-06-01' for y in years],source='synthetic'))
    digest=assignmentDigest(p)
    root=tmp_path/'partitions'; ndvi=tmp_path/'ndvi'; aux=tmp_path/'aux'
    for folder in (root,ndvi,aux): folder.mkdir()
    p.to_parquet(root/'fieldPartitions.parquet')
    def save(path,obj): path.write_text(json.dumps(obj))
    save(root/'partitionConfiguration.json',dict(numberOfFields=len(p),assignmentSha256=digest,
        configuration=dict(developmentSeasons=dev,testSeasons=[2024,2025])))
    manifest=dict(protocolVersion=1,assignmentSha256=digest,selectedMethod=selectedMethod,
        experimentConfiguration=dict(reconstructionBounds='empiricalBinMinMax'),
        cleaningConfiguration=dict(cropDomainMode='retrospective'),encoderBins=list(range(9)),
        decoderBins=list(range(9,21)),decoderReconstructed=False,fitSeasons=dev,fitFieldIds=p.loc[p.partition.eq('train'),'fieldId'].tolist())
    save(ndvi/'gapFillingConfiguration.json',manifest)
    p.assign(status='readable').to_csv(ndvi/'reconstructionSummary.csv',index=False)
    save(aux/'auxiliaryNormalization.json',dict(assignmentSha256=digest,encoderBins=list(range(9)),stage='preliminary',finalModelInputs=False))
    a=p.assign(weeklyWeatherStatus='readable',staticStatus='readable',E2AuxiliaryAvailable=True,E3AuxiliaryAvailable=True,E4AuxiliaryAvailable=True)
    a.to_parquet(aux/'auxiliaryAvailability.parquet')
    w=p.loc[p.index.repeat(9)].reset_index(drop=True); w['weeklyBin']=np.tile(np.arange(9),len(p))
    for name in availableWeatherPredictors: w[name]=1.
    w.to_parquet(aux/'weeklyWeatherRaw.parquet')
    st=p.assign(staticStatus='readable',utmCrs='EPSG:32721')
    for name in selectedStaticDescriptors: st[name]=1.
    st.to_parquet(aux/'staticInputsRaw.parquet')
    loaded=loadForecastingSources(root,ndvi,aux)
    assert loaded['ndviManifest']['selectedMethod']==selectedMethod
    assert set(loaded['ndviManifest']['fitSeasons'])==set(dev)
    save(ndvi/'gapFillingConfiguration.json',{**manifest,'selectedMethod':'M7'})
    with pytest.raises(ValueError,match='Invalid definitive'): loadForecastingSources(root,ndvi,aux)
    save(ndvi/'gapFillingConfiguration.json',{**manifest,'fitSeasons':dev[:-1]})
    with pytest.raises(ValueError,match='Unexpected NDVI fitting seasons'): loadForecastingSources(root,ndvi,aux)

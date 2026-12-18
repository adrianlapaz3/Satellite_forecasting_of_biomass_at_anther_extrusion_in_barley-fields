"""Real LightGBM synthetic tests for development selection and Test evaluation."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

moduleDirectory=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(moduleDirectory.parent))
b=importlib.import_module(f'{moduleDirectory.name}.src.lightgbmBenchmark')
p=importlib.import_module(f'{moduleDirectory.name}.src.prepareData')


def fixture(root):
    rng=np.random.default_rng(12); compact=root/'compact'; sampling=root/'sampling'; sampling.mkdir(); compact.mkdir()
    files={}; counts={}; indexHashes={}
    for partition in ('train','validation','test'):
        folder=compact/partition; folder.mkdir(); seasons=b.TRAIN_SEASONS if partition=='train' else (b.VALIDATION_SEASONS if partition=='validation' else (2024,2025))
        n=len(seasons)*20; field=np.repeat(np.arange(len(seasons)),20).astype(np.int32)
        x=rng.uniform(.15,.8,(n,9)).astype(np.float32); joint=x+.02
        target=np.clip(x[:,-1:]+np.arange(12)[None,:]*.01+rng.normal(0,.02,(n,12)),0,1).astype(np.float32)
        y=target.copy(); y[::5,2]=np.nan; y[-1]=np.nan; u=y.copy(); u[-1,0]=target[-1,0]
        a=dict(ndviEncoder=x,encoderObserved=x.copy(),targetObserved=y,targetObservedMask=np.isfinite(y),targetUnfiltered=u,targetUnfilteredMask=np.isfinite(u),isSupervisedEligible=np.isfinite(y).any(axis=1),fieldIndex=field,pixelId=np.tile(np.arange(20,dtype=np.int64),len(seasons)),weather=rng.normal(size=(len(seasons),9,7)).astype(np.float32),static=rng.normal(size=(len(seasons),3)).astype(np.float32))
        if partition!='test':
            target[-1]=np.nan; joint[-1]=np.nan
            a.update(ndviEncoderJoint=joint,targetReconstructed=target,targetReconstructedMask=~np.isfinite(y)&np.isfinite(target),encoderJointMask=np.zeros_like(x,dtype=bool),encoderCrossBoundaryMask=np.zeros_like(x,dtype=bool))
        for name,array in a.items():np.save(folder/f'{name}.npy',array)
        files[partition]=[f'{name}.npy' for name in a]; counts[partition]=n
        pd.DataFrame([dict(fieldId=f'{partition}{i}',fieldIndex=i,growingSeason=s,partition=partition,startRow=i*20,endRow=(i+1)*20,numberForecastPixels=20,numberSupervisedPixels=20-int(i==len(seasons)-1)) for i,s in enumerate(seasons)]).to_csv(folder/'fieldMetadata.csv',index=False)
        if partition!='test':
            full=np.flatnonzero(a['isSupervisedEligible'])
            for subset,rows in [('full',full),('optimization',full[::2])]:
                name=f'{partition}_{subset}Rows.npy'; np.save(sampling/name,rows); indexHashes[name]=p.sha256File(sampling/name)
    (compact/'datasetConfiguration.json').write_text(json.dumps(dict(encoderBins=list(range(9)),decoderBins=list(range(9,21)),testReconstruction=False,arrayFiles=files,partitionCounts=counts)))
    (sampling/'samplingConfiguration.json').write_text(json.dumps(dict(compactConfigurationSha256=p.sha256File(compact/'datasetConfiguration.json'),indexSha256=indexHashes)))
    return compact,sampling


class BenchmarkTests(unittest.TestCase):
    def testFeatureOrder(self):
        with tempfile.TemporaryDirectory() as d:
            compact,sampling=fixture(Path(d)); indices,_=b.loadIndices(compact,sampling)
            for partition in ('train','validation'):
                data=p.CompactDataset(compact,partition); rows=indices[partition,'optimization']; a=data.arrays
                for e,size in [('E1',9),('E2',12),('E3',72),('E4',75)]:
                    x,y,m=b.buildMatrix(data,rows,e,7); self.assertEqual(x.shape,(len(rows),size)); self.assertEqual(len(b.featureNames(e)),size)
                    np.testing.assert_array_equal(x[:,:9],a['ndviEncoderJoint' if partition=='train' else 'ndviEncoder'][rows])
                    if e in ('E2','E4'):np.testing.assert_array_equal(x[:,9:12],a['static'][a['fieldIndex'][rows]])
                    if e in ('E3','E4'):np.testing.assert_array_equal(x[:,-63:],a['weather'][a['fieldIndex'][rows]].reshape(len(rows),63))
                    if partition=='train':self.assertTrue(np.isfinite(y).all()); self.assertIsNone(m)
                    else:np.testing.assert_array_equal(m,np.isfinite(y))
    def testCompleteWorkflow(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); compact,sampling=fixture(root); out=root/'out'
            (compact/'test').rename(compact/'unavailable')
            indices,_=b.loadIndices(compact,sampling)
            settings=dict(candidates=[{'num_leaves':3},{'num_leaves':7}],baseParameters=dict(objective='regression',metric='rmse',learning_rate=.1,min_data_in_leaf=2,verbosity=-1,num_threads=1,force_col_wise=True,seed=42),maximumRounds=5,earlyStoppingRounds=2,inferenceBatchSize=17)
            protocol=b.freezeDevelopment(compact,sampling,out,settings,{'test':'synthetic'})
            train=p.CompactDataset(compact,'train'); val=p.CompactDataset(compact,'validation')
            for e in b.EXPERIMENTS:
                result=b.trainExperiment(train,val,indices,e,out,protocol)
                self.assertEqual(result,b.trainExperiment(train,val,indices,e,out,protocol))
                self.assertEqual(len(b.loadBoosters(out/'trained'/e,e)),12)
            (compact/'unavailable').rename(compact/'test')
            test=p.CompactDataset(compact,'test',loadDiagnostics=True); tp=b.bindTestProtocol(test,out,protocol)
            for e in b.EXPERIMENTS:
                result=b.evaluateExperiment(test,out,protocol,tp,e); dest=out/'evaluated'/f'LightGBM_{e}'
                pred=np.load(dest/'predictions.npy'); self.assertEqual(pred.shape,(test.size,12)); self.assertTrue(np.isfinite(pred).all())
                m=pd.read_csv(dest/'aggregateMetrics.csv'); self.assertEqual(m.loc[(m.referenceSet=='primary')&(m.growingSeason=='all'),'count'].item(),int(test.arrays['targetObservedMask'].sum()))
                self.assertEqual(result,b.evaluateExperiment(test,out,protocol,tp,e))
            with self.assertRaises(ValueError): b.freezeDevelopment(compact,sampling,out,settings,{'test':'changed'})
            f=out/'trained'/'E1'/'bin_09.txt'; f.write_text(f.read_text()+'\n')
            with self.assertRaises(ValueError):b.readTrained(out/'trained'/'E1',protocol,'E1')

if __name__=='__main__':unittest.main()

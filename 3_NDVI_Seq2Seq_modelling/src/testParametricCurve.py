"""Synthetic tests for population fit, constrained adaptation and frozen evaluation."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy.optimize import minimize

moduleDirectory=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(moduleDirectory.parent))
parametric=importlib.import_module(f'{moduleDirectory.name}.src.parametricCurve')
prepare=importlib.import_module(f'{moduleDirectory.name}.src.prepareData')

POPULATION={'basal':.12,'amplitude':.8,'shape':{'riseMidpoint':4.,'declineMidpoint':18.,'riseScale':1.6,'declineScale':1.8}}


def buildFixture(root):
    rng=np.random.default_rng(4)
    curve=POPULATION['basal']+POPULATION['amplitude']*parametric.growthShape(np.arange(21),POPULATION['shape'])
    for partition in ('train','validation'):
        folder=root/partition; folder.mkdir()
        n=18; x=np.broadcast_to(curve,(n,21)).copy()+rng.normal(0,.01,(n,21)); x=x.astype(np.float32)
        observed=x[:,:9].copy(); observed[0,2]=np.nan
        y=x[:,9:].copy(); y[0,3]=np.nan; y[-1,:]=np.nan
        arrays=dict(encoderObserved=observed,ndviEncoder=x[:,:9],targetObserved=y,targetObservedMask=np.isfinite(y),isSupervisedEligible=np.isfinite(y).any(axis=1))
        for name,a in arrays.items(): np.save(folder/f'{name}.npy',a)
        pd.DataFrame([dict(fieldId=f'{partition}{i}',growingSeason=s,partition=partition,numberForecastPixels=3,numberSupervisedPixels=3-int(i==5)) for i,s in enumerate((*parametric.TRAIN_SEASONS, parametric.TRAIN_SEASONS[-1]) if partition=="train" else parametric.VALIDATION_SEASONS*6)]).to_csv(folder/'fieldMetadata.csv',index=False)
    test=root/'test'; test.mkdir()
    x=np.tile(curve[:9],(5,1)).astype(np.float32); y=np.full((5,12),np.nan,np.float32); y[[0,1,3,4],0]=[.3,.4,.5,.6]; y[0,1]=.4
    u=y.copy(); u[2,1]=.5
    arrays=dict(ndviEncoder=x,encoderObserved=x,isReconstructed=np.zeros_like(x,dtype=bool),targetObserved=y,targetObservedMask=np.isfinite(y),targetUnfiltered=u,targetUnfilteredMask=np.isfinite(u),isSupervisedEligible=np.isfinite(y).any(axis=1),pixelId=np.array([10,11,12,10,11],np.int64),fieldIndex=np.array([0,0,0,1,1],np.int32),weather=np.zeros((2,9,7),np.float32),static=np.zeros((2,3),np.float32))
    for name,a in arrays.items(): np.save(test/f'{name}.npy',a)
    pd.DataFrame([dict(fieldId='f1',fieldIndex=0,growingSeason=2024,partition='test',startRow=0,endRow=3,numberForecastPixels=3,numberSupervisedPixels=2),dict(fieldId='f2',fieldIndex=1,growingSeason=2025,partition='test',startRow=3,endRow=5,numberForecastPixels=2,numberSupervisedPixels=2)]).to_csv(test/'fieldMetadata.csv',index=False)
    (root/'datasetConfiguration.json').write_text(json.dumps(dict(encoderBins=list(range(9)),decoderBins=list(range(9,21)),testReconstruction=False,arrayFiles={'test':[f'{name}.npy' for name in arrays]})))


class ParametricTests(unittest.TestCase):
    def testPopulationFit(self):
        t=np.arange(21); y=POPULATION['basal']+POPULATION['amplitude']*parametric.growthShape(t,POPULATION['shape'])
        fit=parametric.fitPopulationCurve(pd.DataFrame({'weeklyBin':t,'count':np.ones(21),'meanNdvi':y}))
        pred=fit['basal']+fit['amplitude']*parametric.growthShape(t,fit['shape'])
        np.testing.assert_allclose(pred,y,atol=1e-6)
    def testConstrainedAdaptation(self):
        rng=np.random.default_rng(1); x=np.vstack([rng.uniform(0,1,(12,9)),np.zeros((1,9)),np.ones((1,9))])
        g=parametric.growthShape(np.arange(9),POPULATION['shape'])
        for c in parametric.CANDIDATES:
            b,a=parametric.adaptParameters(x,POPULATION,c)
            for i,row in enumerate(x):
                def objective(p): return np.mean((row-p[0]-p[1]*g)**2)+c['penalty']*((p[0]-.12)**2+(p[1]-.8)**2)
                constraints=[{'type':'ineq','fun':lambda p:1-p.sum()}]
                if c['mode']=='amplitude': constraints.append({'type':'eq','fun':lambda p:p[0]-.12})
                solution=minimize(objective,[.12,.8],method='SLSQP',bounds=[(0,1),(0,1)],constraints=constraints,options={'ftol':1e-12,'maxiter':1000})
                self.assertTrue(solution.success)
                self.assertAlmostEqual(objective([b[i],a[i]]),solution.fun,places=9)
            self.assertTrue(np.all((b>=0)&(a>=0)&(b+a<=1+1e-12)))
            p=parametric.forecastParametric(x,POPULATION,c); self.assertEqual(p.shape,(len(x),12)); self.assertTrue(((p>=0)&(p<=1)).all())
    def testDevelopmentAndTest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); buildFixture(root); out=root/'output'
            (root/'test').rename(root/'unavailable')
            profile=parametric.observedTrainProfile(root,5)
            self.assertEqual(profile['count'].tolist(),[17,17,16]+[17]*9+[16]+[17]*8)
            population=parametric.fitPopulationCurve(profile)
            table,selected=parametric.selectAdaptation(root,population,5)
            self.assertEqual(len(table),6); self.assertEqual(table['count'].unique().tolist(),[203]); self.assertEqual(selected,dict(table.loc[table.RRMSE.idxmin(),['mode','penalty']]))
            protocol=parametric.freezeParametricProtocol(root,out,profile,population,table,selected,{'test':'synthetic'},2)
            (root/'unavailable').rename(root/'test')
            data=prepare.CompactDataset(root,'test',loadDiagnostics=True)
            testProtocol=parametric.bindTestProtocol(data,out,protocol)
            result=parametric.evaluateParametric(data,out,protocol,testProtocol)
            p=np.load(out/parametric.MODEL_NAME/'predictions.npy'); self.assertEqual(p.shape,(5,12)); self.assertTrue(np.isfinite(p).all())
            summary=pd.read_csv(out/parametric.MODEL_NAME/'aggregateMetrics.csv')
            self.assertEqual(summary.loc[(summary.referenceSet=='primary')&(summary.growingSeason=='all'),'count'].item(),5)
            self.assertEqual(summary.loc[(summary.referenceSet=='complementary')&(summary.growingSeason=='all'),'count'].item(),6)
            self.assertEqual(result,parametric.evaluateParametric(data,out,protocol,testProtocol))
            with self.assertRaises(ValueError): parametric.freezeParametricProtocol(root,out,profile,population,table,selected,{'test':'changed'},2)

if __name__=='__main__': unittest.main()

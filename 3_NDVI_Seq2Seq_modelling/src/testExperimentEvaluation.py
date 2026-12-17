"""Synthetic, TensorFlow-free tests for Test alignment and metric calculation."""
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
metrics=importlib.import_module(f'{moduleDirectory.name}.src.metrics')
evaluation=importlib.import_module(f'{moduleDirectory.name}.src.experimentEvaluation')
prepare=importlib.import_module(f'{moduleDirectory.name}.src.prepareData')


class EvaluationTests(unittest.TestCase):
    def testMetricDefinitions(self):
        y=np.array([.2,.4,.6,.8,np.nan]); p=np.array([.3,.3,.7,.7,100.]); mask=np.isfinite(y)
        s=metrics.referenceStatistics(y,p,mask); m=metrics.metricsFromStatistics(s)
        self.assertEqual(m['count'],4)
        self.assertAlmostEqual(m['RMSE'],.1)
        self.assertAlmostEqual(m['RRMSE'],20.)
        self.assertAlmostEqual(m['R2'],.8)
        self.assertAlmostEqual(m['MBE'],0.)
        self.assertAlmostEqual(m['PBIAS'],0.)
        self.assertAlmostEqual(m['KGE'],1-np.sqrt((np.corrcoef(y[:4],p[:4])[0,1]-1)**2+(np.std(p[:4])/np.std(y[:4])-1)**2))
        np.testing.assert_allclose(s,metrics.referenceStatistics(y[:2],p[:2],mask[:2])+metrics.referenceStatistics(y[2:],p[2:],mask[2:]))
        with self.assertRaises(ValueError): metrics.referenceStatistics(y,np.full(5,np.nan),mask)

    def testUndefinedMetrics(self):
        y=np.array([[np.nan,np.nan],[.4,.4],[0.,0.],[.2,.5]])
        p=np.array([[0.,0.],[.3,.3],[0.,0.],[.2,.5]])
        m=metrics.metricsFromStatistics(metrics.referenceStatistics(y,p,np.isfinite(y),axis=1))
        self.assertEqual(m['count'][0],0)
        self.assertTrue(np.isnan(m['RMSE'][0]))
        self.assertTrue(np.isnan(m['R2'][:3]).all())
        self.assertTrue(np.isnan(m['KGE'][:3]).all())
        self.assertEqual(m['SMAPE'][2],0.)
        self.assertTrue(np.isnan(m['RRMSE'][2]))
        self.assertAlmostEqual(m['KGE'][3],1.)

    def testForecastAlignmentAndReferenceSets(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); folder=root/'test'; folder.mkdir()
            x=np.broadcast_to(np.array([.2,.3,.4,.5,.6],np.float32)[:,None],(5,9)).copy()
            y=np.full((5,12),np.nan,np.float32); y[[0,1,3,4],0]=[.3,.4,.5,.6]; y[0,1]=.4
            u=y.copy(); u[2,1]=.5
            arrays=dict(ndviEncoder=x,encoderObserved=x,isReconstructed=np.zeros_like(x,dtype=bool),
                targetObserved=y,targetObservedMask=np.isfinite(y),targetUnfiltered=u,targetUnfilteredMask=np.isfinite(u),
                isSupervisedEligible=np.isfinite(y).any(axis=1),pixelId=np.array([10,11,12,10,11],np.int64),
                fieldIndex=np.array([0,0,0,1,1],np.int32),weather=np.zeros((2,9,7),np.float32),static=np.zeros((2,3),np.float32))
            for name,a in arrays.items(): np.save(folder/f'{name}.npy',a)
            pd.DataFrame([dict(fieldId='f1',fieldIndex=0,growingSeason=2024,partition='test',startRow=0,endRow=3,numberForecastPixels=3,numberSupervisedPixels=2),
                          dict(fieldId='f2',fieldIndex=1,growingSeason=2025,partition='test',startRow=3,endRow=5,numberForecastPixels=2,numberSupervisedPixels=2)]).to_csv(folder/'fieldMetadata.csv',index=False)
            (root/'datasetConfiguration.json').write_text(json.dumps(dict(testReconstruction=False,arrayFiles={'test':[f'{name}.npy' for name in arrays]})))
            data=prepare.CompactDataset(root,'test',loadDiagnostics=True)
            evaluation.auditTestDataset(data)
            dest=root/'output'; dest.mkdir()
            def forecast(inputs): return np.repeat(inputs[:,-1,0:1]+.1,12,axis=1)
            evaluation.writeForecasts(data,'E1',forecast,dest/'predictions.npy',2)
            p=np.load(dest/'predictions.npy')
            np.testing.assert_allclose(p[:,0],x[:,-1]+.1)
            self.assertEqual(p.shape,(5,12))
            evaluation.summarizeForecasts(data,dest/'predictions.npy',dest,True)
            summary=pd.read_csv(dest/'aggregateMetrics.csv')
            main=summary[(summary.referenceSet=='primary')&(summary.growingSeason=='all')].iloc[0]
            comp=summary[(summary.referenceSet=='complementary')&(summary.growingSeason=='all')].iloc[0]
            self.assertEqual(main['count'],5);self.assertEqual(comp['count'],6)
            self.assertAlmostEqual(main['RMSE'],float(np.sqrt(np.mean((p[np.isfinite(y)]-y[np.isfinite(y)])**2))),places=7)
            px=np.load(dest/'pixelMetrics.npy'); self.assertEqual(px[2,0],0)
            self.assertTrue(np.isnan(px[2,metrics.METRIC_NAMES.index('RMSE')]))
            self.assertEqual(len(pd.read_csv(dest/'fieldHorizonMetrics.csv')),48)
            self.assertEqual(len(pd.read_csv(dest/'horizonMetrics.csv')),72)


if __name__=='__main__': unittest.main()

"""Synthetic tests for Train climatology, reference forecasts, and Test exports."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

moduleDirectory = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(moduleDirectory.parent))
reference = importlib.import_module(f'{moduleDirectory.name}.src.referenceModels')
prepare = importlib.import_module(f'{moduleDirectory.name}.src.prepareData')


def buildFixture(root):
    train = root/'train'; train.mkdir()
    e = np.full((6,9),.4,np.float32); e[1,8]=np.nan; e[2,8]=.8; e[5,8]=1
    y = np.full((6,12),.7,np.float32); y[1,0]=np.nan; y[5,:]=np.nan
    for name, a in dict(encoderObserved=e,targetObserved=y,targetObservedMask=np.isfinite(y),isSupervisedEligible=np.isfinite(y).any(axis=1)).items():
        np.save(train/f'{name}.npy',a)
    pd.DataFrame([dict(fieldId=f'f{i}',growingSeason=s,partition='train',numberForecastPixels=1,numberSupervisedPixels=int(i<5)) for i,s in enumerate((*reference.TRAIN_SEASONS, reference.TRAIN_SEASONS[-1]))]).to_csv(train/'fieldMetadata.csv',index=False)
    test=root/'test'; test.mkdir()
    x=np.broadcast_to(np.array([.2,.3,.4,.5,.6],np.float32)[:,None],(5,9)).copy()
    y=np.full((5,12),np.nan,np.float32); y[[0,1,3,4],0]=[.3,.4,.5,.6]; y[0,1]=.4
    u=y.copy(); u[2,1]=.5
    arrays=dict(ndviEncoder=x,encoderObserved=x,isReconstructed=np.zeros_like(x,dtype=bool),targetObserved=y,targetObservedMask=np.isfinite(y),targetUnfiltered=u,targetUnfilteredMask=np.isfinite(u),isSupervisedEligible=np.isfinite(y).any(axis=1),pixelId=np.array([10,11,12,10,11],np.int64),fieldIndex=np.array([0,0,0,1,1],np.int32),weather=np.zeros((2,9,7),np.float32),static=np.zeros((2,3),np.float32))
    for name,a in arrays.items(): np.save(test/f'{name}.npy',a)
    pd.DataFrame([dict(fieldId='f1',fieldIndex=0,growingSeason=2024,partition='test',startRow=0,endRow=3,numberForecastPixels=3,numberSupervisedPixels=2),dict(fieldId='f2',fieldIndex=1,growingSeason=2025,partition='test',startRow=3,endRow=5,numberForecastPixels=2,numberSupervisedPixels=2)]).to_csv(test/'fieldMetadata.csv',index=False)
    (root/'datasetConfiguration.json').write_text(json.dumps(dict(encoderBins=list(range(9)),decoderBins=list(range(9,21)),testReconstruction=False,arrayFiles={'test':[f'{name}.npy' for name in arrays]})))


class ReferenceTests(unittest.TestCase):
    def testObservedTrainClimatology(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); buildFixture(root)
            c=reference.fitClimatology(root,2)
            self.assertEqual(c.weeklyBin.tolist(),list(range(8,21)))
            self.assertEqual(c['count'].tolist(),[4,4]+[5]*11)
            self.assertAlmostEqual(c.meanNdvi.iloc[0],.5)
            np.testing.assert_allclose(c.meanNdvi.iloc[1:],.7)
            # No Test or Validation access is necessary for fitting.
            (root/'test').rename(root/'unavailable')
            pd.testing.assert_frame_equal(c,reference.fitClimatology(root,3))
    def testForecastFormulas(self):
        x=np.tile(np.array([[.2],[.9]],np.float32),(1,9)); c=np.r_[.4,np.linspace(.5,.9,12)]
        np.testing.assert_allclose(reference.forecastReference('Persistence',x,c),np.tile(x[:,-1:],(1,12)))
        np.testing.assert_allclose(reference.forecastReference('Climatological_mean',x,c),np.tile(c[1:],(2,1)))
        p=reference.forecastReference('Anchored_climatology',x,c)
        np.testing.assert_allclose(p,x[:,-1:]+c[1:]-c[0],atol=1e-7)
        self.assertGreater(p[1,-1],1)
    def testCommonEvaluationAndReuse(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); buildFixture(root); out=root/'output'
            c=reference.fitClimatology(root)
            protocol=reference.freezeReferenceProtocol(root,out,c,{'test':'synthetic'},2)
            data=prepare.CompactDataset(root,'test',loadDiagnostics=True)
            testProtocol=reference.bindTestProtocol(data,out,protocol)
            for name in reference.REFERENCE_MODELS:
                result=reference.evaluateReference(data,out,protocol,testProtocol,name)
                p=np.load(out/name/'predictions.npy')
                self.assertEqual(p.shape,(5,12)); self.assertTrue(np.isfinite(p).all())
                summary=pd.read_csv(out/name/'aggregateMetrics.csv')
                self.assertEqual(summary.loc[(summary.referenceSet=='primary')&(summary.growingSeason=='all'),'count'].item(),5)
                self.assertEqual(summary.loc[(summary.referenceSet=='complementary')&(summary.growingSeason=='all'),'count'].item(),6)
                self.assertEqual(result,reference.evaluateReference(data,out,protocol,testProtocol,name))
            with self.assertRaises(ValueError): reference.freezeReferenceProtocol(root,out,c,{'test':'changed'},2)
            path=out/'Persistence'/'predictions.npy'
            with path.open('ab') as stream: stream.write(b'changed')
            with self.assertRaises(ValueError): reference.evaluateReference(data,out,protocol,testProtocol,'Persistence')

if __name__=='__main__': unittest.main()

import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.gapFilling import methodNames,patternMask
from src.gapFillingEvaluation import (generateArtificialMissingMasks,stableRng,evaluateField,calculateGapFillingMetrics,buildLeaveOneYearOutFolds,fitFoldReconstruction,evaluateGapFillingMethods)

class EvaluationTests(unittest.TestCase):
    def testMaskCompatibility(self):
        x=np.tile(np.linspace(.1,.8,9),(5,1)); x[0,0]=np.nan; x[1,8]=np.nan
        counts=np.zeros(512,dtype=int); counts[[1,3,256,384,511]]=10
        rows,codes,unsupported=generateArtificialMissingMasks(x,counts,stableRng(42,'a'),5)
        a,b,c=generateArtificialMissingMasks(x,counts,stableRng(42,'a'),5)
        np.testing.assert_array_equal(rows,a); np.testing.assert_array_equal(codes,b); self.assertEqual(unsupported,c)
        for row,code in zip(rows,codes):
            mask=patternMask(code); self.assertTrue(mask[~np.isfinite(x[row])].all()); self.assertTrue((mask&np.isfinite(x[row])).any()); self.assertGreaterEqual((~mask).sum(),2)
    def testNoCompatiblePattern(self):
        x=np.full((1,9),.3); x[0,0]=np.nan; counts=np.zeros(512,dtype=int); counts[256]=1
        rows,codes,unsupported=generateArtificialMissingMasks(x,counts,stableRng(42),2)
        self.assertEqual(len(rows),0); self.assertEqual(unsupported,1)
    def testPairingAndNaturalGaps(self):
        x=np.tile(np.linspace(.1,.8,9),(10,1)); x[:,0]=np.nan
        counts=np.zeros(512,dtype=int); counts[3]=10
        clim={'pooled':np.linspace(.1,.8,9),'monthly':{6:np.linspace(.1,.8,9)}}
        result,draws,unsupported=evaluateField(x,6,clim,counts,stableRng(1),2)
        self.assertEqual(draws,20); self.assertEqual(unsupported,0); self.assertEqual(set(result.weeklyBin),{1}); self.assertEqual(set(result.population),{'primary'}); self.assertTrue(result.groupby('method').numberOfTargets.sum().eq(20).all())
    def testWeightedRootMeanSquare(self):
        records=[]; patterns=[]
        for year in range(2019,2024):
            for code,n in [(1,1),(3,1)]:
                patterns.append(dict(growingSeason=year,missingPatternCode=code,numberOfMissingBins=code.bit_count(),numberOfPixels=n))
                for method in methodNames:
                    for field in ('a','b'):
                        error=.1 if code==1 else .3
                        records.append(dict(growingSeason=year,method=method,population='primary',missingPatternCode=code,fieldId=field,numberOfTargets=10,sumSquaredError=10*error**2,sumAbsoluteError=10*error,sumError=0,sumReference=5))
        metric,support=calculateGapFillingMetrics(pd.DataFrame(records),pd.DataFrame(patterns))
        np.testing.assert_allclose(metric.RMSE,np.sqrt((.1**2+2*.3**2)/3)); np.testing.assert_allclose(metric.RRMSE,200*metric.RMSE)
    def testFoldIsolation(self):
        inventory=pd.DataFrame(dict(growingSeason=[*range(2019,2026),2020],partition=['train']*5+['test']*2+['validation'],fieldId=list('abcdefgh'),status='readable'))
        for year,fit,held in buildLeaveOneYearOutFolds(inventory):
            self.assertEqual(set(fit.growingSeason),set(range(2019,2024))-{year}); self.assertEqual(set(held.growingSeason),{year}); self.assertTrue(fit.partition.eq('train').all())
    def testFullFiveFoldSynthetic(self):
        self.checkSyntheticFolds(list(range(2019,2024)))

    def testFullSixFoldSynthetic(self):
        self.checkSyntheticFolds([2019,2020,2021,2022,2023,2026])

    def checkSyntheticFolds(self,seasons):
        rows=[]
        for year in seasons:
            for i in range(2): rows.append(dict(fieldId=f'{year}-{i}',partition='train',growingSeason=year,sowingMonth=6,status='readable'))
        rows.append(dict(fieldId='test',partition='test',growingSeason=2025,sowingMonth=6,status='readable'))
        inventory=pd.DataFrame(rows)
        x=np.tile(np.linspace(.2,.75,9),(30,1)); x[10:20,0]=np.nan; x[20:,8]=np.nan
        calls=[]
        def fit(fields,root,cfg,progress):
            calls.append(set(fields.growingSeason)); self.assertTrue(fields.partition.eq('train').all()); return dict(fitSeasons=sorted(fields.growingSeason.unique()),selectedEarlyThreshold=None,referenceThresholds=pd.DataFrame({'weeklyBin':range(21)}))
        def clean(row,root,fitted):
            self.assertEqual(row.partition,'train'); return np.arange(len(x)),x
        cfg=dict(minimumMonthlyValues=2,minimumMonthlyFields=2,minimumEvaluationObservedBins=7,maximumEvaluationPixelsPerField=None,maskRepetitions=4,randomSeed=1)
        with patch('src.gapFillingEvaluation.dc.fitCleaningParameters',side_effect=fit),patch('src.gapFillingEvaluation.cleanedEncoder',side_effect=clean):
            result=evaluateGapFillingMethods(inventory,'unused',dict(minimumNdvi=.05,maximumNdvi=1.),cfg,False)
        self.assertEqual(len(calls),len(seasons)); self.assertTrue(all(len(c)==len(seasons)-1 for c in calls))
        self.assertEqual(set(result['folds'].growingSeason),set(seasons))
        metrics,_=calculateGapFillingMetrics(result['errors'],result['patterns'],2,2)
        self.assertEqual(len(metrics),len(seasons)*len(methodNames))
        self.assertEqual(set(metrics.growingSeason),set(seasons))
        with self.assertRaises(ValueError):
            calculateGapFillingMetrics(result['errors'].loc[result['errors'].growingSeason.ne(seasons[-1])],result['patterns'],2,2)
        broken=inventory.copy()
        broken.loc[broken.growingSeason.eq(seasons[-1]),'status']='missing'
        with self.assertRaises(ValueError): buildLeaveOneYearOutFolds(broken)

if __name__=='__main__': unittest.main()

import unittest
import numpy as np
import pandas as pd
from src.gapFilling import methodNames
from src.gapFillingStatistics import fitRandomizedBlockAnova,calculateProtectedLsd,selectGapFillingMethod

class StatisticsTests(unittest.TestCase):
    def testBlocksAndSelection(self):
        rng=np.random.default_rng(7); rows=[]
        for year in range(2019,2024):
            for i,method in enumerate(methodNames): rows.append(dict(growingSeason=year,method=method,RMSE=np.exp(-3+i*.2+(year-2019)*.05+rng.normal(0,.01))))
        result=fitRandomizedBlockAnova(pd.DataFrame(rows)); self.assertEqual(result['anova'].df.tolist(),[5,4,20,29]); self.assertLess(result['pMethod'],.05)
        selection,means,pairs=selectGapFillingMethod(result); self.assertEqual(selection['selectedMethod'],'M1'); self.assertEqual(len(pairs),15); self.assertTrue(means.group.str.len().gt(0).all())
    def testProtectedLsd(self):
        means=pd.DataFrame(dict(method=methodNames,analysisMean=np.arange(6,dtype=float)/100,arithmeticMean=np.ones(6),backTransformedMean=np.ones(6)))
        obj=dict(pMethod=.5,alpha=.05,residualMse=.1,means=means,logTransform=True,response='RMSE')
        pairs,lsd=calculateProtectedLsd(obj); self.assertIsNone(lsd); self.assertTrue(pairs.significant.isna().all()); self.assertEqual(selectGapFillingMethod(obj)[0]['selectedMethod'],'M1')
    def testSimplestWithinLsd(self):
        means=pd.DataFrame(dict(method=methodNames,analysisMean=[.01,0,.5,.7,.8,.9],arithmeticMean=np.ones(6),backTransformedMean=np.ones(6)))
        obj=dict(pMethod=.001,alpha=.05,residualMse=.001,means=means,logTransform=True,response='RMSE',residualDf=20,numberOfSeasons=5)
        self.assertEqual(selectGapFillingMethod(obj)[0]['selectedMethod'],'M1')

    def testSixSeasons(self):
        from scipy import stats
        seasons=[2019,2020,2021,2022,2023,2026]
        rng=np.random.default_rng(42)
        metrics=pd.DataFrame([dict(growingSeason=y,method=m,RMSE=np.exp(-3+i*.2+rng.normal(0,.01))) for y in seasons for i,m in enumerate(methodNames)])
        result=fitRandomizedBlockAnova(metrics)
        self.assertEqual(result['anova'].df.tolist(),[5,5,25,35])
        self.assertEqual(result['numberOfSeasons'],6)
        _,lsd=calculateProtectedLsd(result)
        self.assertAlmostEqual(lsd,stats.t.ppf(.975,25)*np.sqrt(2*result['residualMse']/6))
        self.assertEqual(selectGapFillingMethod(result)[0]['selectedMethod'],'M1')
        with self.assertRaises(ValueError): fitRandomizedBlockAnova(metrics.iloc[:-1])

if __name__=='__main__': unittest.main()

import unittest
import numpy as np
from src.gapFilling import (methodNames,reconstructNdviTrajectory,createClimatologyAccumulator,updateClimatology,estimateNdviClimatology,climatologyForMethod)

class GapFillingTests(unittest.TestCase):
    def testEndpointsAndInterior(self):
        x=np.array([[np.nan,np.nan,.2,np.nan,np.nan,.5,.6,np.nan,np.nan]])
        c=np.array([.1,.12,.17,.25,.4,.52,.63,.69,.71])
        expected={'M1':[.2,.2,.2,.3,.4,.5,.6,.6,.6],
                  'M2':[0.05,.1,.2,.3,.4,.5,.6,.7,.8],
                  'M3':[.13,.15,.2,.3,.4,.5,.6,.66,.68],
                  'M5':[.13,.15,.2,.25+.03*2/3-.02/3,.4+.03/3-.02*2/3,.5,.6,.66,.68]}
        for method,truth in expected.items(): np.testing.assert_allclose(reconstructNdviTrajectory(x,method,c)[0],truth,atol=1e-12)
        np.testing.assert_array_equal(reconstructNdviTrajectory(x,'M4',c),reconstructNdviTrajectory(x,'M3',c))
        np.testing.assert_array_equal(reconstructNdviTrajectory(x,'M6',c),reconstructNdviTrajectory(x,'M5',c))
    def testAllPatterns(self):
        x=np.tile(np.linspace(.1,.8,9),(512,1)); masks=(np.arange(512)[:,None]&(2**np.arange(9)))!=0; x[masks]=np.nan
        x=x[np.isfinite(x).sum(1)>=2]
        for method in methodNames:
            result=reconstructNdviTrajectory(x,method,np.linspace(.12,.9,9))
            self.assertTrue(np.isfinite(result).all()); self.assertTrue(((result>=.05)&(result<=1)).all()); np.testing.assert_array_equal(result[np.isfinite(x)],x[np.isfinite(x)])
    def testShapeAndMinimum(self):
        with self.assertRaises(ValueError): reconstructNdviTrajectory(np.ones((1,21)),'M1')
        with self.assertRaises(ValueError): reconstructNdviTrajectory(np.array([[.3]+[np.nan]*8]),'M1')
    def testClimatologyFallback(self):
        acc=createClimatologyAccumulator(); updateClimatology(acc,np.full((4,9),.2),5); updateClimatology(acc,np.full((4,9),.4),6); updateClimatology(acc,np.full((4,9),.6),6)
        c=estimateNdviClimatology(acc,minimumMonthlyValues=2,minimumMonthlyFields=2)
        np.testing.assert_allclose(c['pooled'],.4); np.testing.assert_allclose(c['monthly'][5],.4); np.testing.assert_allclose(c['monthly'][6],.5); np.testing.assert_allclose(climatologyForMethod('M4',c,6),.5)

if __name__=='__main__': unittest.main()

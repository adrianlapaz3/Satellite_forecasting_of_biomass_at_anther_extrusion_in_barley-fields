import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
from src.cleaningDiagnostics import (calculateBoxplotStatistics,
    collectNdviDistributionStatistics, plotNdviDistributionsBeforeAfterCleaning,
    plotOutlierFlags)
from src.dataCleaning import recoverObservedNdvi
from src.ndviOutlierDetection import estimateIqrThresholds

class DistributionTests(unittest.TestCase):
    def testExactStatistics(self):
        values = np.array([.1,.2,.3,.3,.3,.4,.8,1.], dtype=np.float32)
        actual = calculateBoxplotStatistics(values, 1)
        expected = boxplot_stats(values)[0]
        for key in ('q1','med','q3','whislo','whishi'):
            self.assertAlmostEqual(actual[key], expected[key])
        self.assertEqual(actual['numberOfFliers'], len(expected['fliers']))
        self.assertLessEqual(len(actual['fliers']),1)
        self.assertEqual(calculateBoxplotStatistics([np.nan])['numberOfObservations'],0)

    def testMatchedPopulationAndTestDecoder(self):
        matrix = np.full((3,22), .3, dtype=np.float32)
        matrix[0,0]=.01  # flagged encoder, retained pixel
        matrix[0,9]=-.2  # negative reference masked in every partition
        matrix[0,10]=.01  # model-range violation masked in every partition
        matrix[1,:3]=.6  # F1 rejects this pixel
        matrix[2,1]=np.nan # historical interpolation
        raw = recoverObservedNdvi(pd.DataFrame(dict(pixelId=np.repeat(range(3),22),
            weeklyBin=np.tile(range(22),3), ndvi=np.nan_to_num(matrix,nan=.95).ravel(),
            isInterpolated=np.isnan(matrix).ravel().astype(int))))
        bounds=estimateIqrThresholds([np.linspace(.1,.8,100)]*21)
        cfg=dict(cropDomainMode="early",highEarlyThreshold=.4,lowLateThreshold=.4,minimumNdvi=.05,maximumNdvi=1.,
                 minimumObservedEncoderBins=2,maximumFlaggedFraction=.30,maximumConsecutiveFlags=3)
        fitted=dict(configuration=cfg,selectedEarlyThreshold=None,encoderThresholds=bounds.iloc[:9],referenceThresholds=bounds)
        summary=pd.DataFrame(dict(fieldId=['a','b','c'],partition=['train','validation','test'],status=['readable']*3,numberOfCropDomainPixels=[2]*3))
        with patch('src.dataCleaning.readObservedField',return_value=raw):
            result=collectNdviDistributionStatistics(summary,'unused',fitted,showProgress=False)
        indexed=result.set_index(['partition','stage','weeklyBin'])
        self.assertEqual(len(result),126)
        self.assertEqual(indexed.loc[('train','before',0),'numberOfObservations'],2)
        self.assertEqual(indexed.loc[('train','after',0),'numberOfObservations'],1)
        self.assertEqual(indexed.loc[('train','before',1),'numberOfObservations'],1)
        self.assertEqual(indexed.loc[('train','after',9),'numberOfObservations'],1)
        self.assertEqual(indexed.loc[('test','before',9),'numberOfNegativeValues'],1)
        self.assertEqual(indexed.loc[('test','after',9),'numberOfNegativeValues'],0)
        self.assertEqual(indexed.loc[('test','after',9),'numberOfObservations'],1)
        self.assertEqual(indexed.loc[('test','after',10),'numberOfObservations'],1)
        pd.testing.assert_frame_equal(indexed.loc[('train','after')].iloc[9:], indexed.loc[('test','after')].iloc[9:])
        figure=plotNdviDistributionsBeforeAfterCleaning(result)
        self.assertEqual(len(figure.axes),6)
        figure.canvas.draw()
        plt.close(figure)

    def testFlagLegend(self):
        flags=pd.DataFrame(dict(weeklyBin=[0,1],numberOfPixels=[10,10],isNegativeNdvi=[0,1],isOutsideModelNdviRange=[1,1],isModerateOutlier=[2,2],isSevereOutlier=[3,3]))
        figure=plotOutlierFlags(flags)
        self.assertEqual([t.get_text() for t in figure.axes[0].get_legend().get_texts()], ['Negative NDVI','Outside model NDVI range','Moderate outlier','Severe outlier'])
        plt.close(figure)

if __name__=='__main__': unittest.main()

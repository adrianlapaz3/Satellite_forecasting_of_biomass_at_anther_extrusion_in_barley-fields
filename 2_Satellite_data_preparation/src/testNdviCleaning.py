import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.cropDomainFiltering import classifyThreshold, evaluateEarlyNdviThresholds, summarizeThresholdEvaluation, selectEarlyNdviThreshold
from src.ndviOutlierDetection import estimateIqrThresholds, classifyNdviOutliers, longestConsecutiveFlags
from src.dataCleaning import recoverObservedNdvi, cleanObservedField, summarizeCleanedField, fitCleaningParameters, applyCleaningToFields


def config():
    return dict(cropDomainMode="early",minimumObservedEncoderBins=2,earlyThresholdCandidates=[.25,.30,.35,.40,.45,.50],highEarlyThreshold=.4,lowLateThreshold=.4,minimumF3Capture=.8,maximumF3ExtraExclusion=.05,minimumNdvi=.05,maximumNdvi=1.,moderateIqrMultiplier=1.5,severeIqrMultiplier=3.,minimumIqrFitValues=2,maximumFlaggedFraction=.30,maximumConsecutiveFlags=3)


def source(matrix):
    matrix=np.asarray(matrix,dtype=float)
    return recoverObservedNdvi(pd.DataFrame(dict(pixelId=np.repeat(np.arange(len(matrix)),22),weeklyBin=np.tile(np.arange(22),len(matrix)),ndvi=np.nan_to_num(matrix,nan=.99).ravel(),isInterpolated=np.isnan(matrix).ravel().astype(int))))


def fit():
    bounds=estimateIqrThresholds([np.linspace(.1,.8,100)]*21)
    return dict(configuration=config(),selectedEarlyThreshold=None,encoderThresholds=bounds.iloc[:9],referenceThresholds=bounds)


class CleaningTests(unittest.TestCase):
    def testThreeStates(self):
        a=np.array([[.5,.6,.7],[.5,np.nan,.7],[.5,np.nan,.4],[np.nan,np.nan,np.nan]])
        self.assertEqual(classifyThreshold(a,.4,'high').tolist(),['outsideDomain','insufficientEvidence','withinDomain','insufficientEvidence'])
        self.assertEqual(classifyThreshold(np.array([[.4,.5,.5]], dtype=np.float32),.4,'high').tolist(),['withinDomain'])
    def testF3Selection(self):
        x=np.full((3,21),.3); x[1,13:16]=.7; x[1,6:9]=.6; x[2,13:16]=np.nan
        table=summarizeThresholdEvaluation(evaluateEarlyNdviThresholds(x[:,:9],x,[.25,.35,.45]))
        self.assertEqual(selectEarlyNdviThreshold(table),.35)
        self.assertIsNone(selectEarlyNdviThreshold(table.assign(captureFraction=0)))
    def testMasks(self):
        thresholds=estimateIqrThresholds([np.array([.3,.4,.5,.6])])
        domain,moderate,severe=classifyNdviOutliers(np.array([[.01],[.85],[np.nan],[.4],[.99]]),thresholds)
        self.assertTrue(domain[0,0]); self.assertTrue(moderate[1,0]); self.assertFalse(severe[1,0]); self.assertFalse((domain|moderate|severe)[2,0]); self.assertTrue(severe[4,0])
        np.testing.assert_array_equal(longestConsecutiveFlags([[1,1,0,1],[0,1,1,1]]),[2,3])
    def testEncoderInvarianceAndTargets(self):
        x=np.full((2,22),.3); x[1,0:7]=np.nan
        a,ae=cleanObservedField(source(x),'test',fit()); x[:,9:]=.01
        b,be=cleanObservedField(source(x),'test',fit())
        pd.testing.assert_frame_equal(a[a.weeklyBin<9],b[b.weeklyBin<9]); self.assertEqual(ae.isForecastEligible.tolist(),be.isForecastEligible.tolist())
        self.assertFalse(b.loc[b.weeklyBin>=9,'isReferenceTarget'].any()); self.assertTrue(be.f2Status.eq('notApplied').all())
        self.assertTrue(b.loc[b.weeklyBin>=9,'isReferenceTargetUnfiltered'].all())
        self.assertFalse(be.isSupervisedEligible.any())
        dev,_=cleanObservedField(source(x),'train',fit()); self.assertFalse(dev.loc[dev.weeklyBin>=9,'isReferenceTarget'].any())
    def testRetrospectiveCropDomainBeforeCleaning(self):
        x = np.full((3,22), .3)
        x[0,13:16] = .1  # F2 excludes the entire trajectory
        x[1,13:16] = .8
        x[2,13:16] = .8
        x[2,:3] = .7  # F1 excludes entire trajectory
        x[0,0] = -.3
        x[1,9] = -.2
        x[1,10] = .01
        fitted = fit()
        fitted['configuration']['cropDomainMode'] = 'retrospective'
        for partition in ('train','validation','test'):
            cleaned, eligibility = cleanObservedField(source(x), partition, fitted)
            self.assertEqual(eligibility.isCropDomainEligible.tolist(),[False,True,False])
            rejected = cleaned[cleaned.pixelId.isin([0,2])]
            self.assertTrue(rejected.ndviCleaned.isna().all())
            self.assertFalse(rejected[['isNegativeNdvi','isOutsideModelNdviRange','isModerateOutlier','isSevereOutlier','isReferenceTarget']].any().any())
            self.assertTrue(rejected.ndviObserved.notna().all())
            retained = cleaned[cleaned.pixelId.eq(1)].set_index('weeklyBin')
            self.assertTrue(retained.loc[9,'isNegativeNdvi'])
            self.assertFalse(retained.loc[9,'isReferenceTarget'])
            self.assertFalse(retained.loc[10,'isReferenceTarget'])
            self.assertTrue(retained.loc[10,'isReferenceTargetUnfiltered'])
            self.assertFalse(retained.loc[10,'isReferenceTargetStrict'])
            summary, *_, flags = summarizeCleanedField(cleaned,eligibility)
            self.assertEqual(summary['numberOfCropExcluded'],2)
            self.assertTrue(flags.numberOfPixels.eq(1).all())
            self.assertEqual(flags.isNegativeNdvi.sum(),1)

    def testRetrospectiveFitExcludesNonCrop(self):
        x = np.full((4,22), .3)
        x[0,:] = .09
        x[1,13:16] = .75
        x[2,13:16] = .8
        x[3,13:16] = .85
        x[3,:3] = .7
        fields = pd.DataFrame(dict(fieldId=['a'],partition=['train'],growingSeason=[2020]))
        cfg = config(); cfg['cropDomainMode']='retrospective'
        with patch('src.dataCleaning.readObservedField', return_value=source(x)):
            fitted = fitCleaningParameters(fields,'unused',cfg,False)
        self.assertTrue(fitted['referenceThresholds'].numberOfFitValues.eq(2).all())
        self.assertAlmostEqual(fitted['encoderThresholds'].iloc[0].q1,.3)

    def testSymmetricDecoderIqr(self):
        x = np.full((1, 22), .45)
        x[0, :3] = .39  # retained by F1
        x[0, 15] = .30  # moderate IQR outlier
        x[0, 9:14] = [.10, .99, -.10, .01, .45]
        x[0, 14] = np.nan
        fitted = fit()
        bounds = estimateIqrThresholds([np.array([.40, .45, .50, .55])]*21)
        fitted['referenceThresholds'] = bounds
        fitted['encoderThresholds'] = bounds.iloc[:9]
        outputs = []
        for partition in ('train', 'validation', 'test'):
            cleaned, eligibility = cleanObservedField(source(x), partition, fitted)
            decoder = cleaned.loc[cleaned.weeklyBin.ge(9)].set_index('weeklyBin')
            self.assertTrue(decoder.loc[9, 'isSevereOutlier'])
            self.assertTrue(decoder.loc[10, 'isSevereOutlier'])
            self.assertTrue(decoder.loc[15, 'isModerateOutlier'])
            self.assertFalse(decoder.loc[15, 'isReferenceTarget'])
            self.assertFalse(decoder.loc[9:12, 'isReferenceTarget'].any())
            self.assertTrue(decoder.loc[[9, 10, 12, 13], 'isReferenceTargetUnfiltered'].all())
            self.assertFalse(decoder.loc[[11, 14], 'isReferenceTargetUnfiltered'].any())
            self.assertTrue(decoder.loc[13, 'isReferenceTarget'])
            self.assertTrue(eligibility.isForecastEligible.iloc[0])
            outputs.append(decoder)
        pd.testing.assert_frame_equal(outputs[0], outputs[1])
        pd.testing.assert_frame_equal(outputs[0], outputs[2])

    def testDevelopmentOnlyRejection(self):
        x=np.full((1,22),.3); x[0,3:6]=.01
        _,dev=cleanObservedField(source(x),'validation',fit()); _,test=cleanObservedField(source(x),'test',fit())
        self.assertFalse(dev.isForecastEligible.iloc[0]); self.assertTrue(test.isForecastEligible.iloc[0])
    def testZeroEligibleSummary(self):
        x=np.full((1,22),.3); x[0,:9]=np.nan
        clean,e=cleanObservedField(source(x),'test',fit()); summary,bins,counts,patterns,flags=summarizeCleanedField(clean,e)
        self.assertEqual(summary['numberForecastEligible'],0); self.assertEqual(len(bins),21); self.assertTrue(patterns.empty)
    def testFitTrainOnly(self):
        data=pd.DataFrame(dict(fieldId=['a'],partition=['test'],growingSeason=[2024]))
        with self.assertRaises(ValueError): fitCleaningParameters(data,'unused',config(),False)
    def testFitAndApplySynthetic(self):
        x=np.full((4,22),.30); x[1,13:16]=.7; x[1,6:9]=.6; x[2,13:16]=.7; x[2,6:9]=.7; x[3,13:16]=.7; x[3,6:9]=.65
        raw=source(x)
        partitions=pd.DataFrame(dict(fieldId=['a','b','c'],partition=['train','test','validation'],growingSeason=[2020,2024,2020],source=['synthetic']*3))
        inventory=partitions.assign(status=['readable','readable','missingInput'],error=None)
        with patch('src.dataCleaning.readObservedField',return_value=raw):
            fitted=fitCleaningParameters(partitions.iloc[:1],'unused',config(),False)
            self.assertEqual(fitted['selectedEarlyThreshold'],.35)
            summary,*tables=applyCleaningToFields(partitions,inventory,'unused',fitted,maximumWorkers=1,showProgress=False)
        self.assertEqual(set(summary.fieldId),{'a','b','c'}); self.assertEqual(len(tables),4)

if __name__=='__main__': unittest.main()

"""Regression tests for empirical-bin bounds, frozen-fold reuse and replay."""
import unittest
from unittest.mock import patch
from pathlib import Path
import json
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src import gapFillingEvaluation as ge
from src import gapFillingDiagnostics as gd
from src.gapFilling import (methodNames, reconstructNdviTrajectory, createReconstructionBoundsAccumulator,
    updateReconstructionBounds, finalizeReconstructionBounds)
from src.ndviOutlierDetection import estimateIqrThresholds

class EmpiricalBoundsTests(unittest.TestCase):
    def testObservedOutsideBoundsUnchanged(self):
        x=np.array([[np.nan,np.nan,.1,np.nan,.95,np.nan,.6,np.nan,np.nan]])
        limits=np.array([np.full(9,.2),np.full(9,.8)])
        for method in methodNames:
            y=reconstructNdviTrajectory(x,method,np.linspace(.25,.8,9),reconstructionBounds=limits)
            np.testing.assert_array_equal(y[np.isfinite(x)],x[np.isfinite(x)])
            self.assertTrue(((y[np.isnan(x)]>=.2)&(y[np.isnan(x)]<=.8)).all())
        with self.assertRaises(ValueError): reconstructNdviTrajectory(x,'M1',reconstructionBounds=limits[::-1])

    def testExtremaAndMissingBins(self):
        acc=createReconstructionBoundsAccumulator()
        a=np.tile(np.linspace(.2,.6,9),(2,1)); a[1,0]=np.nan; a[1,1]=.4
        b=np.tile(np.linspace(.25,.75,9),(1,1)); b[0,1]=np.nan
        updateReconstructionBounds(acc,a); updateReconstructionBounds(acc,b)
        bounds,records=finalizeReconstructionBounds(acc)
        stacked=np.vstack([a,b]); np.testing.assert_allclose(bounds,[np.nanmin(stacked,0),np.nanmax(stacked,0)])
        self.assertEqual(records[1]['numberOfFields'],1); self.assertEqual(records[0]['numberOfValues'],2)
        with self.assertRaises(ValueError): finalizeReconstructionBounds(createReconstructionBoundsAccumulator())

    def testBoundSpecificClippingAndAllPatterns(self):
        raw=np.tile(np.linspace(.1,.9,9),(512,1)); masks=(np.arange(512)[:,None]&(2**np.arange(9)))!=0
        raw[masks]=np.nan; raw=raw[np.isfinite(raw).sum(1)>=2]
        bounds=np.array([np.linspace(.2,.4,9),np.linspace(.5,.8,9)])
        for method in methodNames:
            y=reconstructNdviTrajectory(raw,method,np.linspace(.2,.8,9),reconstructionBounds=bounds)
            self.assertTrue(np.all((y>=bounds[0]-1e-12)|np.isfinite(raw)))
            self.assertTrue(np.all((y<=bounds[1]+1e-12)|np.isfinite(raw)))
            np.testing.assert_array_equal(y[np.isfinite(raw)],raw[np.isfinite(raw)])

    def testFrozenFiveFoldAndCsvReplay(self):
        self.checkFrozenFoldAndCsvReplay(list(range(2019,2024)))

    def testFrozenSixFoldAndCsvReplay(self):
        self.checkFrozenFoldAndCsvReplay([2019,2020,2021,2022,2023,2026])

    def checkFrozenFoldAndCsvReplay(self,seasons):
        inv=pd.DataFrame([dict(fieldId=f'{y}-{i}',growingSeason=y,partition='train',status='readable',sowingMonth=6) for y in seasons for i in range(2)]+[dict(fieldId='test',growingSeason=2025,partition='test',status='readable',sowingMonth=6)])
        cfg=dict(minimumMonthlyValues=2,minimumMonthlyFields=2,minimumEvaluationObservedBins=7,maximumEvaluationPixelsPerField=30,maskRepetitions=3,randomSeed=42)
        cleaning=dict(minimumNdvi=.05,maximumNdvi=1.)
        def fit(fields,root,cfg,progress):
            return dict(fitSeasons=sorted(fields.growingSeason.unique()),selectedEarlyThreshold=None,referenceThresholds=estimateIqrThresholds([np.linspace(.1,.9,50)]*21))
        def clean(row,root,fitted):
            self.assertEqual(row.partition,'train')
            x=np.tile(np.linspace(.2,.75,9),(60,1)) + (row.growingSeason-2019)*.01
            x[20:40,0]=np.nan; x[40:50,8]=np.nan; x[50:,:3]=np.nan
            x+=np.arange(60)[:,None]*.0005
            return np.arange(60),x
        with patch.object(ge.dc,'fitCleaningParameters',side_effect=fit),patch.object(ge,'cleanedEncoder',side_effect=clean):
            base=ge.evaluateGapFillingMethods(inv,'unused',cleaning,cfg,False)
        config={**cfg,'reconstructionBounds':'empiricalBinMinMax'}
        with patch.object(ge.dc,'fitCleaningParameters',side_effect=AssertionError('No refitting')),patch.object(ge,'cleanedEncoder',side_effect=clean):
            new=ge.evaluateGapFillingMethods(inv,'unused',cleaning,config,False,baselineEvaluation=base)
            annual,support=ge.calculateGapFillingMetrics(new['errors'],new['patterns'],2,2)
            oldAnnual,oldSupport=ge.calculateGapFillingMetrics(base['errors'],base['patterns'],2,2)
            pd.testing.assert_frame_equal(support,oldSupport)
            np.testing.assert_allclose(annual.meanReference,oldAnnual.meanReference)
            self.assertAlmostEqual(new['reconstructionBounds'].query('growingSeason==2019 and weeklyBin==0').minimum.item(),.21)
            self.assertAlmostEqual(new['reconstructionBounds'].query('growingSeason==2023 and weeklyBin==8').maximum.item(),.75+(max(y for y in seasons if y!=2023)-2019)*.01+.0295)
            self.assertEqual(len(annual),len(seasons)*len(methodNames))
            self.assertTrue((new['errors'].numberAtLowerBound<=new['errors'].numberOfTargets).all())
            weekly=ge.calculateDescriptiveMetrics(new['errors'].loc[new['errors'].population.eq('primary')],['growingSeason','method','weeklyBin'])
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                (root/'gapFillingExperiment.json').write_text(json.dumps(dict(protocolVersion=1,assignmentSha256='abc',cleaningConfiguration=cleaning,experimentConfiguration=config)))
                for key,name in dict(folds='foldFitSummary',support='foldSupportByField',patterns='foldMissingPatternFrequencies',climatologies='foldClimatologies',fences='foldIqrThresholds',reconstructionBounds='foldReconstructionBounds').items():
                    new[key].to_csv(root/f'{name}.csv',index=False)
                for table,name in [(annual,'annualWeightedMetrics'),(support,'commonMissingPatternSupport'),(weekly,'weeklyBinMetrics')]: table.to_csv(root/f'{name}.csv',index=False)
                saved=ge.loadDiagnosticReplayReports(root,'abc',cleaning,config)
                a,b,c=ge.collectPairedReconstructionDiagnostics(inv,'unused',new,support,annual,cleaning,config,15,42,False)
                a2,b2,c2=ge.collectPairedReconstructionDiagnostics(inv,'unused',saved,saved['patternSupport'],saved['annualMetrics'],cleaning,config,15,42,False)
                pd.testing.assert_frame_equal(a,a2); pd.testing.assert_frame_equal(b,b2); pd.testing.assert_frame_equal(c,c2)
                limits=new['reconstructionBounds'].merge(a[['growingSeason','weeklyBin']].drop_duplicates(),on=['growingSeason','weeklyBin'])
                check=a.merge(limits,on=['growingSeason','weeklyBin'])
                for method in methodNames:
                    self.assertTrue((check[method]>=check.minimum-1e-7).all())
                    self.assertTrue((check[method]<=check.maximum+1e-7).all())
            fig=gd.plotReconstructionBounds(new['reconstructionBounds'],new['climatologies']); fig.canvas.draw(); plt.close(fig)
            fig=gd.plotAnnualPerformance(annual); fig.canvas.draw(); plt.close(fig)
            fig=gd.plotObservedVersusReconstructed(a,annual); fig.canvas.draw(); plt.close(fig)

if __name__=='__main__': unittest.main()

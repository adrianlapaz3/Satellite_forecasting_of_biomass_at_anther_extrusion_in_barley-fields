"""Synthetic end-to-end artifact, statistics, and plotting tests (no ML runtime)."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root.parent))
c=importlib.import_module(f'{root.name}.src.modelComparison')
v=importlib.import_module(f'{root.name}.src.visualization')
m=importlib.import_module(f'{root.name}.src.metrics')


def fixture(directory):
    compact=directory/'compact'; folder=compact/'test'; folder.mkdir(parents=True)
    n=24; rng=np.random.default_rng(12); x=rng.uniform(.1,.8,(n,9)).astype('float32'); y=rng.uniform(.2,.9,(n,12)).astype('float32'); y[::3,2]=np.nan; y[-1]=np.nan; u=y.copy(); u[-1,0]=.4
    arrays=dict(ndviEncoder=x,isReconstructed=np.zeros_like(x,dtype=bool),targetObserved=y,targetObservedMask=np.isfinite(y),targetUnfiltered=u,targetUnfilteredMask=np.isfinite(u),pixelId=np.tile(np.arange(6),4),fieldIndex=np.repeat(np.arange(4),6))
    for name,a in arrays.items(): np.save(folder/f'{name}.npy',a)
    config=dict(testReconstruction=False,decoderBins=list(range(9,21)),arrayFiles={'test':[f'{n}.npy' for n in arrays]},partitionCounts={'test':24})
    (compact/'datasetConfiguration.json').write_text(json.dumps(config))
    pd.DataFrame([dict(fieldId=str(i),fieldIndex=i,growingSeason=2024+i//2,partition='test',startRow=i*6,endRow=(i+1)*6,numberForecastPixels=6) for i in range(4)]).to_csv(folder/'fieldMetadata.csv',index=False)
    test=c.loadTest(compact)
    module=directory/'module'; specs=[]
    for e in c.EXPERIMENTS: specs.append((module/'3_4_Experiment_evaluation'/'data'/e,'evaluatedModels.json','evaluationProtocol.json',e,list(map(str,(42,*c.REPLICATE_SEEDS)))))
    for name,manifest,protocol,models in [('Reference_models','evaluatedReferenceModels.json','referenceEvaluationProtocol.json',['Persistence','Climatological_mean','Anchored_climatology']),('Parametric_curve','evaluatedParametricModel.json','parametricEvaluationProtocol.json',['Parametric_curve']),('LightGBM','evaluatedLightGBMModels.json','lightgbmEvaluationProtocol.json',[f'LightGBM_{e}' for e in c.EXPERIMENTS])]: specs.append((module/'3_5_Benchmark_models'/'data'/name,manifest,protocol,None,models))
    for base,mn,pn,e,models in specs:
        base.mkdir(parents=True); protocol=dict(testFileSha256=test['hashes']);
        if e or base.name=='LightGBM': protocol['compactConfigurationSha256']=test['configurationSha256']
        if not e:
            upname,upkey={'Reference_models':('referenceProtocol.json','referenceProtocolSha256'),'Parametric_curve':('parametricProtocol.json','parametricProtocolSha256'),'LightGBM':('lightgbmTrainingProtocol.json','trainingProtocolSha256')}[base.name]
            up={'compactConfigurationSha256':test['configurationSha256']}; (base/upname).write_text(json.dumps(up)); protocol[upkey]=c.canonicalDigest(up)
        (base/pn).write_text(json.dumps(protocol)); manifest=dict(evaluationProtocolSha256=c.canonicalDigest(protocol),testFileSha256=test['hashes'],compactConfigurationSha256=test['configurationSha256'],forecastRows=n,decoderBins=list(range(9,21)),rowOrder='compact Test row order',models={})
        if e: manifest.update(primarySeed=42,replicateSeeds=list(c.REPLICATE_SEEDS))
        else: manifest[upkey]=protocol[upkey]
        for key in models:
            name=f'seed_{key}' if e else key; d=base/name; d.mkdir(); pred=(np.nan_to_num(u,nan=.5)+rng.normal(0,.06,(n,12))).astype('float32'); np.save(d/'predictions.npy',pred)
            tables={t:[] for t in c.TABLES}
            for ref,val,mask in [('primary',y,np.isfinite(y)),('complementary',u,np.isfinite(u))]:
                bySeason={2024:np.zeros((12,10)),2025:np.zeros((12,10))}
                for f in test['fields'].itertuples(index=False):
                    sl=slice(f.startRow,f.endRow); stats=m.referenceStatistics(val[sl],pred[sl],mask[sl],axis=0); bySeason[f.growingSeason]+=stats
                    meta=dict(referenceSet=ref,growingSeason=f.growingSeason,fieldId=f.fieldId,fieldIndex=f.fieldIndex)
                    tables['fieldMetrics'].append(dict(**meta,**m.metricsFromStatistics(stats.sum(axis=0))))
                    for j in range(12): tables['fieldHorizonMetrics'].append(dict(**meta,weeklyBin=j+9,**m.metricsFromStatistics(stats[j])))
                for s,stats in [('all',sum(bySeason.values())),*bySeason.items()]:
                    meta=dict(referenceSet=ref,growingSeason=s); tables['aggregateMetrics'].append(dict(**meta,**m.metricsFromStatistics(stats.sum(axis=0))))
                    for j in range(12): tables['horizonMetrics'].append(dict(**meta,weeklyBin=j+9,**m.metricsFromStatistics(stats[j])))
            for t,rows in tables.items(): pd.DataFrame(rows).to_csv(d/f'{t}.csv',index=False)
            hashes={p.name:c.sha256File(p) for p in d.iterdir()}; (d/'result.json').write_text(json.dumps(dict(status='complete',artifactSha256=hashes,evaluationProtocolSha256=manifest['evaluationProtocolSha256'])))
            manifest['models'][key]=dict(predictions=f'{name}/predictions.npy',artifactSha256=hashes,**{t:f'{name}/{t}.csv' for t in c.TABLES})
        (base/mn).write_text(json.dumps(manifest))
    return test,module


class ComparisonTests(unittest.TestCase):
    def testArtifactsAndStatistics(self):
        with tempfile.TemporaryDirectory() as temp:
            test,module=fixture(Path(temp)); registry,tables,_=c.loadEvaluations(module,test)
            self.assertEqual(len(registry),32); self.assertEqual(len(registry[registry.role.eq('main')]),11)
            f,contrast,coverage=c.compareFields(tables['fieldMetrics'],100,42,5)
            self.assertEqual(len(contrast),3*66); self.assertEqual(len(f),36)
            matrix,_=c.fieldMatrix(tables['fieldMetrics']); np.testing.assert_array_equal(c.bootstrapMeans(matrix,100),c.bootstrapMeans(matrix,100))
            # Pairing cancels an exactly shared field effect.
            x=matrix.iloc[:,:1].copy(); x['shifted']=x.iloc[:,0]+2
            b=c.bootstrapMeans(x,100); np.testing.assert_allclose(b[:,1]-b[:,0],2)
            s,h=c.seedSummary(tables['aggregateMetrics'],tables['horizonMetrics']); self.assertEqual(len(s),24); self.assertEqual(len(h),288)
            sensitivity=c.screeningSensitivity(tables['aggregateMetrics']); self.assertTrue((sensitivity.countDifference==1).loc[sensitivity.growingSeason.eq('all')].all())
            target=registry.predictionPath.iloc[0]; withOpen=target.open('ab'); withOpen.write(b'changed'); withOpen.close()
            with self.assertRaises(ValueError): c.loadEvaluations(module,test)

    def testFiguresAndMetadata(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp); test,module=fixture(path); registry,t,_=c.loadEvaluations(module,test); out=path/'figures'
            metadata=pd.DataFrame(dict(fieldId=list(map(str,range(4))),sowingDate=['2024-05-20','2024-06-20','2025-07-01','2025-08-01'],cultivar=['A','B','A','B']))
            strata,_,_=c.strataAnalysis(t['fieldMetrics'],metadata); self.assertIn('Other date',strata.category.to_list())
            ov=pd.DataFrame(dict(comparison='developmentToTest',fieldId=list(map(str,range(4))),growingSeason=[2024,2024,2025,2025],maximumOverlapFraction=[0,.7,0,.7]))
            _,_,rows,_=c.overlapAnalysis(t['fieldMetrics'],ov,20,42)
            summary,_,_=c.compareFields(t['fieldMetrics'],20)
            histories={e:pd.DataFrame(dict(epoch=[0,1],loss=[.2,.1],val_loss=[.3,.2])) for e in c.EXPERIMENTS}
            v.lossCurves(histories,out,70); v.horizonFigure(t['horizonMetrics'],out,dpi=70); v.benchmarkHorizon(t['horizonMetrics'],out,70)
            cov=v.densityFigure(test,registry,t['aggregateMetrics'],out,70); self.assertTrue((cov.displayedPositions+cov.outsidePlot==test['arrays']['targetObservedMask'].sum()).all())
            v.pixelExample(test,registry,out,dpi=70); v.seedFigure(t['aggregateMetrics'],out,70); v.fieldPerformanceFigure(summary,out,70); v.overlapFigure(rows,out,70)
            self.assertEqual(len(list(out.glob('*.png'))),8)
            c.exportTable(summary,path/'tables','field'); self.assertTrue((path/'tables'/'field.tex').exists())

if __name__=='__main__': unittest.main()

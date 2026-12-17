"""CPU-only orchestration tests using real Optuna and simulated GPU workers."""
from pathlib import Path
import importlib
import json
import sys
import tempfile
import unittest
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pkg = '3_NDVI_Seq2Seq_modelling.src'
p = importlib.import_module(pkg+'.parallelExecution')
h = importlib.import_module(pkg+'.hyperparameterOptimization')
import optuna

# A simulated subprocess exercises the real pipe protocol and per-GPU dispatch.
FAKE_WORKER = '''import os, sys, json, time
out = os.fdopen(int(os.environ['ARTICLE_WORKER_RESULT_FD']), 'w', buffering=1)
config = json.loads(sys.stdin.readline())
def reply(x):
    out.write(json.dumps(x) + '\\n')
reply({'status':'ready'})
for line in sys.stdin:
    task = json.loads(line)
    time.sleep(0.015 if os.environ['CUDA_VISIBLE_DEVICES']=='0' else 0.025)
    if 'number' in task:
        n=task['number']; v=float(task['params']['hiddenSize'])
        reply({'number':n, 'status':'numericalFailure' if n==2 else 'complete', 'value':v,
               'attrs':{'gpu':os.environ['CUDA_VISIBLE_DEVICES']}, 'reports':{'0':v}})
    else:
        reply({'seed':task['seed'], 'status':'complete'})
'''


class TestParallelExecution(unittest.TestCase):
    def testFixedTrial(self):
        t = p.FixedTrial(4, {'hiddenSize':64,'learningRate':0.001})
        self.assertEqual(t.suggest_categorical('hiddenSize',[32,64]),64)
        self.assertEqual(t.suggest_float('learningRate',1e-4,1e-2,True),0.001)
        t.set_user_attr('bestEpoch',1); t.report(10.0,0)
        self.assertEqual(t.attrs,{'bestEpoch':1}); self.assertEqual(t.reports,{'0':10.0})

    def testLock(self):
        with tempfile.TemporaryDirectory() as d:
            with p.CoordinatorLock(d):
                with self.assertRaises(RuntimeError): p.CoordinatorLock(d)
            with p.CoordinatorLock(d): pass

    def testRealStudyAndSubprocesses(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root/'3_NDVI_Seq2Seq_modelling'/'src'; source.mkdir(parents=True)
            (source/'parallelExecution.py').write_text(FAKE_WORKER)
            studyDir = root/'study'
            protocol = {'baseModelConfiguration':{'hiddenSize':64},
                        'searchSpace':{'hiddenSize':{'type':'categorical','choices':[32,64,128]}},
                        'sampler':{'constantLiar':True}}
            config = {'projectDirectory':str(root),'outputDirectory':str(studyDir)}
            with p.CoordinatorLock(studyDir) as lock:
                study = h.openStudy(studyDir,'E1',protocol,42,{'hiddenSize':64})
                with p.workerPool(['0','1'],'optuna',config,lock) as workers:
                    p.runParallelOptimization(study,protocol,7,workers)
                self.assertEqual(len(study.trials),7)
                self.assertEqual(study.trials[0].params,{'hiddenSize':64})
                self.assertEqual(study.trials[2].state,optuna.trial.TrialState.FAIL)
                self.assertEqual(len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]),6)
                self.assertEqual({t.user_attrs['gpu'] for t in study.trials},{'0','1'})
                self.assertEqual(h.remainingTrials(study,7),0)
                self.assertTrue(all(0 in t.intermediate_values for t in study.trials))
                # Resume with a larger budget without repeating the first seven attempts.
                study = h.openStudy(studyDir,'E1',protocol,42,{'hiddenSize':64})
                with p.workerPool(['0','1'],'optuna',config,lock) as workers:
                    p.runParallelOptimization(study,protocol,9,workers)
                self.assertEqual(len(study.trials),9)
                self.assertEqual(h.remainingTrials(study,9),0)
                with p.workerPool(['0','1'],'train',config,lock) as workers:
                    p.runParallelSeeds([42,11,22,33,44,55],workers)
            with p.CoordinatorLock(studyDir): pass

    def testStaleTrialRejected(self):
        with tempfile.TemporaryDirectory() as d:
            study=h.openStudy(d,'test',{},42,{'x':1})
            trial=study.ask()
            with self.assertRaises(RuntimeError): h.remainingTrials(study,25)
            study.tell(trial,state=optuna.trial.TrialState.FAIL)
            self.assertEqual(h.remainingTrials(study,25),24)

if __name__ == '__main__': unittest.main()

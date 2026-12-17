"""Single-host GPU workers. The coordinator is the sole Optuna database writer."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import fcntl
import importlib
import json
import os
import subprocess
import sys
import traceback
import time


class CoordinatorLock:
    """Keep an advisory lock until the coordinator and inherited workers exit."""
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.stream = (directory / '.coordinator.lock').open('a+')
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.stream.close()
            raise RuntimeError(f'Another coordinator or worker owns {directory}.')

    def close(self):
        # Do not explicitly unlock: child processes inherit the same lock.
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def configuredGpuIds():
    value = os.environ.get('ARTICLE_GPU_IDS', '').strip()
    ids = [x.strip() for x in value.split(',')] if value else []
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('Expected distinct comma-separated GPU IDs.')
    return ids


class FixedTrial:
    """Worker-side trial facade. The coordinator owns all Optuna state."""
    def __init__(self, number, params):
        self.number = number
        self.params = params
        self.attrs = {}
        self.reports = {}

    def suggest_categorical(self, name, choices):
        value = self.params[name]
        if value not in choices:
            raise ValueError(f'Invalid fixed categorical parameter: {name}')
        return value

    def suggest_float(self, name, low, high, log=False):
        value = self.params[name]
        if not low <= value <= high:
            raise ValueError(f'Invalid fixed floating parameter: {name}')
        return value

    def set_user_attr(self, name, value):
        self.attrs[name] = value

    def report(self, value, step):
        self.reports[str(step)] = float(value)


class GpuWorker:
    def __init__(self, gpu, stage, config, lock):
        logDirectory = Path(config['outputDirectory']) / '.executionLogs'
        logDirectory.mkdir(exist_ok=True)
        self.logPath = logDirectory / f'{stage}_gpu_{gpu.replace("/", "_")}_{time.time_ns()}.log'
        self.log = self.logPath.open('w')
        readFd, writeFd = os.pipe()
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gpu
        env['ARTICLE_WORKER_RESULT_FD'] = str(writeFd)
        env.pop('ARTICLE_GPU_IDS', None)
        env['PYTHONUNBUFFERED'] = '1'
        env.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
        try:
            self.process = subprocess.Popen(
                [sys.executable, '-u', '-m', '3_NDVI_Seq2Seq_modelling.src.parallelExecution', '--worker', stage],
                cwd=config['projectDirectory'], env=env, stdin=subprocess.PIPE,
                stdout=self.log, stderr=subprocess.STDOUT, text=True,
                pass_fds=(writeFd, lock.stream.fileno()))
        except BaseException:
            os.close(readFd); self.log.close(); raise
        finally:
            os.close(writeFd)
        self.reader = os.fdopen(readFd, 'r')
        self.gpu = gpu
        try:
            self.send(config)
        except BaseException:
            self.close(abort=True)
            raise
        print(f'GPU {gpu}: {self.logPath}', flush=True)

    def send(self, message):
        self.process.stdin.write(json.dumps(message, allow_nan=False) + '\n')
        self.process.stdin.flush()

    def receive(self):
        line = self.reader.readline()
        if not line:
            raise RuntimeError(f'GPU {self.gpu} worker exited; see {self.logPath}')
        return json.loads(line)

    def run(self, task):
        self.send(task)
        return self.receive()

    def close(self, abort=False):
        if abort and self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill(); self.process.wait()
        self.reader.close(); self.log.close()


@contextmanager
def workerPool(gpuIds, stage, config, lock):
    workers = []
    success = False
    try:
        for gpu in gpuIds:
            workers.append(GpuWorker(gpu, stage, config, lock))
        for worker in workers:
            response = worker.receive()
            if response.get('status') != 'ready':
                raise RuntimeError(f'Worker initialization failed: {response}; see {worker.logPath}')
        yield workers
        success = True
    finally:
        for worker in workers:
            worker.close(abort=not success)


def dispatchTasks(workers, nextTask, acceptResult):
    """Schedule new tasks when a GPU becomes idle; only the main thread updates state."""
    executor = ThreadPoolExecutor(max_workers=len(workers))
    pending = {}
    try:
        def submit(worker):
            task = nextTask()
            if task is not None:
                pending[executor.submit(worker.run, task)] = (worker, task)
        for worker in workers:
            submit(worker)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Stable processing order when several completions arrive together.
            for future in sorted(done, key=lambda f: str(pending[f][0].gpu)):
                worker, task = pending.pop(future)
                acceptResult(task, future.result())
                submit(worker)
    except BaseException:
        # Terminate workers first so threads blocked on result pipes can exit.
        for worker in workers:
            if worker.process.poll() is None:
                worker.process.terminate()
        for worker in workers:
            try:
                worker.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.process.kill()
                worker.process.wait()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def runParallelOptimization(study, protocol, budget, workers):
    """Ask/tell exclusively in the coordinator; exactly budget attempted trials."""
    import optuna
    from .hyperparameterOptimization import remainingTrials, suggestModelConfiguration
    remaining = remainingTrials(study, budget)
    active = {}

    def nextTask():
        nonlocal remaining
        if remaining == 0:
            return None
        trial = study.ask()
        suggestModelConfiguration(trial, protocol['baseModelConfiguration'], protocol['searchSpace'])
        active[trial.number] = trial
        remaining -= 1
        print(f'Starting trial {trial.number}; {remaining} unassigned attempts.', flush=True)
        return {'number': trial.number, 'params': dict(trial.params)}

    def accept(task, response):
        trial = active.pop(task['number'])
        if response.get('number') != trial.number:
            raise RuntimeError('Worker returned the wrong trial identity.')
        for name, value in response.get('attrs', {}).items():
            trial.set_user_attr(name, value)
        for step, value in sorted(response.get('reports', {}).items(), key=lambda x: int(x[0])):
            trial.report(value, int(step))
        if response['status'] == 'complete':
            study.tell(trial, response['value'])
        else:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            if response['status'] != 'numericalFailure':
                raise RuntimeError(response.get('error', 'Unexpected trial failure.'))
        print(f'Trial {trial.number}: {response["status"]} {response.get("value", "")}', flush=True)

    # Finish the enqueued initial candidate before proposing other configurations.
    if remaining and not any(t.state.is_finished() for t in study.trials):
        task = nextTask()
        accept(task, workers[0].run(task))
    dispatchTasks(workers, nextTask, accept)
    if remainingTrials(study, budget) != 0:
        raise RuntimeError('Study did not reach its attempt budget.')


def runParallelSeeds(seeds, workers):
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate seed requested.')
    tasks = iter(seeds)
    def nextTask():
        seed = next(tasks, None)
        return None if seed is None else {'seed': int(seed)}
    def accept(task, response):
        if response.get('seed') != task['seed'] or response.get('status') != 'complete':
            raise RuntimeError(response.get('error', 'Seed worker failed.'))
        print(f'Seed {task["seed"]} completed.', flush=True)
    dispatchTasks(workers, nextTask, accept)


def workerConfiguration(projectDirectory, compactDirectory, samplingDirectory, outputDirectory, **settings):
    return dict(projectDirectory=str(projectDirectory), compactDirectory=str(compactDirectory),
                samplingDirectory=str(samplingDirectory), outputDirectory=str(outputDirectory), **settings)


def workerMain(stage):
    resultStream = os.fdopen(int(os.environ['ARTICLE_WORKER_RESULT_FD']), 'w', buffering=1)
    def reply(value):
        resultStream.write(json.dumps(value, allow_nan=False, default=lambda x: x.item()) + '\n')
    try:
        config = json.loads(sys.stdin.readline())
        import numpy as np
        import tensorflow as tf
        from . import hyperparameterOptimization as hpo
        from . import modelTraining as training
        from .prepareData import CompactDataset
        gpus = tf.config.list_physical_devices('GPU')
        if len(gpus) != 1:
            raise RuntimeError(f'Each GPU worker must see exactly one GPU; found {gpus}.')
        tf.config.experimental.set_memory_growth(gpus[0], True)
        root = Path(config['outputDirectory'])
        compact = Path(config['compactDirectory'])
        sampling = Path(config['samplingDirectory'])
        protocolName = {'optuna':'studyProtocol.json', 'train':'trainingProtocol.json', 'evaluate':'evaluationProtocol.json'}[stage]
        protocol = json.loads((root/protocolName).read_text())
        if hpo.canonicalDigest(protocol) != config['protocolSha256']:
            raise ValueError('Worker protocol mismatch.')
        if stage in ('optuna','train'):
            provenance = protocol['dataProvenance']
            for path, expected in ((compact/'datasetConfiguration.json', provenance['compactConfigurationSha256']),
                                   (sampling/'samplingConfiguration.json', provenance['samplingConfigurationSha256'])):
                if training.sha256File(path) != expected:
                    raise ValueError(f'Worker configuration fingerprint mismatch: {path}')
            for name, expected in provenance['sourceCodeSha256'].items():
                if training.sha256File(Path(__file__).with_name(name)) != expected:
                    raise ValueError(f'Worker source fingerprint mismatch: {name}')
            train = CompactDataset(compact, 'train')
            validation = CompactDataset(compact, 'validation')
            if stage == 'optuna':
                rows = []
                for partition in ('train','validation'):
                    name = f'{partition}_optimizationRows.npy'
                    path = sampling/name
                    if training.sha256File(path) != protocol['dataProvenance']['indexSha256'][name]:
                        raise ValueError(f'Index fingerprint mismatch: {name}')
                    rows.append(np.load(path, allow_pickle=False))
                objective = hpo.buildObjective(train, validation, *rows, protocol['experiment'],
                    protocol['baseModelConfiguration'], protocol['trainingConfiguration'],
                    protocol['schedulerConfiguration'], protocol['earlyStoppingConfiguration'], protocol['searchSpace'], root/'trials')
            else:
                trainRows = training.loadFullRows(train, sampling, protocol)
                validationRows = training.loadFullRows(validation, sampling, protocol)
        else:
            from . import experimentEvaluation as evaluation
            test = CompactDataset(compact, 'test', loadDiagnostics=True)
            trainingDirectory = Path(config['trainingDirectory'])
            trainingProtocol = json.loads((trainingDirectory/'trainingProtocol.json').read_text())
            if hpo.canonicalDigest(trainingProtocol) != protocol['trainingProtocolSha256']:
                raise ValueError('Training protocol mismatch.')
        reply({'status':'ready'})
        for line in sys.stdin:
            task = json.loads(line)
            trial = None
            identity = {'number':task['number']} if stage == 'optuna' else {'seed':task['seed']}
            try:
                if stage == 'optuna':
                    trial = FixedTrial(task['number'], task['params'])
                    value = float(objective(trial))
                    reply({**identity, 'status':'complete', 'value':value, 'attrs':trial.attrs, 'reports':trial.reports})
                elif stage == 'train':
                    training.trainSeed(train, validation, trainRows, validationRows, protocol, task['seed'], root)
                    reply({**identity, 'status':'complete'})
                else:
                    with CoordinatorLock(root/f'.seedLocks/seed_{task["seed"]}'):
                        evaluation.evaluateSeed(test, trainingDirectory, root, trainingProtocol, protocol, task['seed'])
                    reply({**identity, 'status':'complete'})
            except Exception as error:
                traceback.print_exc()
                numerical = stage == 'optuna' and isinstance(error, FloatingPointError)
                result = {**identity, 'status':'numericalFailure' if numerical else 'error', 'error':repr(error)}
                if trial is not None:
                    result.update(attrs=trial.attrs, reports=trial.reports)
                reply(result)
                if not numerical:
                    break
    except Exception as error:
        traceback.print_exc()
        reply({'status':'error','error':repr(error)})
        raise
    finally:
        resultStream.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', required=True, choices=['optuna','train','evaluate'])
    workerMain(parser.parse_args().worker)

"""Run the canonical notebooks as independent coordinators on a single GPU host."""
from pathlib import Path
import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
import time

MODULE = '3_NDVI_Seq2Seq_modelling'
STAGES = {'optuna': ('3_2_Hyperparameter_optimization', '3_2'),
          'train': ('3_3_Model_training', '3_3'),
          'evaluate': ('3_4_Experiment_evaluation', '3_4')}


def allocateGpuGroups(experiments, gpuIds):
    """Use one coordinator per experiment, assigning disjoint GPU groups."""
    for offset in range(0, len(experiments), len(gpuIds)):
        wave = experiments[offset:offset+len(gpuIds)]
        groups = [gpuIds[i::len(wave)] for i in range(len(wave))]
        yield list(zip(wave, groups))


def executeNotebook(path):
    # The same code cells run in Jupyter or here, without maintaining duplicate pipelines.
    notebook = json.loads(Path(path).read_text(encoding='utf-8'))
    namespace = {'__name__': '__main__'}
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            if source.strip():
                print(f'\n--- Notebook cell {index} ---', flush=True)
                exec(compile(source, f'{path}:cell{index}', 'exec'), namespace)


def runWave(root, stage, wave, logDirectory, threads, launcherLock):
    folder, prefix = STAGES[stage]
    processes = []
    try:
        for experiment, gpus in wave:
            path = root/MODULE/folder/f'{prefix}_{experiment}.ipynb'
            if not path.is_file():
                raise FileNotFoundError(path)
            env = os.environ.copy()
            env.update(ARTICLE_ROOT=str(root), ARTICLE_GPU_IDS=','.join(gpus), CUDA_VISIBLE_DEVICES='',
                       MPLBACKEND='Agg', PYTHONUNBUFFERED='1', OMP_NUM_THREADS=str(threads),
                       OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                       TF_NUM_INTRAOP_THREADS=str(threads), TF_NUM_INTEROP_THREADS='2')
            logPath = logDirectory/f'{stage}_{experiment}.log'
            log = logPath.open('w')
            try:
                p = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--execute-notebook', str(path)],
                    cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    pass_fds=(launcherLock.stream.fileno(),))
            except BaseException:
                log.close(); raise
            processes.append((p, log, experiment, logPath))
            print(f'{stage} {experiment}: GPUs {gpus}; log {logPath}', flush=True)
        while True:
            states = [p.poll() for p, _, _, _ in processes]
            for state, (_, _, experiment, logPath) in zip(states, processes):
                if state is not None and state != 0:
                    raise RuntimeError(f'{stage} {experiment} failed (exit {state}); see {logPath}')
            if all(state == 0 for state in states):
                return
            time.sleep(1)
    except BaseException:
        # Stop the entire wave, including GPU workers in each process group.
        for p, _, _, _ in processes:
            try: os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        for p, _, _, _ in processes:
            try: p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                p.wait()
        raise
    finally:
        for _, log, _, _ in processes: log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=[*STAGES, 'all', 'recover-optuna'])
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--experiments', default='E1,E2,E3,E4')
    parser.add_argument('--threads-per-worker', type=int, default=2)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--confirm-no-workers', action='store_true')
    parser.add_argument('--execute-notebook', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute_notebook:
        executeNotebook(args.execute_notebook); return
    if not args.stage: parser.error('--stage is required')
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    parallel = importlib.import_module(f'{MODULE}.src.parallelExecution')
    experiments = [x.strip() for x in args.experiments.split(',')]
    gpus = [x.strip() for x in args.gpus.split(',')]
    if not experiments or len(set(experiments)) != len(experiments) or not set(experiments) <= {'E1','E2','E3','E4'}:
        parser.error('Use distinct experiment names E1,E2,E3,E4.')
    if not gpus or any(not x for x in gpus) or len(set(gpus)) != len(gpus) or args.threads_per_worker < 1:
        parser.error('Use distinct GPU IDs and a positive thread count.')
    if args.stage == 'recover-optuna':
        if args.dry_run:
            print('Recovery would inspect RUNNING trials in', experiments); return
        if not args.confirm_no_workers:
            parser.error('Confirm that no workers are active with --confirm-no-workers.')
        import optuna
        with parallel.CoordinatorLock(root/MODULE/'.gpuLauncher'):
            for experiment in experiments:
                directory = root/MODULE/STAGES['optuna'][0]/'data'/experiment
                if not (directory/'study.sqlite3').exists():
                    print(f'{experiment}: no existing database'); continue
                with parallel.CoordinatorLock(directory):
                    study = optuna.load_study(study_name=f'{experiment}_LSTMSeq2Seq', storage=f'sqlite:///{directory / "study.sqlite3"}')
                    for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
                        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
                        print(f'{experiment}: marked interrupted trial {trial.number} FAIL; artifacts preserved')
        return
    stages = list(STAGES) if args.stage == 'all' else [args.stage]
    waves = list(allocateGpuGroups(experiments, gpus))
    if args.dry_run:
        for stage in stages:
            for wave in waves: print(stage, wave)
        return
    logDirectory = root/MODULE/'.executionLogs'/time.strftime('%Y%m%d-%H%M%S')
    with parallel.CoordinatorLock(root/MODULE/'.gpuLauncher') as launcherLock:
        logDirectory.mkdir(parents=True, exist_ok=False)
        for stage in stages:
            for wave in waves:
                runWave(root, stage, wave, logDirectory, args.threads_per_worker, launcherLock)
    print('Requested stages completed.', flush=True)


if __name__ == '__main__':
    main()

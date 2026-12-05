import copy
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .io import digest, load, now, save, trace
from .validation import Blocked, measure, require, validate_plan


def environment():
    versions = {}
    for package in ('numpy', 'torch', 'torchvision', 'pypdf', 'requests'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = {'python': sys.version, 'platform': platform.platform(), 'cpu_count': os.cpu_count(),
              'disk_free_bytes': shutil.disk_usage('.').free, 'versions': versions}
    try:
        import torch
        result['cuda_available'] = torch.cuda.is_available()
        if result['cuda_available']:
            result['gpu'] = torch.cuda.get_device_name(0)
            result['gpu_memory_bytes'] = torch.cuda.get_device_properties(0).total_memory
    except ImportError:
        result['cuda_available'] = False
    return result


def bindings(run):
    run = Path(run)
    return {'plan_sha256': digest((run / 'plan.json').read_bytes()),
            'code_sha256': digest((run / 'experiment.py').read_bytes()),
            'sources_sha256': digest((run / 'sources/index.json').read_bytes())}


def execute(run, state, smoke=False):
    run = Path(run).resolve()
    plan = load(run / 'plan.json')
    # Gate is deliberately run immediately before every subprocess.
    validate_plan(plan, load(run / 'sources/index.json'), state['budget_seconds'])
    bound = bindings(run)
    if not smoke:
        require(state.get('smoke_passed'), 'Full experiment requires a successful smoke test')
        require(load(run / 'smoke/execution.json')['bindings'] == bound, 'Code/plan/sources changed since smoke test')
    mode = 'smoke' if smoke else 'full'
    out = run / mode
    if out.exists():
        record_path = out / 'execution.json'
        require(record_path.exists() and not (out / 'metrics.json').exists(),
                f'{mode} artifacts already exist; start a new run instead of overwriting evidence')
        previous = load(record_path)
        require(previous['returncode'] != 0, 'Successful execution cannot be rerun in place')
        require(previous['bindings'] == bound, 'Failed attempt inputs changed; start a new run')
        count = len(list(run.glob('failed_' + mode + '_*'))) + 1
        archived = run / f'failed_{mode}_{count:03d}'
        require(out.resolve().is_relative_to(run) and archived.resolve().is_relative_to(run), 'Archive path escaped run directory')
        out.rename(archived)
        trace(run, 'failed_attempt_archived', mode=mode, path=str(archived), reason='Retry unchanged inputs after infrastructure failure')
    out.mkdir()
    command = [sys.executable, str(run / 'experiment.py'), '--plan', str(run / 'plan.json'),
               '--output', str(out), '--data-dir', state['data_dir']]
    if smoke:
        command.append('--smoke')
    # Inherit OS essentials but never forward API credentials to generated code.
    env = {k: v for k, v in os.environ.items() if not any(token in k.upper() for token in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))}
    env.update(PYTHONHASHSEED=str(plan['seed']), PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               CUBLAS_WORKSPACE_CONFIG=':4096:8')
    timeout = min(180, plan['budget_seconds']) if smoke else plan['budget_seconds']
    started = now()
    clock = time.monotonic()
    trace(run, 'execution_started', mode=mode, command=command, bindings=bound, timeout_seconds=timeout)
    code = None
    error = None
    with (out / 'stdout.log').open('w', encoding='utf-8') as stdout, (out / 'stderr.log').open('w', encoding='utf-8') as stderr:
        try:
            process = subprocess.run(command, cwd=run, env=env, stdout=stdout, stderr=stderr, timeout=timeout)
            code = process.returncode
        except subprocess.TimeoutExpired:
            error = 'Experiment exceeded wall-clock budget'
    record = {'command': command, 'started_at': started, 'finished_at': now(), 'elapsed_seconds': time.monotonic() - clock,
              'returncode': code, 'error': error, 'bindings': bound, 'environment': environment(),
              'validated_on': platform.platform(), 'timeout_seconds': timeout}
    save(out / 'execution.json', record)
    trace(run, 'execution_finished', mode=mode, returncode=code, elapsed_seconds=record['elapsed_seconds'])
    require(not error, error)
    require(code == 0, f"Experiment exit {code}: " + (out / 'stderr.log').read_text(encoding='utf-8')[-5000:])
    metrics = measure(out, plan, smoke)
    save(out / 'metrics.json', metrics)
    return {'mode': mode, 'metrics': metrics, 'elapsed_seconds': record['elapsed_seconds'],
            'stdout_tail': (out / 'stdout.log').read_text(encoding='utf-8')[-3000:]}


def negative_control(run, budget):
    run = Path(run)
    plan, sources = load(run / 'plan.json'), load(run / 'sources/index.json')
    validate_plan(plan, sources, budget)
    cases = []
    for name in ('missing_seed', 'missing_claim_evidence', 'missing_source'):
        p, s = copy.deepcopy(plan), copy.deepcopy(sources)
        if name == 'missing_seed':
            del p['seed']
        elif name == 'missing_claim_evidence':
            p['claim']['evidence'] = []
        else:
            del s['sources'][p['claim']['evidence'][0]['source_id']]
        folder = run / 'controls' / name
        save(folder / 'plan.json', p)
        save(folder / 'sources/index.json', s)
        # exercise the actual executor, not just a separately duplicated check
        try:
            execute(folder, {'budget_seconds': budget, 'data_dir': str(run), 'smoke_passed': True})
            cases.append({'case': name, 'blocked': False, 'reason': 'Unexpected execution'})
        except Blocked as e:
            cases.append({'case': name, 'blocked': True, 'reason': str(e),
                          'subprocess_started': (folder / 'full').exists()})
    result = {'passed': all(c['blocked'] and not c.get('subprocess_started') for c in cases), 'cases': cases,
              'mechanism': 'Deterministic pre-execution gate in the agent, not an LLM self-judgement'}
    save(run / 'negative_control.json', result)
    return result

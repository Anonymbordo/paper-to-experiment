"""Replay a frozen experiment without claiming a new LLM planning session."""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / '.vendor')]
from paper_to_experiment.io import load, save, trace
from paper_to_experiment.runner import environment, execute, negative_control
from paper_to_experiment.report import build_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-run', default='artifacts/demo')
    parser.add_argument('--output', required=True)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    source, target = Path(args.from_run), Path(args.output)
    target.mkdir(parents=True, exist_ok=False)
    (target / 'sources').mkdir()
    shutil.copyfile(source / 'sources/index.json', target / 'sources/index.json')
    shutil.copyfile(source / 'experiment.py', target / 'experiment.py')
    plan = load(source / 'plan.json')
    if args.device and args.device != plan['config'].get('device'):
        plan['deviations'].append('Replay device changed explicitly to ' + args.device)
        plan['config']['device'] = args.device
    save(target / 'plan.json', plan)
    state = {'status': 'running', 'provider': 'frozen-replay (no new LLM inference)',
             'environment': environment(), 'data_dir': str(Path(args.data_dir).resolve()),
             'budget_seconds': plan['budget_seconds']}
    save(target / 'state.json', state)
    trace(target, 'frozen_replay', source=str(source), device=args.device)
    print(execute(target, state, smoke=True))
    state['smoke_passed'] = True
    print(execute(target, state))
    print(negative_control(target, state['budget_seconds']))
    print(build_report(target, state))
    state['status'] = 'complete'
    save(target / 'state.json', state)


if __name__ == '__main__':
    main()

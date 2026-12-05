import argparse
import json
from pathlib import Path

from .agent import drive, respond
from .io import load, save, trace
from .runner import bindings, environment, negative_control
from .sources import ingest
from .validation import measure, require, validate_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description='Paper to Experiment: source-grounded single-LLM agent')
    subs = parser.add_subparsers(dest='command', required=True)
    run = subs.add_parser('run')
    run.add_argument('--paper', required=True, help='Local PDF, direct PDF URL, arXiv abstract URL or scholarly citation_pdf_url page')
    run.add_argument('--repo', help='Optional official repository URL or local checkout')
    run.add_argument('--output', required=True)
    run.add_argument('--provider', choices=('openai', 'bridge'), default='openai')
    run.add_argument('--model')
    run.add_argument('--budget-seconds', type=int, default=600)
    run.add_argument('--max-steps', type=int, default=20)
    run.add_argument('--data-dir', default='data')
    run.add_argument('--constraints', default='One claim, one baseline, one metric. Feasibility tests must be clearly labelled.')
    response = subs.add_parser('respond')
    response.add_argument('--run', required=True)
    response.add_argument('--response', required=True)
    resume = subs.add_parser('resume')
    resume.add_argument('--run', required=True)
    verify = subs.add_parser('verify')
    verify.add_argument('--run', required=True)
    control = subs.add_parser('control')
    control.add_argument('--run', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            dest = Path(args.output).resolve()
            if dest.exists():
                raise ValueError('Output directory exists: use a fresh run directory or resume')
            dest.mkdir(parents=True)
            env = environment()
            save(dest / 'environment.json', env)
            ingest(args.paper, args.repo, dest / 'sources')
            state = {'status': 'running', 'provider': args.provider, 'model': args.model, 'environment': env,
                     'budget_seconds': args.budget_seconds, 'max_steps': args.max_steps,
                     'data_dir': str(Path(args.data_dir).resolve()), 'constraints': args.constraints, 'history': []}
            save(dest / 'state.json', state)
            trace(dest, 'ingested', paper=args.paper, repo=args.repo, provider=args.provider)
            return drive(dest)
        if args.command == 'respond':
            return respond(args.run, args.response)
        if args.command == 'resume':
            return drive(args.run)
        if args.command == 'verify':
            run = Path(args.run)
            plan = load(run / 'plan.json')
            validate_plan(plan, load(run / 'sources/index.json'), load(run / 'state.json')['budget_seconds'])
            require(bindings(run) == load(run / 'full/execution.json')['bindings'], 'Frozen inputs changed after execution')
            measured = measure(run / 'full', plan)
            if measured != load(run / 'full/metrics.json'):
                raise ValueError('Stored metrics do not match predictions')
            print(json.dumps(measured, indent=2))
            return 0
        if args.command == 'control':
            print(json.dumps(negative_control(args.run, load(Path(args.run) / 'state.json')['budget_seconds']), indent=2))
            return 0
    except Exception as error:
        print(json.dumps({'status': 'error', 'type': type(error).__name__, 'message': str(error)}, ensure_ascii=True))
        return 2

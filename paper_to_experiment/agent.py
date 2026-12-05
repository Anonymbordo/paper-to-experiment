import json
import shutil
from pathlib import Path

from .io import digest, load, save, trace
from .prompt import SYSTEM
from .provider import OpenAIProvider
from .report import build_report
from .runner import execute, negative_control
from .validation import Blocked, require, validate_plan


def dispatch(run, state, action):
    run = Path(run)
    tool, args = action['action'], action.get('arguments', {})
    if tool == 'read_sources':
        require(len(args['ids']) <= 8, 'Read at most 8 source pages/files per step')
        sources = load(run / 'sources/index.json')['sources']
        result = {key: sources[key] for key in args['ids']}
        state['read_sources'] = sorted(set(state.get('read_sources', [])) | set(args['ids']))
        return result
    if tool == 'submit_plan':
        require(not state.get('plan_accepted'), 'Plan already frozen; start a new run for revisions')
        plan = args['plan']
        result = validate_plan(plan, load(run / 'sources/index.json'), state['budget_seconds'])
        cited = {ref['source_id'] for item in [plan['claim'], *plan['facts'], *plan['candidates'], *plan['paper_results']] for ref in item.get('evidence', [])}
        require(cited <= set(state.get('read_sources', [])), 'Read all cited sources before planning')
        save(run / 'plan.json', plan)
        state['plan_accepted'] = True
        return result
    if tool == 'write_experiment':
        require(state.get('plan_accepted'), 'Plan required before implementation')
        require(not state.get('smoke_passed') and not (run / 'full').exists(), 'Code frozen after successful smoke')
        code = args['code']
        require(isinstance(code, str) and len(code) < 150_000, 'Invalid/oversized experiment code')
        compile(code, 'experiment.py', 'exec')
        if (run / 'smoke').exists():
            previous = load(run / 'smoke/execution.json')
            require(previous['returncode'] != 0 and not (run / 'smoke/metrics.json').exists(), 'Cannot edit after successful execution')
            archive = run / f'failed_smoke_{len(list(run.glob("failed_smoke_*"))) + 1:03d}'
            require(archive.resolve().is_relative_to(run.resolve()) and (run / 'smoke').resolve().is_relative_to(run.resolve()), 'Archive path escaped run')
            (run / 'smoke').rename(archive)
            shutil.copyfile(run / 'experiment.py', archive / 'experiment.py')
            trace(run, 'failed_attempt_archived', path=str(archive), reason='Repair implementation before any successful smoke or test measurement')
        revisions = run / 'code_revisions'
        revisions.mkdir(exist_ok=True)
        (revisions / (digest(code.encode()) + '.py')).write_text(code, encoding='utf-8')
        (run / 'experiment.py').write_text(code, encoding='utf-8')
        return {'code_sha256': digest((run / 'experiment.py').read_bytes()),
                'source_text_sha256': digest(code.encode()), 'bytes': (run / 'experiment.py').stat().st_size}
    if tool in ('smoke_test', 'run_experiment'):
        require(state.get('plan_accepted') and (run / 'experiment.py').exists(), 'Plan and implementation required')
        result = execute(run, state, smoke=tool == 'smoke_test')
        state['smoke_passed' if tool == 'smoke_test' else 'experiment_passed'] = True
        return result
    if tool == 'negative_control':
        require(state.get('plan_accepted'), 'Plan required')
        result = negative_control(run, state['budget_seconds'])
        state['control_passed'] = result['passed']
        return result
    if tool == 'report':
        require(state.get('experiment_passed') and state.get('control_passed'), 'Experiment and controls required')
        result = build_report(run, state)
        state['report_written'] = True
        return result
    if tool == 'finish':
        require(state.get('report_written'), 'Cannot finish without measured report')
        state['status'] = 'complete'
        return {'status': 'complete', 'summary': args['summary']}
    if tool == 'stop':
        state['status'] = 'blocked'
        state['blocker'] = args['reason']
        return {'status': 'blocked', 'reason': args['reason']}
    raise Blocked('Unknown tool: ' + tool)


def messages(run, state):
    index = load(Path(run) / 'sources/index.json')
    catalog = {key: {k: v for k, v in src.items() if k != 'text'} for key, src in index['sources'].items()}
    introduction = {'task': 'Inspect this paper and code, choose and run one feasible scientific comparison.',
                    'paper': index['paper'], 'sources': catalog, 'environment': state['environment'],
                    'budget_seconds': state['budget_seconds'], 'data_dir': state['data_dir'],
                    'user_constraints': state['constraints']}
    result = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps(introduction)}]
    for turn in state['history']:
        result.append({'role': 'assistant', 'content': json.dumps(turn['action'])})
        result.append({'role': 'user', 'content': json.dumps({'tool_result': turn['result']})})
    return result


def advance(run, action, provider_info=None):
    run = Path(run)
    state = load(run / 'state.json')
    require(state['status'] == 'running', 'Run is not active')
    require(len(state['history']) < state['max_steps'], 'Agent step budget exhausted')
    require(isinstance(action, dict) and isinstance(action.get('reason'), str), 'Action and brief decision reason required')
    trace(run, 'llm_action', action=action, provider=provider_info or {'kind': state['provider']})
    try:
        result = dispatch(run, state, action)
    except (Blocked, KeyError, ValueError, TypeError, OSError) as error:
        result = {'error': str(error), 'type': type(error).__name__}
    trace(run, 'tool_result', tool=action.get('action'), result=result)
    state['history'].append({'action': action, 'result': result})
    state.pop('pending', None)
    save(run / 'state.json', state)
    return result


def drive(run):
    run = Path(run)
    while True:
        state = load(run / 'state.json')
        if state['status'] != 'running':
            print(json.dumps({'status': state['status'], 'run': str(run)}))
            return 0 if state['status'] == 'complete' else 2
        if len(state['history']) >= state['max_steps']:
            state['status'] = 'blocked'
            state['blocker'] = 'Agent step budget exhausted'
            save(run / 'state.json', state)
            return 2
        prompt = messages(run, state)
        step = len(state['history']) + 1
        request = {'step': step, 'messages': prompt}
        request['request_sha256'] = digest(json.dumps(request, sort_keys=True).encode())
        request_path = run / 'bridge' / f'{step:03d}.request.json'
        save(request_path, request)
        if state['provider'] == 'bridge':
            state['pending'] = str(request_path.resolve())
            save(run / 'state.json', state)
            print(json.dumps({'status': 'awaiting_llm', 'request': str(request_path), 'request_sha256': request['request_sha256']}))
            return 75
        try:
            action, info = OpenAIProvider(state.get('model')).complete(prompt)
        except Exception as error:
            trace(run, 'provider_error', type=type(error).__name__, message=str(error))
            raise
        save(run / 'bridge' / f'{step:03d}.response.json', {'request_sha256': request['request_sha256'], 'action': action, 'provider': info})
        print(json.dumps(advance(run, action, info), ensure_ascii=True))


def respond(run, response_file):
    run = Path(run)
    state = load(run / 'state.json')
    require(state['provider'] == 'bridge' and state.get('pending'), 'No bridge request pending')
    request = load(state['pending'])
    response = load(response_file)
    require(response['request_sha256'] == request['request_sha256'], 'Response belongs to a different request')
    save(run / 'bridge' / f'{request["step"]:03d}.response.json', response)
    print(json.dumps(advance(run, response['action'], {'kind': 'bridge', 'identity': response.get('model_identity', 'external LLM session')}), ensure_ascii=True))
    return drive(run)

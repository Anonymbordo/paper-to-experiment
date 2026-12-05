"""Fail-closed provenance and protocol gates, independent of the LLM."""
import csv
import math
import unicodedata
from pathlib import Path

from .io import digest, load


class Blocked(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Blocked(message)


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def evidence(refs, sources, expected=None):
    require(isinstance(refs, list) and bool(refs), 'Missing critical evidence')
    for ref in refs:
        source = sources.get(ref.get('source_id'))
        require(source is not None, f"Missing source: {ref.get('source_id')}")
        require(digest(source['text'].encode()) == source['sha256'], 'Source content hash changed')
        quote = normalized(ref.get('quote', ''))
        require(len(quote) >= 12 and quote in normalized(source['text']), 'Evidence quote not present in source')
        if expected:
            require(source['kind'] == expected, 'Evidence provenance kind mismatch')


def validate_plan(plan, index, budget):
    for key in ('title', 'claim', 'candidates', 'facts', 'method', 'baseline', 'metric', 'split',
                'seed', 'budget_seconds', 'config', 'deviations', 'unknowns', 'expected_outputs', 'paper_results', 'mode'):
        require(key in plan, f'Missing critical setting: {key}')
    require(plan['mode'] in ('reproduction', 'feasibility'), 'Invalid experiment mode')
    require(type(plan['seed']) is int, 'Missing/integer seed required')
    require(0 < plan['budget_seconds'] <= budget, 'Plan exceeds runtime budget')
    require(plan['method'] and plan['baseline'] and plan['method'] != plan['baseline'], 'Two distinct arms required')
    require(plan['metric'] in ('error_rate', 'accuracy', 'rmse', 'mae'), 'Unsupported primary metric')
    for field in ('strategy', 'train_size', 'test_size'):
        require(plan['split'].get(field), f'Missing critical split setting: {field}')
    for field in ('train_size', 'test_size'):
        require(type(plan['split'][field]) is int and plan['split'][field] > 0, f'Invalid {field}')
    require(isinstance(plan['config'], dict) and bool(plan['config']), 'Execution configuration is missing')
    require(bool(plan['expected_outputs']), 'Expected artifacts missing')
    sources = index['sources']
    evidence(plan['claim'].get('evidence'), sources, 'paper')
    require(bool(plan['candidates']), 'Candidate claims and selection rationale required')
    for candidate in plan['candidates']:
        evidence(candidate.get('evidence'), sources, 'paper')
        require(candidate.get('rationale'), 'Candidate rationale required')
    categories = set()
    for fact in plan['facts']:
        categories.add(fact['category'])
        require(fact['origin'] in ('paper', 'repo', 'proposal'), 'Unknown fact origin')
        if fact['origin'] != 'proposal':
            evidence(fact.get('evidence'), sources, fact['origin'])
        else:
            require(bool(fact.get('reason')), 'Proposed settings require a reason')
    require({'technology', 'dataset', 'model', 'baseline', 'metric', 'hardware', 'method'} <= categories,
            'Extraction lacks required technology/data/model/baseline/metric/hardware/method categories')
    for result in plan['paper_results']:
        evidence(result.get('evidence'), sources, 'paper')
    for item in plan['unknowns']:
        require(not (item['critical'] and not item.get('resolution')), 'Unresolved critical information: ' + item['description'])
    if plan['mode'] == 'feasibility':
        require(bool(plan['deviations']), 'Feasibility test must disclose protocol deviations')
    return {'valid': True, 'claim': plan['claim']['text'], 'mode': plan['mode']}


def metric_value(name, truth, prediction):
    require(len(truth) == len(prediction) and len(truth) > 0, 'Empty/misaligned predictions')
    require(all(math.isfinite(float(v)) for v in truth + prediction), 'Nonfinite prediction/label')
    if name in ('accuracy', 'error_rate'):
        require(all(float(v).is_integer() for v in truth + prediction), 'Classification requires integer labels')
        correct = sum(a == b for a, b in zip(truth, prediction)) / len(truth)
        return correct if name == 'accuracy' else 1 - correct
    errors = [float(a) - float(b) for a, b in zip(truth, prediction)]
    return (sum(e * e for e in errors) / len(errors)) ** .5 if name == 'rmse' else sum(map(abs, errors)) / len(errors)


def measure(output, plan, smoke=False):
    output = Path(output)
    rows = list(csv.DictReader((output / 'predictions.csv').open(encoding='utf-8', newline='')))
    require(bool(rows) and set(rows[0]) == {'sample_id', 'y_true', 'baseline', 'method'}, 'Invalid prediction contract')
    split = load(output / 'split.json')
    for key in ('train_ids', 'test_ids'):
        require(len(split[key]) == len(set(split[key])) and len(split[key]) > 0, 'Empty/duplicate split IDs')
    require(not set(split['train_ids']) & set(split['test_ids']), 'Train/test leakage')
    require([r['sample_id'] for r in rows] == split['test_ids'], 'Prediction IDs differ from frozen test split')
    require(split['seed'] == plan['seed'], 'Split seed differs from plan')
    require(split.get('dataset_sha256') and len(split['dataset_sha256']) == 64, 'Dataset content fingerprint missing')
    if not smoke:
        require(len(split['train_ids']) == plan['split']['train_size'], 'Training size differs from plan')
        require(len(rows) == plan['split']['test_size'], 'Test size differs from plan')
    checks = load(output / 'checks.json')
    require(checks.get('finite_loss') is True, 'Nonfinite/unverified training loss')
    require(checks.get('method_identity_test') is True, 'Method identity smoke check failed')
    require(checks.get('loss_equivalence_test') is True, 'Method objective equivalence check failed')
    require(checks['initial_hash']['baseline'] == checks['initial_hash']['method'], 'Unequal initialization')
    require(checks['updates']['baseline'] == checks['updates']['method'] and checks['updates']['method'] > 0,
            'Unequal/empty optimization budgets')
    require(checks['batch_order_hash']['baseline'] == checks['batch_order_hash']['method'], 'Different batch orders')
    for arm in ('baseline', 'method'):
        require(checks['final_hash'][arm] != checks['initial_hash'][arm], 'Weights did not change')
    truth = [float(r['y_true']) for r in rows]
    values = {arm: metric_value(plan['metric'], truth, [float(r[arm]) for r in rows]) for arm in ('baseline', 'method')}
    difference = values['method'] - values['baseline']
    return dict(metric=plan['metric'], **values, difference_method_minus_baseline=difference,
                method_better=(difference > 0 if plan['metric'] == 'accuracy' else difference < 0),
                n_test=len(rows), n_train=len(split['train_ids']), seed=plan['seed'],
                predictions_sha256=digest((output / 'predictions.csv').read_bytes()),
                split_sha256=digest((output / 'split.json').read_bytes()),
                checks_sha256=digest((output / 'checks.json').read_bytes()),
                scope='single-seed feasibility observation' if plan['mode'] == 'feasibility' else 'single-seed reproduction attempt')

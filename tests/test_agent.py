import copy
import csv
import json
from pathlib import Path

import pytest

from paper_to_experiment.agent import dispatch, respond
from paper_to_experiment.io import digest, load, save
from paper_to_experiment.provider import OpenAIProvider
from paper_to_experiment.runner import negative_control
from paper_to_experiment.validation import Blocked, evidence, measure, metric_value, validate_plan


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs():
    # Real evidence from demo. Engine has no paper-specific branches.
    return load(ROOT / 'artifacts/demo/plan.json'), load(ROOT / 'artifacts/demo/sources/index.json')


def test_real_evidence_validates(inputs):
    assert validate_plan(*inputs, 600)['valid']


@pytest.mark.parametrize('field', ['seed', 'metric', 'baseline', 'split'])
def test_missing_critical_field(inputs, field):
    plan, index = copy.deepcopy(inputs)
    del plan[field]
    with pytest.raises(Blocked, match='Missing critical'):
        validate_plan(plan, index, 600)


def test_fabricated_quote_rejected(inputs):
    plan, index = copy.deepcopy(inputs)
    plan['claim']['evidence'][0]['quote'] = 'a fabricated scientific finding never reported'
    with pytest.raises(Blocked, match='quote'):
        validate_plan(plan, index, 600)


def test_source_corruption_rejected(inputs):
    plan, index = copy.deepcopy(inputs)
    index['sources'][plan['claim']['evidence'][0]['source_id']]['text'] += 'alteration'
    with pytest.raises(Blocked, match='hash'):
        validate_plan(plan, index, 600)


def test_ligature_normalization():
    text = 'The signiﬁcant result is measured.'
    evidence([{'source_id': 'p1', 'quote': 'significant result'}],
             {'p1': {'kind': 'paper', 'text': text, 'sha256': digest(text.encode())}})


def test_critical_unknown_blocks(inputs):
    plan, index = copy.deepcopy(inputs)
    plan['unknowns'].append({'description': 'Missing target definition', 'critical': True, 'resolution': ''})
    with pytest.raises(Blocked, match='Unresolved critical'):
        validate_plan(plan, index, 600)


def test_budget_cannot_be_raised_by_llm(inputs):
    plan, index = copy.deepcopy(inputs)
    plan['budget_seconds'] = 601
    with pytest.raises(Blocked, match='budget'):
        validate_plan(plan, index, 600)


def test_measurement_known_answers():
    assert metric_value('error_rate', [0, 1, 2, 3], [0, 2, 2, 3]) == .25
    assert metric_value('accuracy', [0, 1, 2, 3], [0, 2, 2, 3]) == .75
    assert metric_value('mae', [0, 2], [1, 0]) == 1.5
    assert metric_value('rmse', [0, 0], [3, 4]) == (12.5 ** .5)


def test_nonfinite_metric_rejected():
    with pytest.raises(Blocked, match='Nonfinite'):
        metric_value('rmse', [1], [float('nan')])


def test_full_run_before_smoke_rejected(tmp_path):
    with pytest.raises(Blocked):
        dispatch(tmp_path, {}, {'action': 'run_experiment', 'arguments': {}})


def test_code_frozen_after_successful_smoke(tmp_path):
    with pytest.raises(Blocked, match='frozen'):
        dispatch(tmp_path, {'plan_accepted': True, 'smoke_passed': True},
                 {'action': 'write_experiment', 'arguments': {'code': 'print(1)'}})


def test_failed_smoke_repair_preserves_old_code(tmp_path):
    (tmp_path / 'experiment.py').write_text('print("old")')
    save(tmp_path / 'smoke/execution.json', {'returncode': 1})
    dispatch(tmp_path, {'plan_accepted': True},
             {'action': 'write_experiment', 'arguments': {'code': 'print("repaired")'}})
    assert (tmp_path / 'failed_smoke_001/experiment.py').read_text() == 'print("old")'
    assert (tmp_path / 'experiment.py').read_text() == 'print("repaired")'
    assert len(list((tmp_path / 'code_revisions').glob('*.py'))) == 1


def test_missing_info_gate_never_starts_subprocess(tmp_path, inputs, monkeypatch):
    plan, index = inputs
    save(tmp_path / 'plan.json', plan)
    save(tmp_path / 'sources/index.json', index)
    def forbidden(*args, **kwargs):
        pytest.fail('Subprocess started with incomplete evidence')
    monkeypatch.setattr('paper_to_experiment.runner.subprocess.run', forbidden)
    result = negative_control(tmp_path, 600)
    assert result['passed'] and len(result['cases']) == 3


def test_bridge_wrong_request_hash(tmp_path):
    save(tmp_path / 'state.json', {'provider': 'bridge', 'pending': str(tmp_path / 'request.json')})
    save(tmp_path / 'request.json', {'request_sha256': 'expected'})
    save(tmp_path / 'response.json', {'request_sha256': 'stale', 'action': {}})
    with pytest.raises(Blocked, match='different request'):
        respond(tmp_path, tmp_path / 'response.json')


def test_api_transport_contract(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key-not-real')
    monkeypatch.setenv('PTE_MODEL', 'test-model')
    def post(url, **kwargs):
        assert url.endswith('/chat/completions')
        assert kwargs['json']['response_format'] == {'type': 'json_object'}
        assert kwargs['headers']['Authorization'] == 'Bearer test-key-not-real'
        class Response:
            def raise_for_status(self): pass
            def json(self):
                return {'model': 'test-model', 'choices': [{'finish_reason': 'stop', 'message': {
                    'content': json.dumps({'action': 'read_sources', 'arguments': {'ids': ['p1']}, 'reason': 'inspect'})}}]}
        return Response()
    monkeypatch.setattr('paper_to_experiment.provider.requests.post', post)
    action, info = OpenAIProvider().complete([{'role': 'user', 'content': 'test'}])
    assert action['action'] == 'read_sources' and info['model'] == 'test-model'


def test_no_api_credentials_no_fallback(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(ValueError, match='requires'):
        OpenAIProvider('some-model')


def output_fixture(tmp_path):
    split = {'train_ids': ['train:1', 'train:2'], 'test_ids': ['test:1', 'test:2'], 'seed': 42, 'dataset_sha256': 'a' * 64}
    save(tmp_path / 'split.json', split)
    checks = {'finite_loss': True, 'method_identity_test': True, 'loss_equivalence_test': True,
              'initial_hash': {'baseline': 'a', 'method': 'a'}, 'final_hash': {'baseline': 'b', 'method': 'c'},
              'updates': {'baseline': 1, 'method': 1}, 'batch_order_hash': {'baseline': 'd', 'method': 'd'}}
    save(tmp_path / 'checks.json', checks)
    (tmp_path / 'predictions.csv').write_text('sample_id,y_true,baseline,method\ntest:1,0,0,0\ntest:2,1,0,1\n')
    return {'metric': 'error_rate', 'seed': 42, 'split': {'train_size': 2, 'test_size': 2}, 'mode': 'feasibility'}


def test_measure_uses_predictions_not_llm(tmp_path):
    plan = output_fixture(tmp_path)
    save(tmp_path / 'metrics.json', {'method': 9999})
    measured = measure(tmp_path, plan)
    assert measured['baseline'] == .5 and measured['method'] == 0


def test_train_test_leakage_rejected(tmp_path):
    plan = output_fixture(tmp_path)
    split = load(tmp_path / 'split.json')
    split['train_ids'][0] = 'test:1'
    save(tmp_path / 'split.json', split)
    with pytest.raises(Blocked, match='leakage'):
        measure(tmp_path, plan)


def test_unpaired_or_duplicate_test_ids_rejected(tmp_path):
    plan = output_fixture(tmp_path)
    path = tmp_path / 'predictions.csv'
    path.write_text(path.read_text().replace('test:2', 'test:1'))
    with pytest.raises(Blocked, match='IDs'):
        measure(tmp_path, plan)


def test_unequal_training_budgets_rejected(tmp_path):
    plan = output_fixture(tmp_path)
    checks = load(tmp_path / 'checks.json')
    checks['updates']['method'] = 2
    save(tmp_path / 'checks.json', checks)
    with pytest.raises(Blocked, match='budgets'):
        measure(tmp_path, plan)

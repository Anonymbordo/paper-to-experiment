import json
from pathlib import Path

from .io import digest, load, save
from .runner import bindings
from .validation import measure, require


def make_notebook(run):
    run = Path(run)
    plan = load(run / 'plan.json')
    code = (run / 'experiment.py').read_text(encoding='utf-8')
    validation = Path(__file__).with_name('validation.py').read_text(encoding='utf-8').replace('from .io import digest, load',
        'import hashlib\n\ndef digest(data):\n    return hashlib.sha256(data).hexdigest()\n\ndef load(path):\n    return json.loads(Path(path).read_text(encoding="utf-8-sig"))\n')
    cells = []
    def cell(kind, text):
        item = {'cell_type': kind, 'metadata': {}, 'source': text.splitlines(keepends=True)}
        if kind == 'code':
            item.update(execution_count=None, outputs=[])
        cells.append(item)
    cell('markdown', '# Paper to Experiment — frozen experiment replay\n\n'
         'This notebook contains the exact generated experiment and frozen plan. It repeats the experiment, '
         'not the LLM planning session. Validated locally; **not executed on hosted Colab**. '
         'The recorded device is used when available, otherwise CPU is explicitly recorded in replay metadata. '
         'No API key is needed. Run all cells. The original local metrics are not notebook outputs.\n')
    cell('code', '%pip install "numpy>=1.26,<3" "torch>=2.2,<3" "torchvision>=0.17,<1"\n')
    cell('code', 'import json, hashlib, sys, subprocess\nfrom pathlib import Path\nimport torch\n'
         'plan = json.loads(' + repr(json.dumps(plan)) + ')\n'
         'original_device = plan["config"].get("device", "cpu")\n'
         'if original_device == "cuda" and not torch.cuda.is_available():\n'
         '    plan["config"]["device"] = "cpu"\n'
         'Path("plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")\n'
         'Path("experiment.py").write_text(' + repr(code) + ', encoding="utf-8")\n'
         'Path("replay_metadata.json").write_text(json.dumps({"original_device":original_device, '
         '"replay_device":plan["config"].get("device"), "torch":torch.__version__, '
         '"original_code_sha256":' + repr(digest((run / 'experiment.py').read_bytes())) + ', '
         '"normalized_source_sha256":' + repr(digest(code.encode())) + '}), encoding="utf-8")\n')
    cell('code', '# Dataset acquisition is explicit; generated code uses only local cached data.\n'
         + plan['config'].get('colab_data_setup', '# Supply the dataset under data/ before proceeding.') + '\n')
    cell('code', 'import json\n' + validation + '\n')
    cell('code', 'for mode in ("smoke", "full"):\n'
         '    out = Path("colab_" + mode)\n    out.mkdir(exist_ok=False)\n'
         '    cmd = [sys.executable, "experiment.py", "--plan", "plan.json", "--output", str(out), "--data-dir", "data"]\n'
         '    if mode == "smoke": cmd.append("--smoke")\n'
         '    with (out/"stdout.log").open("w") as stdout, (out/"stderr.log").open("w") as stderr:\n'
         '        subprocess.run(cmd, check=True, stdout=stdout, stderr=stderr, timeout=plan["budget_seconds"])\n'
         '    measured = measure(out, plan, smoke=(mode=="smoke"))\n'
         '    (out/"metrics.json").write_text(json.dumps(measured,indent=2))\n'
         '    print(mode, measured)\n')
    save(run / 'reproduce.ipynb', {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                                  'nbformat': 4, 'nbformat_minor': 5})


def build_report(run, state):
    run = Path(run)
    plan = load(run / 'plan.json')
    execution = load(run / 'full/execution.json')
    require(execution['bindings'] == bindings(run), 'Frozen inputs changed after execution')
    metrics = measure(run / 'full', plan)
    require(metrics == load(run / 'full/metrics.json'), 'Metric artifact changed after computation')
    control = load(run / 'negative_control.json')
    require(control['passed'], 'Missing-information control failed')
    make_notebook(run)
    verdict = 'supported directionally in this one run' if metrics['method_better'] else 'NOT supported in this one run'
    lines = [f'# {plan["title"]}', '', f'Experiment type: **{plan["mode"]}**. Claim {verdict}.', '',
             '## Claim and actual measurements', '', plan['claim']['text'], '',
             f'Primary metric: `{metrics["metric"]}`; n_train={metrics["n_train"]}, n_test={metrics["n_test"]}, seed={metrics["seed"]}.', '',
             '| Arm | Measured value |', '|---|---:|',
             f'| {plan["baseline"]} | {metrics["baseline"]:.6f} |', f'| {plan["method"]} | {metrics["method"]:.6f} |', '',
             f'Method minus baseline: {metrics["difference_method_minus_baseline"]:+.6f}. '
             'Classification rates are fractions, not percentages. No statistical significance or multi-seed robustness is established.', '',
             'Metrics were recomputed by the host from `full/predictions.csv`; no LLM-authored metric values are accepted.', '',
             '## Paper-reported results (not our measurements)', '']
    def refs(items):
        return ', '.join('`' + r['source_id'] + '`' for r in items)
    for result in plan['paper_results']:
        lines.append('- ' + result['description'] + ' — ' + refs(result['evidence']))
    lines += ['', '## Protocol differences', ''] + ['- ' + d for d in plan['deviations']]
    lines += ['', '## Extraction and provenance', '', '| Category | Origin | Finding | Evidence / rationale |', '|---|---|---|---|']
    for fact in plan['facts']:
        lines.append(f'| {fact["category"]} | {fact["origin"]} | {fact["value"]} | {refs(fact.get("evidence", [])) or fact.get("reason", "")} |')
    lines += ['', 'Full exact evidence excerpts and all candidate claims: `plan.json`; source text, PDF page numbers, repository paths and hashes: `sources/index.json`.', '',
              '## Unknown / unverified', ''] + ['- ' + x['description'] + (' Resolution: ' + x['resolution'] if x.get('resolution') else '') for x in plan['unknowns']]
    lines += ['- Hosted Colab execution was not performed. The notebook embeds this exact experiment; local notebook code is syntax-checked.',
              '- Generality across unrelated papers is not experimentally established; only this demo is end-to-end validated.',
              '- Planning transport for this run: ' + state['provider'] + '. API transport requires user-provided credentials; the delivered demo used the current LLM session via a file bridge. Independent API inference is not live-validated in this environment.',
              '- Citation existence and protocol consistency are checked mechanically; scientific entailment still requires review.', '',
              '## Execution and artifacts', '', f'Validated on: `{execution["validated_on"]}`.',
              f'Elapsed experiment time: {execution["elapsed_seconds"]:.3f} seconds (ingestion/planning/download excluded).', '',
              'Actual command:', '```text', subprocess_command(execution['command']), '```', '',
              'Environment:', '```json', json.dumps(execution['environment'], indent=2), '```', '',
              'Seed/config/split: `plan.json`, `full/split.json`. Logs: `full/stdout.log`, `full/stderr.log`, `full/training.jsonl`.',
              'Metrics: `full/metrics.json`. Predictions: `full/predictions.csv`. Training checks: `full/checks.json`.',
              'Agent decisions/tool results: `trace.jsonl`, `bridge/`. Code: `experiment.py`. Replay: `reproduce.ipynb`.', '',
              '## Negative controls', '',
              'These invoke the actual pre-execution gate with a damaged plan/source bundle; no experiment process may start.', '']
    lines += ['- ' + c['case'] + ': BLOCKED — ' + c['reason'] for c in control['cases']]
    lines += ['', 'This is a deterministic safety gate within the LLM-driven agent; it is not evidence that the LLM alone detects every omission.', '']
    supplemental = run / 'supplemental_checks.json'
    if supplemental.exists():
        lines += ['## Supplemental local verification', '', 'Recorded independently of the scientific result:', '',
                  '```json', json.dumps(load(supplemental), indent=2), '```', '']
    failures = sorted(run.glob('failed_*/execution.json'))
    if failures:
        lines += ['## Preserved failed attempts', '']
        for path in failures:
            record = load(path)
            error_path = path.parent / 'stderr.log'
            tail = error_path.read_text(encoding='utf-8').strip().splitlines()[-1] if error_path.exists() else record.get('error')
            lines.append(f'- `{path.parent.name}`: return code {record["returncode"]}; {tail}')
        lines += ['', 'No successful test measurement existed before these repairs. Original logs and code/binding hashes are retained; the scientific plan was not retuned.', '']
    (run / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    manifest = {}
    for path in sorted(run.rglob('*')):
        if path.is_file() and path.suffix not in ('.pt', '.pdf') and path.name not in ('manifest.json', 'state.json', 'trace.jsonl') and 'repository' not in path.parts:
            manifest[path.relative_to(run).as_posix()] = digest(path.read_bytes())
    save(run / 'manifest.json', manifest)
    return {'report': str(run / 'REPORT.md'), 'notebook': str(run / 'reproduce.ipynb'), 'metrics': metrics}


def subprocess_command(command):
    import subprocess
    return subprocess.list2cmdline(command)

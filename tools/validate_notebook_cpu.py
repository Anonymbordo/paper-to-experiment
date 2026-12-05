"""Actually run embedded notebook setup, validation code and CPU smoke locally.

Skip only pip/data downloads (already installed/cached); do not claim hosted Colab
or the full notebook training loop was executed.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / 'artifacts/notebook_cpu_validation'
target.mkdir(parents=True, exist_ok=False)
notebook = json.loads((root / 'artifacts/demo/reproduce.ipynb').read_text(encoding='utf-8'))
os.chdir(target)
namespace = {}
exec(''.join(notebook['cells'][2]['source']), namespace)
plan = namespace['plan']
plan['config']['device'] = 'cpu'
Path('plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
exec(''.join(notebook['cells'][4]['source']), namespace)
output = target / 'smoke'
command = [sys.executable, 'experiment.py', '--plan', 'plan.json', '--output', str(output),
           '--data-dir', str(root / 'data'), '--smoke']
output.mkdir()
with (output / 'stdout.log').open('w') as stdout, (output / 'stderr.log').open('w') as stderr:
    subprocess.run(command, check=True, stdout=stdout, stderr=stderr, timeout=180)
metrics = namespace['measure'](output, plan, smoke=True)
(output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
record = {'status': 'passed', 'scope': 'embedded notebook setup + CPU smoke + embedded metric validation',
          'full_notebook_loop_executed': False, 'hosted_colab_executed': False,
          'skipped': ['pip installation (dependencies already present)', 'download (cached checksum-validated dataset)'],
          'device_override': 'cpu', 'command': command,
          'exact_experiment_matches_demo': Path('experiment.py').read_bytes() == (root / 'artifacts/demo/experiment.py').read_bytes(),
          'code_sha256': hashlib.sha256(Path('experiment.py').read_bytes()).hexdigest()}
Path('verification.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record))

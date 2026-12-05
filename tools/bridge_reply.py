"""Submit a live external LLM action to the pending mailbox; never chooses an action."""
import argparse
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / '.vendor')]
from paper_to_experiment.agent import respond
from paper_to_experiment.io import load, save

parser = argparse.ArgumentParser()
parser.add_argument('run')
parser.add_argument('action_file', help='JSON action produced by the current LLM')
args = parser.parse_args()
run = Path(args.run)
state = load(run / 'state.json')
request = load(state['pending'])
response = {'request_sha256': request['request_sha256'], 'model_identity': 'Current Codex conversation LLM; live file transport, not API',
            'action': load(args.action_file)}
path = run / 'bridge' / f'{request["step"]:03d}.submission.json'
save(path, response)
raise SystemExit(respond(run, path))

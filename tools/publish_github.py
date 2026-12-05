"""Create a private repo using an already configured Git credential helper.

Only the requested GitHub username is accepted; credential material never goes to
stdout, files, URLs, command arguments, or logs. Actual git push is a separate step.
"""
import argparse
import os
import subprocess

import requests

parser = argparse.ArgumentParser()
parser.add_argument('--owner', required=True)
parser.add_argument('--repo', default='paper-to-experiment')
args = parser.parse_args()
env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GCM_INTERACTIVE': 'never'}
credential = subprocess.run(['git', 'credential', 'fill'],
    input=f'protocol=https\nhost=github.com\nusername={args.owner}\n\n',
    capture_output=True, text=True, env=env, timeout=30)
if credential.returncode:
    raise SystemExit('No usable noninteractive Git credential. No repository created.')
fields = dict(line.split('=', 1) for line in credential.stdout.splitlines() if '=' in line)
token = fields.get('password')
if not token:
    raise SystemExit('Credential helper returned no token. No repository created.')
session = requests.Session()
session.headers.update({'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json'})
identity = session.get('https://api.github.com/user', timeout=30)
identity.raise_for_status()
if identity.json()['login'].casefold() != args.owner.casefold():
    raise SystemExit('Authenticated account does not match requested owner. No repository created.')
existing = session.get(f'https://api.github.com/repos/{args.owner}/{args.repo}', timeout=30)
if existing.status_code == 200:
    print('Existing repository:', existing.json()['html_url'])
elif existing.status_code == 404:
    response = session.post('https://api.github.com/user/repos', json={
        'name': args.repo, 'private': True, 'auto_init': False,
        'description': 'Evidence-grounded single-LLM research agent: PDF/code to real matched experiments, reports and Colab replay.'}, timeout=30)
    response.raise_for_status()
    print('Created private repository:', response.json()['html_url'])
else:
    raise SystemExit('Repository lookup failed with HTTP ' + str(existing.status_code))

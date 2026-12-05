import json
import os

import requests


class OpenAIProvider:
    """OpenAI-compatible JSON chat completion transport. No SDK/token scraping."""
    def __init__(self, model=None):
        self.model = model or os.getenv('PTE_MODEL')
        self.key = os.getenv('OPENAI_API_KEY')
        self.base = os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
        if not self.model or not self.key:
            raise ValueError('API mode requires PTE_MODEL and OPENAI_API_KEY; use bridge for an existing LLM session')

    def complete(self, messages):
        response = requests.post(self.base + '/chat/completions',
            headers={'Authorization': 'Bearer ' + self.key},
            json={'model': self.model, 'messages': messages, 'response_format': {'type': 'json_object'}}, timeout=180)
        response.raise_for_status()
        payload = response.json()
        choice = payload['choices'][0]
        if choice['finish_reason'] != 'stop':
            raise ValueError('Incomplete model response: ' + choice['finish_reason'])
        return json.loads(choice['message']['content']), {'model': payload.get('model'), 'usage': payload.get('usage')}

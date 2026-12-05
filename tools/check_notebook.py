"""Validate notebook structure and exact embedded code; no claim of Colab execution."""
import json
import ast
from pathlib import Path

run = Path('artifacts/demo')
notebook = json.loads((run / 'reproduce.ipynb').read_text(encoding='utf-8'))
assert notebook['nbformat'] == 4
checked = 0
embedded_code = None
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        clean = '\n'.join(line for line in source.splitlines() if not line.startswith('%'))
        compile(clean, f'notebook_cell_{i}', 'exec')
        tree = ast.parse(clean)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'write_text':
                receiver = node.func.value
                if isinstance(receiver, ast.Call) and receiver.args and isinstance(receiver.args[0], ast.Constant) and receiver.args[0].value == 'experiment.py':
                    embedded_code = ast.literal_eval(node.args[0])
        checked += 1
assert embedded_code == (run / 'experiment.py').read_text(encoding='utf-8'), 'Notebook experiment differs from validated artifact'
print(json.dumps({'notebook': str(run / 'reproduce.ipynb'), 'code_cells_syntax_checked': checked,
                  'hosted_colab_executed': False}))

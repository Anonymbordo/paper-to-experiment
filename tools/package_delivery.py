"""Bundle tracked source/evidence plus local model checkpoints, never data/credentials."""
import subprocess
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
result = subprocess.run(['git', '-c', 'safe.directory=' + root.as_posix(), 'ls-files', '-z'],
                        cwd=root, check=True, capture_output=True)
paths = [root / p for p in result.stdout.decode().split('\0') if p]
paths += list((root / 'artifacts/demo').glob('*/*.pt'))
destination = root / 'paper-to-experiment-delivery.zip'
with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(set(paths)):
        if path.is_file():
            archive.write(path, 'paper-to-experiment/' + path.relative_to(root).as_posix())
print(destination)
print('Files:', len(paths), 'Bytes:', destination.stat().st_size)

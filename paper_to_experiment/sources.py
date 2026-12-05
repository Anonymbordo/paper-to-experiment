"""Ingestion only; no paper-name/keyword dispatch and no upstream code execution."""
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from pypdf import PdfReader

from .io import digest, save


def download_pdf(location, target):
    if not location.startswith(('https://', 'http://')):
        shutil.copyfile(location, target)
        return str(Path(location).resolve())
    url = location
    parsed = urlparse(url)
    if parsed.hostname in ('arxiv.org', 'www.arxiv.org') and '/abs/' in parsed.path:
        url = url.replace('/abs/', '/pdf/')
    for _ in range(2):
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        if len(r.content) > 50 * 1024 * 1024:
            raise ValueError('PDF exceeds 50 MiB input limit')
        if r.content.startswith(b'%PDF'):
            target.write_bytes(r.content)
            return r.url
        # Standard scholarly metadata, not paper-specific search terms.
        match = re.search(r'<meta[^>]+name=[\"\']citation_pdf_url[\"\'][^>]+content=[\"\']([^\"\']+)', r.text, re.I)
        if not match:
            raise ValueError('Link is not a PDF and has no citation_pdf_url; supply the PDF URL')
        url = urljoin(r.url, match.group(1))
    raise ValueError('Could not resolve PDF')


def ingest(paper, repo, destination):
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    pdf = root / 'paper.pdf'
    location = download_pdf(paper, pdf)
    reader = PdfReader(pdf)
    sources = {}
    for page, obj in enumerate(reader.pages, 1):
        text = obj.extract_text() or ''
        sources[f'paper:p{page}'] = dict(kind='paper', location=location, page=page,
                                       text=text, sha256=digest(text.encode()))
    if sum(len(s['text'].strip()) for s in sources.values()) < 100:
        raise ValueError('PDF has no usable text; OCR is required. No claims may be inferred.')
    commit = None
    if repo:
        if repo.startswith(('https://', 'http://')):
            repo_root = root / 'repository'
            subprocess.run(['git', 'clone', '--depth', '1', '--', repo, str(repo_root)], check=True, timeout=180)
        else:
            repo_root = Path(repo).resolve()
        command = ['git', '-c', f'safe.directory={repo_root.as_posix()}', '-C', str(repo_root), 'rev-parse', 'HEAD']
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        commit = result.stdout.strip() if result.returncode == 0 else None
        total = 0
        for path in sorted(repo_root.rglob('*')):
            rel = path.relative_to(repo_root)
            if path.is_symlink() or any(p.startswith('.') or p in ('node_modules', '__pycache__') for p in rel.parts):
                continue
            if not path.is_file() or path.stat().st_size > 150_000:
                continue
            if path.suffix.lower() not in ('.py', '.md', '.txt', '.toml', '.yaml', '.yml', '.json', '.cfg', '.sh'):
                continue
            text = path.read_text(encoding='utf-8', errors='replace')
            total += len(text)
            if total > 2_000_000:
                raise ValueError('Repository exceeds 2 MB text budget; provide a focused local source directory')
            sources['repo:' + rel.as_posix()] = dict(kind='repo', location=repo, path=rel.as_posix(),
                                                    commit=commit, text=text, sha256=digest(text.encode()))
    result = {'paper': location, 'pdf_sha256': digest(pdf.read_bytes()), 'repo': repo,
              'repo_commit': commit, 'sources': sources}
    save(root / 'index.json', result)
    return result

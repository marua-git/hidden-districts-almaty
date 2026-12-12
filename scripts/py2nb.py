"""Собирает .ipynb из исходника в формате «percent» (# %% — код, # %% [markdown] — текст).

python scripts/py2nb.py src.py notebooks/01_clusters.ipynb
"""
import sys
from pathlib import Path

import nbformat


def convert(src: Path, dst: Path):
    cells, kind, buf = [], None, []

    def flush():
        text = '\n'.join(buf).strip('\n')
        if kind == 'md':
            text = '\n'.join(line[2:] if line.startswith('# ') else line.lstrip('#') for line in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif kind == 'code' and text.strip():
            cells.append(nbformat.v4.new_code_cell(text))

    for line in src.read_text().splitlines():
        if line.startswith('# %%'):
            flush()
            kind, buf = ('md' if '[markdown]' in line else 'code'), []
        else:
            buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nbformat.write(nb, dst)


if __name__ == '__main__':
    convert(Path(sys.argv[1]), Path(sys.argv[2]))

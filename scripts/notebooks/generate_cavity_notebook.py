#!/usr/bin/env python3
"""
generate_cavity_notebook.py
----------------------------
Converts QAPINN_LidDrivenCavity.py (with ### [NEW COLAB CELL - ...] markers)
into a proper Jupyter .ipynb notebook file.

Usage:
    python generate_cavity_notebook.py

Produces: QAPINN_LidDrivenCavity.ipynb — ready to upload and run in Google Colab.
"""

import json
import os
import re
import sys


def parse_py_to_cells(py_path):
    """
    Parse a .py file with ### [NEW COLAB CELL - MARKDOWN/CODE] markers
    into a list of (cell_type, source_lines) tuples.
    """
    with open(py_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    cells = []
    current_type = None
    current_lines = []

    marker_re = re.compile(
        r'^###\s*\[NEW\s+COLAB?\s+CELL\s*-\s*(MARKDOWN|CODE)\]', re.IGNORECASE
    )

    for line in lines:
        m = marker_re.match(line.strip())
        if m:
            # Save previous cell
            if current_type is not None and current_lines:
                cells.append((current_type, current_lines))
            current_type = m.group(1).lower()
            current_lines = []
        else:
            if current_type is not None:
                current_lines.append(line)

    # Don't forget last cell
    if current_type is not None and current_lines:
        cells.append((current_type, current_lines))

    return cells


def process_markdown_lines(lines):
    """Convert Python comment-style markdown (# prefix) to plain markdown."""
    result = []
    for line in lines:
        stripped = line.rstrip('\n')

        # Skip directive lines
        if stripped.strip() == '# %% [markdown]':
            continue

        # Strip comment prefix
        if stripped.startswith('# '):
            result.append(stripped[2:] + '\n')
        elif stripped.strip() == '#':
            result.append('\n')
        else:
            result.append(stripped + '\n')

    # Remove leading/trailing blank lines
    while result and result[0].strip() == '':
        result.pop(0)
    while result and result[-1].strip() == '':
        result.pop()
    if result and not result[-1].endswith('\n'):
        result[-1] += '\n'

    return result


def process_code_lines(lines):
    """Clean up code cell lines."""
    result = []
    for line in lines:
        stripped = line.rstrip('\n')
        # Skip cell delimiter comments like # ==================== CELL N [CODE] ====================
        if re.match(r'^#\s*=+\s*CELL\s+\d+\s*\[', stripped):
            continue
        if stripped.strip() == '# %%':
            continue
        result.append(line)

    # Remove leading blank lines
    while result and result[0].strip() == '':
        result.pop(0)
    # Remove trailing blank lines
    while result and result[-1].strip() == '':
        result.pop()

    if result and not result[-1].endswith('\n'):
        result[-1] += '\n'

    return result


def build_notebook(cells):
    """Build a Jupyter notebook JSON structure from parsed cells."""
    nb_cells = []

    for cell_type, raw_lines in cells:
        if cell_type == 'markdown':
            source = process_markdown_lines(raw_lines)
        else:
            source = process_code_lines(raw_lines)

        cell = {
            'cell_type': cell_type,
            'metadata': {},
            'source': source,
        }

        if cell_type == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []

        nb_cells.append(cell)

    notebook = {
        'nbformat': 4,
        'nbformat_minor': 0,
        'metadata': {
            'colab': {
                'provenance': [],
                'gpuType': 'T4',
                'toc_visible': True
            },
            'kernelspec': {
                'name': 'python3',
                'display_name': 'Python 3'
            },
            'language_info': {
                'name': 'python'
            },
            'accelerator': 'GPU'
        },
        'cells': nb_cells,
    }

    return notebook


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    py_path = os.path.join(script_dir, 'QAPINN_LidDrivenCavity.py')
    ipynb_path = os.path.join(script_dir, 'QAPINN_LidDrivenCavity.ipynb')

    if not os.path.exists(py_path):
        print(f"ERROR: {py_path} not found!")
        sys.exit(1)

    print(f"[READ] Reading: {py_path}")
    cells = parse_py_to_cells(py_path)
    print(f"   Found {len(cells)} cells:")
    for i, (ctype, lines) in enumerate(cells):
        preview = ''
        for line in lines[:3]:
            s = line.strip()
            if s and not s.startswith('#'):
                preview = s[:60]
                break
            elif s.startswith('# ') and not s.startswith('# =='):
                preview = s[:60]
                break
        preview_safe = preview.encode('ascii', 'replace').decode('ascii')
        print(f"   Cell {i+1:2d}: {ctype:8s} ({len(lines):3d} lines) | {preview_safe}")

    print(f"\n[BUILD] Building notebook structure...")
    notebook = build_notebook(cells)

    print(f"[WRITE] Writing: {ipynb_path}")
    with open(ipynb_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)

    file_size = os.path.getsize(ipynb_path)
    print(f"\n[OK] Notebook generated successfully!")
    print(f"   File: {ipynb_path}")
    print(f"   Size: {file_size:,} bytes ({file_size/1024:.1f} KB)")
    print(f"   Cells: {len(notebook['cells'])}")
    print(f"\n   Upload to Google Colab and run all cells to execute.")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
generate_euler_notebook.py
--------------------------
Converts QAPINN_Euler_ShockTube.py (with ### [NEW COLAB CELL - ...] markers)
into a proper Jupyter .ipynb notebook file.

Usage:
    python generate_euler_notebook.py

This reads QAPINN_Euler_ShockTube.py from the same directory and produces
QAPINN_Euler_ShockTube.ipynb — ready to upload and run in Google Colab.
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

    marker_re = re.compile(r'^###\s*\[NEW\s+COLAB?\s+CELL\s*-\s*(MARKDOWN|CODE)\]', re.IGNORECASE)

    for line in lines:
        m = marker_re.match(line.strip())
        if m:
            # Save previous cell if any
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
    """
    Convert Python comment-style markdown (# prefix) to plain markdown.
    Strips the '# %% [markdown]' header line and '# ' prefixes.
    """
    result = []
    for line in lines:
        stripped = line.rstrip('\n')

        # Skip the '# %% [markdown]' directive
        if stripped.strip() == '# %% [markdown]':
            continue

        # Strip comment prefix
        if stripped.startswith('# '):
            result.append(stripped[2:] + '\n')
        elif stripped.strip() == '#':
            result.append('\n')
        else:
            # Non-comment line in a markdown cell (shouldn't happen, but handle)
            result.append(stripped + '\n')

    # Remove leading/trailing blank lines
    while result and result[0].strip() == '':
        result.pop(0)
    while result and result[-1].strip() == '':
        result.pop()
    if result:
        result[-1] = result[-1].rstrip('\n') + '\n'

    return result


def process_code_lines(lines):
    """
    Clean up code cell lines. Strips the '# %%' directive.
    """
    result = []
    for line in lines:
        stripped = line.rstrip('\n')
        if stripped.strip() == '# %%':
            continue
        result.append(line)

    # Remove leading blank lines
    while result and result[0].strip() == '':
        result.pop(0)
    # Remove trailing blank lines
    while result and result[-1].strip() == '':
        result.pop()

    # Ensure last line ends with newline
    if result and not result[-1].endswith('\n'):
        result[-1] += '\n'

    return result


def build_notebook(cells):
    """
    Build a Jupyter notebook JSON structure from parsed cells.
    """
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
                'gpuType': 'T4'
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
    py_path = os.path.join(script_dir, 'QAPINN_Euler_ShockTube.py')
    ipynb_path = os.path.join(script_dir, 'QAPINN_Euler_ShockTube.ipynb')

    if not os.path.exists(py_path):
        print(f"ERROR: {py_path} not found!")
        sys.exit(1)

    print(f"[READ] Reading: {py_path}")
    cells = parse_py_to_cells(py_path)
    print(f"   Found {len(cells)} cells:")
    for i, (ctype, lines) in enumerate(cells):
        print(f"   Cell {i+1}: {ctype} ({len(lines)} lines)")

    print(f"\n[BUILD] Building notebook structure...")
    notebook = build_notebook(cells)

    print(f"[WRITE] Writing: {ipynb_path}")
    with open(ipynb_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)

    # Verify
    file_size = os.path.getsize(ipynb_path)
    print(f"\n[OK] Notebook generated successfully!")
    print(f"   File: {ipynb_path}")
    print(f"   Size: {file_size:,} bytes ({file_size/1024:.1f} KB)")
    print(f"   Cells: {len(notebook['cells'])}")
    print(f"\n   Upload to Google Colab and run all cells to execute.")


if __name__ == '__main__':
    main()

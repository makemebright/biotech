"""Проверка целостности и полный повтор вычислений в новой временной папке."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "amino_acids_20x20.ipynb"


def check_files():
    lines = (ROOT / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    changed = []
    for line in lines:
        expected, name = line.split("  ", 1)
        source = ROOT / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            changed.append(name)
    if changed:
        raise SystemExit("Изменены или отсутствуют файлы\n" + "\n".join(changed))
    print(f"SHA-256 совпадает для {len(lines)} файлов.", flush=True)


def execute_and_compare():
    import nbformat
    from nbclient import NotebookClient
    import numpy as np
    import pandas as pd
    from PIL import Image

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    cells = [c for c in notebook.cells if c.cell_type == "code"]
    for c in cells:
        c.outputs = []
        c.execution_count = None
    notebook.cells.append(nbformat.v4.new_code_cell("export_results('export')"))
    print(f"Запуск {len(cells)} ячеек и экспорта в отдельном ядре.", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        client = NotebookClient(
            notebook, timeout=180, kernel_name="python3", record_timing=False,
            allow_errors=False, resources={"metadata": {"path": tmp}},
        )
        # Сравниваем в том же окружении, где пользователь запустил проверку.
        client.execute(env={**os.environ, "MPLBACKEND": "Agg", "PYTHONOPTIMIZE": "0"})
        if any(c.execution_count is None for c in cells):
            raise RuntimeError("В ноутбуке остались невыполненные ячейки.")
        out = Path(tmp) / "export"
        equivalent = []
        issues = []
        for folder, suffix in [("results", ".csv"), ("figures", ".png")]:
            original = {f.name: f for f in (ROOT / folder).glob("*" + suffix)}
            repeated = {f.name: f for f in out.glob("*" + suffix)}
            if original.keys() != repeated.keys() or not original:
                raise RuntimeError(f"Состав папки {folder} отличается от результатов запуска.")
            for name in sorted(original):
                before, after = original[name], repeated[name]
                if suffix == ".png":
                    with Image.open(before) as a, Image.open(after) as b:
                        if not np.array_equal(np.asarray(a.convert("RGBA")), np.asarray(b.convert("RGBA"))):
                            issues.append(name)
                            print(f"{name} — рисунок отличается, проверьте версии и шрифты.")
                        else:
                            print(f"{name} — совпадают все пиксели.")
                elif before.read_bytes() == after.read_bytes():
                    print(f"{name} — побайтное совпадение.")
                else:
                    try:
                        pd.testing.assert_frame_equal(
                            pd.read_csv(before), pd.read_csv(after), check_dtype=False,
                            check_exact=False, atol=1e-11, rtol=1e-11,
                        )
                    except AssertionError:
                        issues.append(name)
                        print(f"{name} — значения не совпадают.")
                    else:
                        equivalent.append(name)
                        print(f"{name} — запись отличается, значения совпадают с допуском 1e-11.")
    if issues:
        raise SystemExit("Расхождения в файлах " + ", ".join(issues))
    if equivalent:
        print("Проверка значений успешна. Часть CSV отличается в байтовом представлении.")
    else:
        print("Все CSV совпали побайтно, все PNG совпали попиксельно.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hashes-only", action="store_true",
                        help="Только проверка сохранённых файлов. Требуется лишь Python.")
    options = parser.parse_args()
    check_files()
    if not options.hashes_only:
        print(f"Python {sys.version.split()[0]}")
        execute_and_compare()


if __name__ == "__main__":
    main()

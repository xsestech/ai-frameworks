from pathlib import Path
from time import perf_counter

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = Path(__file__).parent.resolve() / "notebooks"


def execute(path: Path) -> None:
    print(f"Выполняется {path.name}", flush=True)
    start = perf_counter()
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=1200, kernel_name="python3", record_timing=False)
    client.execute(cwd=str(path.parent))
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Готово за {perf_counter() - start:.1f} с", flush=True)


if __name__ == "__main__":
    for lab in sorted(NOTEBOOKS.glob("lab*.ipynb")):
        execute(lab)
    execute(NOTEBOOKS / "comparison.ipynb")

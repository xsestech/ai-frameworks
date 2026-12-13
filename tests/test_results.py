from pathlib import Path

import nbformat
import numpy as np
import pytest

from business_ml.config import StudyConfig, Task
from business_ml.data import ROOT, load_customers
from business_ml.experiment import (
    BASE,
    CLASS_METRICS,
    CUSTOM,
    CUSTOM_TUNED,
    REG_METRICS,
    TIMINGS,
    TUNED,
    collect,
)


@pytest.mark.parametrize("task", Task)
def test_all_models_have_comparable_results(task):
    frame = collect(task)
    assert len(frame) == 20
    columns = CLASS_METRICS if task == Task.CLASSIFICATION else REG_METRICS
    assert np.isfinite(frame[columns + TIMINGS].values).all()
    assert (frame[TIMINGS] >= 0).all().all()
    for _, group in frame.groupby(level="Модель"):
        models = group.droplevel("Модель")
        for library, custom in [(BASE, CUSTOM), (TUNED, CUSTOM_TUNED)]:
            for column in ["Признаки", "Параметры"]:
                assert models.loc[library, column] == models.loc[custom, column]
    if task == Task.CLASSIFICATION:
        labels = load_customers(StudyConfig()).test.y
        assert (frame["TP"] + frame["FN"] == labels.sum()).all()
        assert (frame["TN"] + frame["FP"] == len(labels) - labels.sum()).all()
        assert ((frame[columns] >= 0) & (frame[columns] <= 1)).all().all()
    else:
        assert (frame["RMSE"] >= frame["MAE"]).all()


def test_notebook_set():
    directory = ROOT / "notebooks"
    assert len(list(directory.glob("lab*.ipynb"))) == 5
    assert (directory / "comparison.ipynb").is_file()


@pytest.mark.parametrize("path", sorted((ROOT / "notebooks").glob("*.ipynb")), ids=lambda p: p.stem)
def test_notebook_is_executed_and_explained(path: Path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    execution_count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            execution_count += 1
            assert index > 0 and notebook.cells[index - 1].cell_type == "markdown"
            assert notebook.cells[index - 1].source.strip()
            assert cell.execution_count == execution_count
            assert all(output.output_type != "error" for output in cell.outputs)
    assert execution_count > 0

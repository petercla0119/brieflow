"""pool_dataset reads per-well parquets whose types disagree (port of upstream #295)."""

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from workflow.lib.shared.parquet_io import pool_dataset  # noqa: E402


@pytest.fixture
def wells(tmp_path):
    """A zero-cell well of all-null columns first (it sets a plain dataset's schema), then int64 and double wells."""
    tables = [
        pa.table({"gene": pa.array([], pa.null()), "tile": pa.array([], pa.null())}),
        pa.table({"gene": ["A", "B"], "tile": pa.array([1, 2], pa.int64())}),
        pa.table({"gene": ["C"], "tile": pa.array([3.5], pa.float64())}),
    ]
    paths = []
    for i, t in enumerate(tables):
        p = tmp_path / f"well{i}.parquet"
        pq.write_table(t, p)
        paths.append(p)
    return paths


def test_pool_dataset_unifies_disagreeing_well_schemas(wells):
    table = pool_dataset(wells).to_table()
    assert table.num_rows == 3
    assert table.schema.field("tile").type == pa.float64()
    assert sorted(table.column("gene").to_pylist()) == ["A", "B", "C"]


def test_plain_dataset_read_fails_on_the_same_wells(wells):
    with pytest.raises((pa.ArrowInvalid, pa.ArrowNotImplementedError)):
        ds.dataset([str(p) for p in wells], format="parquet").to_table()


def test_read_feature_matrix_stacks_files_in_order(tmp_path):
    from workflow.lib.shared.parquet_io import read_feature_matrix

    a = pa.table(
        {
            "f1": pa.array([1, 2], pa.int64()),
            "f2": pa.array([0.5, 1.5]),
            "m": ["x", "y"],
        }
    )
    b = pa.table({"f1": pa.array([3.0]), "f2": pa.array([2.5]), "m": ["z"]})
    pq.write_table(a, tmp_path / "a.parquet")
    pq.write_table(b, tmp_path / "b.parquet")
    X = read_feature_matrix(
        [tmp_path / "a.parquet", tmp_path / "b.parquet"], ["f2", "f1"]
    )
    assert X.dtype.name == "float32"
    assert X.tolist() == [[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]]

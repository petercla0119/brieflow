"""add_filenames builds HCS-nested zarr paths for both well conventions (port of upstream #249)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (_REPO_ROOT, _REPO_ROOT / "workflow"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib.aggregate.montage_utils import add_filenames  # noqa: E402


def _cells(wells):
    return pd.DataFrame(
        {"plate": [4] * len(wells), "well": wells, "tile": [12] * len(wells)}
    )


def test_zarr_paths_split_alphanumeric_and_phenix_wells():
    out = add_filenames(_cells(["A1", "r02c05"]), Path("/root"), img_fmt="zarr")
    a1, phenix = out["image_path"].tolist()
    assert a1.startswith("/root/phenotype/aligned_4.zarr/A/1/12")
    assert phenix.startswith("/root/phenotype/aligned_4.zarr/r02/c05/12")


def test_zarr_path_rejects_unknown_well_convention():
    with pytest.raises(ValueError):
        add_filenames(_cells(["X"]), Path("/root"), img_fmt="zarr")

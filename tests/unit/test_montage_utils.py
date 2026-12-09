"""add_filenames builds HCS-nested zarr paths for both well conventions (port of upstream #249)."""

import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

_REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (_REPO_ROOT, _REPO_ROOT / "workflow"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib.aggregate.montage_utils import add_filenames, grid_view  # noqa: E402
from lib.external.cp_emulator import subimage  # noqa: E402
from lib.shared.image_io import read_image  # noqa: E402
from lib.shared.rule_utils import get_montage_inputs  # noqa: E402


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


def _write_tile(path, shape=(1, 2, 1, 64, 64), chunks=(1, 2, 1, 16, 16)):
    """Production layout: TCZYX level-0 array "0", 16 x 16 chunks, distinct values per pixel."""
    root = zarr.open_group(str(path), mode="w")
    arr = root.create_array("0", shape=shape, chunks=chunks, dtype="uint16")
    arr[:] = np.arange(np.prod(shape), dtype="uint16").reshape(shape)
    return path


def test_grid_view_crops_match_full_read_including_zero_padded_edges(tmp_path):
    tile = str(_write_tile(tmp_path / "t.zarr"))
    bounds = [
        (20, 20, 36, 36),
        (-5, 52, 11, 68),
    ]  # interior, and one past two tile edges
    expected = np.stack([subimage(read_image(tile), b, pad=0) for b in bounds])
    out = grid_view(filenames=[tile, tile], bounds=bounds, padding=0)
    assert out.shape == (2, 2, 16, 16)
    np.testing.assert_array_equal(out, expected)


def test_grid_view_reads_only_the_chunks_a_crop_touches(tmp_path):
    tile = _write_tile(tmp_path / "t.zarr")
    # corrupt every chunk except (0, 0); a full-tile read can no longer decode the array
    for f in (tile / "0" / "c").rglob("*"):
        if f.is_file() and f.relative_to(tile / "0" / "c").parts[-2:] != ("0", "0"):
            f.write_bytes(b"not a chunk")
    out = grid_view(filenames=[str(tile)], bounds=[(2, 2, 10, 10)], padding=0)
    assert out.shape == (1, 2, 8, 8)


class _Checkpoint:
    def __init__(self, out_dir):
        self._out = SimpleNamespace(output=[str(out_dir)])

    def get(self, **wildcards):
        return self._out


def test_montage_inputs_parse_gene_names_containing_g_dash_and_underscores(tmp_path):
    genes = ["['IFNG-AS1', 'IFNG-AS1']", "INTERGENIC_CONTROL_chr10_1", "TARDBP"]
    for g in genes:
        (tmp_path / f"G-{g}_SG-ACGTACGTACGT__montage_data.tsv").touch()
    out = get_montage_inputs(
        _Checkpoint(tmp_path),
        "m/{cell_class}/{gene}/{sgrna}/.crop_done",
        None,
        ["_"],
        "all",
    )
    assert sorted(out) == sorted(f"m/all/{g}/ACGTACGTACGT/.crop_done" for g in genes)

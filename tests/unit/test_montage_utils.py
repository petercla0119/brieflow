"""Montage helpers: zarr path building, chunk-sliced crop reads, and montage-data filename parsing."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile
import zarr

_REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (_REPO_ROOT, _REPO_ROOT / "workflow"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib.aggregate.montage_utils import (  # noqa: E402
    add_filenames,
    add_rect_bounds,
    extract_cell_crops,
    grid_view,
    read_crop,
)
from lib.external.cp_emulator import subimage  # noqa: E402
from lib.shared.file_utils import get_hcs_nested_path  # noqa: E402
from lib.shared.image_io import (  # noqa: E402
    open_zarr_image,
    read_image,
    squeeze_ome_dims,
)
from lib.shared.rule_utils import get_montage_inputs  # noqa: E402


# --------------------------------------------------------------------------- helpers


def _write_tile(path, shape=(1, 2, 1, 64, 64), chunks=None, dtype="uint16", ds="0"):
    """OME-Zarr-like store: one level-0 array with a distinct value per pixel."""
    chunks = chunks or tuple(1 if s == 1 else min(s, 16) for s in shape[:-2]) + (16, 16)
    root = zarr.open_group(str(path), mode="w")
    arr = root.create_array(ds, shape=shape, chunks=chunks, dtype=dtype)
    arr[:] = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    if ds != "0":
        root.attrs["multiscales"] = [{"datasets": [{"path": ds}]}]
    return Path(path)


def _expected(path, bounds, pad=0):
    """The pre-change behavior: decode the whole tile, then cut the box."""
    return subimage(read_image(path), bounds, pad=pad)


def _corrupt_chunks_except(tile, keep, ds="0"):
    """Overwrite every chunk file whose (y, x) chunk index is not in `keep`."""
    croot = tile / ds / "c"
    for f in croot.rglob("*"):
        if (
            f.is_file()
            and tuple(int(i) for i in f.relative_to(croot).parts[-2:]) not in keep
        ):
            f.write_bytes(b"not a chunk")


# --------------------------------------------------------------------------- add_filenames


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


# --------------------------------------------------------------------------- read_crop / grid_view


@pytest.mark.parametrize(
    "bounds",
    [
        pytest.param((20, 20, 28, 28), id="inside-one-chunk"),
        pytest.param((10, 10, 40, 40), id="across-four-chunks"),
        pytest.param((14, 0, 18, 64), id="full-width-strip"),
        pytest.param((-5, -7, 11, 9), id="past-top-left"),
        pytest.param((50, 52, 70, 72), id="past-bottom-right"),
        pytest.param((-5, 52, 11, 68), id="past-top-and-right"),
        pytest.param((0, 0, 64, 64), id="whole-tile"),
        pytest.param((-38, -38, 42, 42), id="cell-at-the-corner"),
    ],
)
def test_read_crop_matches_full_tile_read(tmp_path, bounds):
    tile = _write_tile(tmp_path / "t.zarr")
    out = read_crop(str(tile), bounds)
    i0, j0, i1, j1 = bounds
    assert out.shape == (2, i1 - i0, j1 - j0)
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out, _expected(tile, bounds))


def test_read_crop_padding_matches_full_tile_read(tmp_path):
    tile = _write_tile(tmp_path / "t.zarr")
    for bounds in [(20, 20, 28, 28), (0, 0, 8, 8), (56, 56, 64, 64)]:
        out = read_crop(str(tile), bounds, padding=5)
        assert out.shape == (2, 18, 18)
        np.testing.assert_array_equal(out, _expected(tile, bounds, pad=5))


@pytest.mark.parametrize(
    "shape,expected_ndim",
    [
        pytest.param((1, 3, 1, 48, 48), 3, id="TCZYX-multichannel"),
        pytest.param((1, 1, 1, 48, 48), 2, id="TCZYX-single-channel"),
        pytest.param((3, 1, 48, 48), 3, id="legacy-CZYX"),
        pytest.param((48, 48), 2, id="YX"),
    ],
)
def test_read_crop_handles_every_squeezed_layout(tmp_path, shape, expected_ndim):
    tile = _write_tile(tmp_path / "t.zarr", shape=shape)
    bounds = (10, 12, 30, 34)
    out = read_crop(str(tile), bounds)
    assert out.ndim == expected_ndim and out.shape[-2:] == (20, 22)
    np.testing.assert_array_equal(out, _expected(tile, bounds))


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32"])
def test_read_crop_preserves_dtype(tmp_path, dtype):
    tile = _write_tile(tmp_path / "t.zarr", dtype=dtype)
    out = read_crop(str(tile), (3, 3, 9, 9))
    assert out.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(out, _expected(tile, (3, 3, 9, 9)))


def test_read_crop_follows_multiscales_dataset_path(tmp_path):
    tile = _write_tile(tmp_path / "t.zarr", ds="s0")
    # a decoy "0" array with different data must be ignored
    zarr.open_group(str(tile), mode="a").create_array(
        "0", shape=(1, 2, 1, 64, 64), dtype="uint16", fill_value=7
    )
    out = read_crop(str(tile), (5, 5, 15, 15))
    np.testing.assert_array_equal(
        out, zarr.open_group(str(tile))["s0"][0, :, 0, 5:15, 5:15]
    )


def test_read_crop_accepts_zarr_json_sentinel_path(tmp_path):
    tile = _write_tile(tmp_path / "t.zarr")
    np.testing.assert_array_equal(
        read_crop(str(tile / "zarr.json"), (1, 1, 5, 5)), _expected(tile, (1, 1, 5, 5))
    )


def test_read_crop_missing_store_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_crop(str(tmp_path / "absent.zarr"), (0, 0, 4, 4))


def test_read_crop_tiff_matches_full_read(tmp_path):
    img = np.arange(2 * 40 * 40, dtype="uint16").reshape(2, 40, 40)
    tif = tmp_path / "t.tiff"
    tifffile.imwrite(tif, img)
    for bounds in [(5, 5, 15, 15), (-3, 30, 7, 44)]:
        np.testing.assert_array_equal(
            read_crop(str(tif), bounds), subimage(img, bounds)
        )


def test_grid_view_stacks_crops_in_input_order(tmp_path):
    tiles = [str(_write_tile(tmp_path / f"t{i}.zarr")) for i in range(2)]
    bounds = [(20, 20, 36, 36), (-5, 52, 11, 68)]
    out = grid_view(filenames=tiles, bounds=bounds, padding=0)
    assert out.shape == (2, 2, 16, 16)
    np.testing.assert_array_equal(
        out, np.stack([_expected(t, b) for t, b in zip(tiles, bounds)])
    )


def test_grid_view_reads_only_the_chunks_a_crop_touches(tmp_path):
    tile = _write_tile(tmp_path / "t.zarr")
    _corrupt_chunks_except(tile, keep={(0, 0)})
    out = grid_view(filenames=[str(tile)], bounds=[(2, 2, 10, 10)], padding=0)
    assert out.shape == (1, 2, 8, 8)


def test_crop_across_a_chunk_boundary_reads_only_those_chunks(tmp_path):
    tile = _write_tile(tmp_path / "t.zarr")
    expected = _expected(tile, (10, 12, 22, 20))  # chunk rows 0-1, chunk col 0-1
    _corrupt_chunks_except(tile, keep={(0, 0), (0, 1), (1, 0), (1, 1)})
    np.testing.assert_array_equal(read_crop(str(tile), (10, 12, 22, 20)), expected)


def test_open_zarr_image_is_lazy_and_squeeze_matches_read_image(tmp_path):
    tile = _write_tile(tmp_path / "t.zarr")
    lazy = open_zarr_image(tile)
    assert isinstance(lazy, zarr.Array) and lazy.shape == (1, 2, 1, 64, 64)
    np.testing.assert_array_equal(squeeze_ome_dims(lazy[:]), read_image(tile))


# --------------------------------------------------------------------------- extract_cell_crops end to end


def test_extract_cell_crops_over_hcs_layout_matches_full_reads(tmp_path):
    """add_filenames -> extract_cell_crops, as generate_montage runs it, on an HCS-nested store."""
    for well, tile in [("A1", 3), ("B2", 7)]:
        loc = {"plate": 1, "row": well[0], "col": well[1:], "tile": tile}
        sentinel = tmp_path / "phenotype" / get_hcs_nested_path(loc, "aligned")
        assert (
            sentinel.name == "zarr.json"
        )  # image_path points at the sentinel, as in production
        _write_tile(sentinel.parent)
    cells = pd.DataFrame(
        {
            "plate": [1, 1, 1, 1],
            "well": ["A1", "B2", "A1", "B2"],
            "tile": [3, 7, 3, 7],
            "i_0": [30, 2, 60, 33],  # two of four reach past an edge
            "j_0": [30, 33, 5, 61],
        }
    )
    cells = add_filenames(cells, tmp_path, img_fmt="zarr")
    out = extract_cell_crops(cells, num_cells=3, cell_size=4)
    assert out.shape == (3, 2, 8, 8)  # num_cells caps at the first three rows
    bounded = add_rect_bounds(
        cells.head(3), width=4, ij=["i_0", "j_0"], bounds_col="bounds"
    )
    expected = np.stack(
        [_expected(p, b) for p, b in zip(bounded["image_path"], bounded["bounds"])]
    )
    np.testing.assert_array_equal(out, expected)


# --------------------------------------------------------------------------- get_montage_inputs


class _Checkpoint:
    def __init__(self, out_dir):
        self._out = SimpleNamespace(output=[str(out_dir)])

    def get(self, **wildcards):
        return self._out


def _touch_groups(d, genes, sgrna="ACGTACGTACGT"):
    for g in genes:
        (d / f"G-{g}_SG-{sgrna}__montage_data.tsv").touch()


def test_montage_inputs_parse_gene_names_containing_g_dash_and_underscores(tmp_path):
    genes = [
        "['IFNG-AS1', 'IFNG-AS1']",
        "INTERGENIC_CONTROL_chr10_1",
        "TARDBP",
        "[]",
        "G-ALPHA",
    ]
    _touch_groups(tmp_path, genes)
    out = get_montage_inputs(
        _Checkpoint(tmp_path),
        "m/{cell_class}/{gene}/{sgrna}/.crop_done",
        None,
        ["_"],
        "all",
    )
    assert sorted(out) == sorted(f"m/all/{g}/ACGTACGTACGT/.crop_done" for g in genes)


def test_montage_inputs_empty_checkpoint_gives_no_targets(tmp_path):
    assert (
        get_montage_inputs(
            _Checkpoint(tmp_path), "m/{gene}/{sgrna}", "o/{gene}", ["DAPI"], "all"
        )
        == []
    )


def test_montage_inputs_tiff_mode_expands_channels_and_adds_one_overlay(tmp_path):
    _touch_groups(tmp_path, ["TARDBP"])
    out = get_montage_inputs(
        _Checkpoint(tmp_path),
        "m/{cell_class}/{gene}/{sgrna}__{channel}.png",
        "m/{cell_class}/{gene}/{sgrna}__overlay.tiff",
        ["DAPI", "TDP43"],
        "all",
    )
    assert out == [
        "m/all/TARDBP/ACGTACGTACGT__DAPI.png",
        "m/all/TARDBP/ACGTACGTACGT__TDP43.png",
        "m/all/TARDBP/ACGTACGTACGT__overlay.tiff",
    ]


def test_montage_inputs_ignore_non_tsv_files(tmp_path):
    _touch_groups(tmp_path, ["TARDBP"])
    (tmp_path / "notes.txt").touch()
    out = get_montage_inputs(
        _Checkpoint(tmp_path), "m/{gene}/{sgrna}", None, ["_"], "all"
    )
    assert out == ["m/TARDBP/ACGTACGTACGT"]

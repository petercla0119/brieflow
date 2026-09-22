"""Pin the merge stitch path on OME-Zarr tiles and masks (issue #73).

``lib/merge/stitch.py`` loads every tile and every mask with
``skimage.io.imread``.  That works for flat TIFFs and blows up on a zarr store,
which is a *directory*.  Two failure modes follow:

* ``assemble_stitched_masks`` raises -- and the calling script catches the
  exception, substitutes an all-zero mask and exits 0.
* ``load_aligned_tiff`` swallows the exception itself and returns ``None``,
  so tiles are silently dropped from the stitched image.

The fix is to route both through ``lib.shared.image_io.read_image``, which
already understands ``.zarr`` directories and the ``zarr.json`` sentinel.  The
tests below fix that behaviour as a contract rather than an implementation, and
cover the edges a naive swap gets wrong: all-background label stores (which
write *no* chunk files at all), singleton channel dims, uint16 vs uint32
labels, non-square tiles, and global cell-id renumbering across tiles.

Fixtures are tiny synthetic stores written with the repo's own ``save_image``,
so the on-disk layout matches what segmentation actually produces.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tifffile import imwrite as tiff_imwrite

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workflow"))
from lib.shared.file_utils import get_hcs_nested_path  # noqa: E402
from lib.shared.image_io import read_image, save_image  # noqa: E402
from lib.merge.stitch import (  # noqa: E402
    assemble_aligned_tiff_well,
    assemble_stitched_masks,
    extract_cell_positions_from_stitched_mask,
    load_aligned_tiff,
)

WELL = "A1"
ROW, COL, PLATE = "A", 1, 4


def _label_path(root, tile, name="nuclei"):
    loc = {"plate": PLATE, "row": ROW, "col": COL, "tile": tile}
    return str(Path(root) / get_hcs_nested_path(loc, name, subdirectory="labels"))


def _image_path(root, tile):
    loc = {"plate": PLATE, "row": ROW, "col": COL, "tile": tile}
    return str(Path(root) / get_hcs_nested_path(loc, "aligned"))


def _blobs(h=16, w=16, n=3, dtype=np.uint32):
    """`n` disjoint 2x2 objects labelled 1..n, the rest background."""
    a = np.zeros((h, w), dtype=dtype)
    for i in range(n):
        a[2 * i : 2 * i + 2, 0:2] = i + 1
    return a


def _write_label(root, tile, arr, name="nuclei"):
    p = _label_path(root, tile, name)
    save_image(arr, p, is_label=True)
    return p


def _write_tile_image(root, tile, arr):
    p = _image_path(root, tile)
    save_image(arr, p)
    return p


def _four_tile_well(root, dtype=np.uint32, n=3):
    """Four 16x16 label tiles laid out as a 2x2 grid on a 32x32 canvas."""
    offsets = {0: [0, 0], 1: [0, 16], 2: [16, 0], 3: [16, 16]}
    mask_files = {t: _write_label(root, t, _blobs(n=n, dtype=dtype)) for t in offsets}
    shifts = {f"{WELL}/{t}": xy for t, xy in offsets.items()}
    return mask_files, shifts, offsets


# ---------------------------------------------------------------------------
# read_image contract the fix leans on
# ---------------------------------------------------------------------------


def test_read_image_reads_a_label_store(tmp_path):
    p = _write_label(tmp_path, 22, _blobs())

    arr = read_image(p)

    assert arr.shape == (16, 16)
    assert arr.dtype == np.uint32
    assert sorted(np.unique(arr).tolist()) == [0, 1, 2, 3]


def test_all_background_label_store_writes_no_chunks_but_reads_as_zeros(tmp_path):
    """An all-background mask is a real, common output.  zarr v3 skips chunks
    that equal the fill value, so the store on disk is metadata only -- any
    "does this mask have data?" check based on file count or directory size
    reports it as missing."""
    p = _write_label(tmp_path, 0, np.zeros((16, 16), dtype=np.uint32))

    chunk_files = [f.name for f in Path(p, "0").iterdir()]
    assert chunk_files == ["zarr.json"], (
        f"expected a chunkless store, got {chunk_files}"
    )

    arr = read_image(p)
    assert arr.shape == (16, 16)
    assert arr.dtype == np.uint32
    assert arr.max() == 0
    assert Path(p).exists(), "the store directory must satisfy the exists() guard"


def test_read_image_squeezes_a_singleton_channel_dim(tmp_path):
    """A (1, Y, X) label array round-trips as 2-D; the per-tile loop in
    assemble_stitched_masks does no squeezing of its own."""
    p = _write_label(tmp_path, 5, _blobs()[np.newaxis, ...])

    assert read_image(p).shape == (16, 16)


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
def test_read_image_preserves_label_dtype(tmp_path, dtype):
    p = _write_label(tmp_path, 9, _blobs(dtype=dtype))

    assert read_image(p).dtype == dtype


# ---------------------------------------------------------------------------
# assemble_stitched_masks
# ---------------------------------------------------------------------------


def test_assemble_stitched_masks_reads_zarr_tiles(tmp_path):
    mask_files, shifts, _ = _four_tile_well(tmp_path)

    stitched = assemble_stitched_masks(mask_files, shifts, WELL)

    assert stitched.shape == (32, 32)


def test_assemble_stitched_masks_is_not_silently_empty(tmp_path):
    """The regression that defines issue #73: with four real masks on disk the
    stitch must produce cells.  A zero mask plus exit 0 is the bug."""
    mask_files, shifts, _ = _four_tile_well(tmp_path)

    stitched, cell_id_mapping = assemble_stitched_masks(
        mask_files, shifts, WELL, return_cell_mapping=True
    )

    assert stitched.max() > 0, "stitched mask is empty -- the silent-success bug"
    assert len(cell_id_mapping) == 12
    assert np.count_nonzero(stitched) == 12 * 4  # 12 objects, 2x2 px each


def test_global_cell_ids_do_not_collide_across_tiles(tmp_path):
    """Every tile labels its cells 1..3.  After renumbering, the 12 cells must
    be distinct and each must trace back to its own tile."""
    mask_files, shifts, offsets = _four_tile_well(tmp_path)

    stitched, cell_id_mapping = assemble_stitched_masks(
        mask_files, shifts, WELL, return_cell_mapping=True
    )

    labels = set(np.unique(stitched).tolist()) - {0}
    assert len(labels) == 12
    assert labels == set(cell_id_mapping)
    assert len(set(cell_id_mapping.values())) == 12  # no (tile, cell) pair reused

    for global_id, (tile_id, original_id) in cell_id_mapping.items():
        assert original_id in (1, 2, 3)
        ys, xs = np.nonzero(stitched == global_id)
        oy, ox = offsets[tile_id]
        assert ys.min() >= oy and ys.max() < oy + 16, (
            f"cell {global_id} mapped to tile {tile_id} but sits outside its box"
        )
        assert xs.min() >= ox and xs.max() < ox + 16


def test_all_background_tile_does_not_break_the_well(tmp_path):
    """The chunkless store is the *first* entry, so it also drives tile-size
    auto-detection.  Skipping or failing on it loses the whole well."""
    empty = _write_label(tmp_path, 0, np.zeros((16, 16), dtype=np.uint32))
    mask_files = {0: empty}
    offsets = {0: [0, 0], 1: [0, 16], 2: [16, 0], 3: [16, 16]}
    for t in (1, 2, 3):
        mask_files[t] = _write_label(tmp_path, t, _blobs())
    shifts = {f"{WELL}/{t}": xy for t, xy in offsets.items()}

    stitched, cell_id_mapping = assemble_stitched_masks(
        mask_files, shifts, WELL, return_cell_mapping=True
    )

    assert stitched.shape == (32, 32), "tile size detected from the empty tile"
    assert len(cell_id_mapping) == 9
    assert {t for t, _ in cell_id_mapping.values()} == {1, 2, 3}


def test_non_square_tiles_keep_height_and_width_straight(tmp_path):
    p = _write_label(tmp_path, 0, _blobs(h=16, w=24))

    stitched = assemble_stitched_masks({0: p}, {f"{WELL}/0": [0, 0]}, WELL)

    assert stitched.shape == (16, 24)


def test_uint16_labels_stitch_without_losing_ids(tmp_path):
    mask_files, shifts, _ = _four_tile_well(tmp_path, dtype=np.uint16)

    stitched, cell_id_mapping = assemble_stitched_masks(
        mask_files, shifts, WELL, return_cell_mapping=True
    )

    assert len(cell_id_mapping) == 12
    assert stitched.dtype == np.uint32


def test_tiles_missing_from_shifts_are_still_skipped(tmp_path):
    """Existing behaviour: a tile with no shift entry contributes nothing."""
    mask_files, shifts, _ = _four_tile_well(tmp_path)
    shifts.pop(f"{WELL}/3")

    _, cell_id_mapping = assemble_stitched_masks(
        mask_files, shifts, WELL, return_cell_mapping=True
    )

    assert {t for t, _ in cell_id_mapping.values()} == {0, 1, 2}


# ---------------------------------------------------------------------------
# End to end: mask -> positions
# ---------------------------------------------------------------------------


def test_cell_positions_are_extracted_from_zarr_masks(tmp_path):
    mask_files, shifts, _ = _four_tile_well(tmp_path)
    metadata = pd.DataFrame(
        {
            "tile": [0, 1, 2, 3],
            "x_pos": [0.0, 1.0, 2.0, 3.0],
            "y_pos": [0.0, 1.0, 2.0, 3.0],
        }
    )

    stitched, cell_id_mapping = assemble_stitched_masks(
        mask_files, shifts, WELL, return_cell_mapping=True
    )
    positions = extract_cell_positions_from_stitched_mask(
        stitched_mask=stitched,
        well=WELL,
        plate=str(PLATE),
        tile_metadata=metadata,
        shifts=shifts,
        cell_id_mapping=cell_id_mapping,
        data_type="phenotype",
    )

    assert len(positions) == 12, "zero cell positions is the reported symptom"
    assert set(positions["mapping_method"]) == {"preserved_mapping"}
    assert sorted(positions["tile"].unique().tolist()) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# load_aligned_tiff / stitched image path
# ---------------------------------------------------------------------------


def _two_channel(tile):
    return np.stack(
        [
            np.full((16, 16), 100 + tile, dtype=np.uint16),
            np.full((16, 16), 200 + tile, dtype=np.uint16),
        ]
    )


def test_load_aligned_tiff_reads_a_zarr_sentinel(tmp_path):
    """It returns None on any failure, so a zarr input degrades to a dropped
    tile rather than an error."""
    p = _write_tile_image(tmp_path, 22, _two_channel(22))

    arr = load_aligned_tiff(p, channel=1)

    assert arr is not None, "returned None -- the tile is silently dropped"
    assert arr.shape == (16, 16)
    assert arr.dtype == np.uint16
    assert (arr == 222).all()


def test_load_aligned_tiff_channel_selection_survives(tmp_path):
    p = _write_tile_image(tmp_path, 7, _two_channel(7))

    first, clamped = load_aligned_tiff(p, channel=0), load_aligned_tiff(p, channel=5)

    assert first is not None and clamped is not None
    assert (first == 107).all()
    # out-of-range channel clamps to the last one (existing behaviour)
    assert (clamped == 207).all()


def test_load_aligned_tiff_on_single_channel_zarr_returns_2d(tmp_path):
    p = _write_tile_image(tmp_path, 8, np.full((16, 16), 42, dtype=np.uint16))

    arr = load_aligned_tiff(p, channel=0)

    assert arr is not None
    assert arr.shape == (16, 16)
    assert (arr == 42).all()


def test_load_aligned_tiff_flat_tiff_unchanged(tmp_path):
    p = tmp_path / "P-4_W-A1_T-0__aligned.tiff"
    tiff_imwrite(str(p), _two_channel(0))

    assert (load_aligned_tiff(str(p), channel=1) == 200).all()
    assert load_aligned_tiff(str(p), channel=0).shape == (16, 16)


def test_assemble_aligned_tiff_well_from_zarr_tiles(tmp_path):
    offsets = {0: [0, 0], 1: [0, 16]}
    tile_files = {t: _write_tile_image(tmp_path, t, _two_channel(t)) for t in offsets}
    shifts = {f"{WELL}/{t}": xy for t, xy in offsets.items()}

    stitched = assemble_aligned_tiff_well(tile_files, shifts, WELL, channel=0)

    assert stitched.shape == (16, 32)
    assert stitched[0, 0] == 100
    assert stitched[0, 16] == 101

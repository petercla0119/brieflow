"""Pin ``files_to_tile_mapping`` on OME-Zarr HCS paths (issue #73).

The merge stitch script builds both its tile lookup and its mask lookup with
``files_to_tile_mapping``.  That helper routes through ``parse_filename``, which
only understands flat TIFF names (``P-4_W-A1_T-0__aligned.tiff``).  Zarr inputs
are HCS-nested *directories*, so nothing parses, the mapping comes back ``{}``,
``scripts/merge/stitch.py`` takes its "No mask files available" branch, writes an
empty cell-positions parquet and exits 0.  Zero cells, green pipeline.

Two path shapes reach the helper, both produced by ``get_hcs_nested_path``
(there is no cycle level -- align/segment for sbs and phenotype all use the
plain ``_tile`` location dict):

    image sentinel   <root>/aligned_<plate>.zarr/<row>/<col>/<tile>/zarr.json
    label store      <root>/aligned_<plate>.zarr/<row>/<col>/<tile>/labels/<name>

The tile id sits at a fixed depth *below the ``.zarr`` store root*, not at a
fixed depth from the end of the path and not "the last integer-looking
segment".  Several tests below exist only to kill those two shortcuts, because
both of them look right on one shape and silently mis-key the other.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workflow"))
from lib.shared.file_utils import (  # noqa: E402
    files_to_tile_mapping,
    get_hcs_nested_path,
)

ROOT = "/analysis/brieflow_output/phenotype"


def sentinel(tile, plate=4, row="A", col=1, root=ROOT):
    """Image-tile sentinel path, exactly as the merge rules emit it."""
    loc = {"plate": plate, "row": row, "col": col, "tile": tile}
    return str(Path(root) / get_hcs_nested_path(loc, "aligned"))


def label(tile, name="nuclei", plate=4, row="A", col=1, root=ROOT):
    """Label-mask store path, exactly as the merge rules emit it."""
    loc = {"plate": plate, "row": row, "col": col, "tile": tile}
    return str(Path(root) / get_hcs_nested_path(loc, name, subdirectory="labels"))


def tiff(tile, plate=4, well="A1", root=ROOT):
    return f"{root}/images/P-{plate}_W-{well}_T-{tile}__aligned.tiff"


# ---------------------------------------------------------------------------
# The two zarr shapes
# ---------------------------------------------------------------------------

TILE_IDS = [0, 7, 22, 100, 959]


def test_image_sentinel_maps_to_integer_tile_id():
    paths = [sentinel(t) for t in TILE_IDS]
    mapping = files_to_tile_mapping(paths)

    assert set(mapping) == set(TILE_IDS)
    assert all(type(k) is int for k in mapping), f"keys must be int: {list(mapping)}"
    for t, p in zip(TILE_IDS, paths):
        assert Path(mapping[t]) == Path(p)
        assert isinstance(mapping[t], str)


@pytest.mark.parametrize("name", ["nuclei", "cells"])
def test_label_store_maps_to_integer_tile_id(name):
    paths = [label(t, name=name) for t in TILE_IDS]
    mapping = files_to_tile_mapping(paths)

    assert set(mapping) == set(TILE_IDS)
    for t, p in zip(TILE_IDS, paths):
        assert Path(mapping[t]) == Path(p)


def test_tile_zero_is_present_and_not_treated_as_missing():
    """Tile 0 is a real tile.  `if tile:` / `or None` style code drops it."""
    mapping = files_to_tile_mapping([sentinel(0), label(0)])

    assert 0 in mapping, "tile 0 must be a key, not filtered out as falsy"
    assert mapping.get(0) is not None
    assert len(mapping) == 1


def test_both_shapes_resolve_to_the_same_tile():
    """The ambiguity trap: `labels/nuclei` sits two levels below the tile dir,
    `zarr.json` one.  Any fixed offset from the end of the path gets one of
    these wrong -- parts[-2] yields 'labels', parts[-3] yields the column."""
    assert set(files_to_tile_mapping([label(22)])) == {22}
    assert set(files_to_tile_mapping([sentinel(22)])) == {22}


def test_numeric_row_and_col_are_not_mistaken_for_the_tile():
    """Rows are usually letters, but nothing forbids a numeric row/col.  A
    "first integer segment after the store" rule returns the row here."""
    paths = [sentinel(7, row="1", col="1"), label(7, row="1", col="1")]
    mapping = files_to_tile_mapping(paths)

    assert set(mapping) == {7}
    assert 1 not in mapping


def test_plate_number_in_the_store_name_is_not_mistaken_for_the_tile():
    mapping = files_to_tile_mapping([sentinel(22, plate=7), label(22, plate=7)])

    assert set(mapping) == {22}


def test_digits_in_the_parent_directories_are_ignored():
    """A run directory like `.../2026_run3/plate_4/...` must not leak a key."""
    root = "/mnt/data/2026_run3/p4/analysis/brieflow_output/sbs"
    mapping = files_to_tile_mapping([sentinel(22, root=root), label(22, root=root)])

    assert set(mapping) == {22}


def test_relative_and_absolute_paths_agree():
    rel = files_to_tile_mapping([sentinel(22, root="phenotype")])
    absolute = files_to_tile_mapping([sentinel(22)])

    assert set(rel) == set(absolute) == {22}


def test_path_objects_are_accepted_like_strings():
    mapping = files_to_tile_mapping([Path(sentinel(22)), Path(label(7))])

    assert set(mapping) == {7, 22}
    assert all(isinstance(v, str) for v in mapping.values())


def test_trailing_slash_and_dot_segments_still_resolve():
    mapping = files_to_tile_mapping(
        [
            label(22) + "/",
            str(Path(ROOT) / "aligned_4.zarr/A/1/7/labels/../nuclei"),
        ]
    )

    assert set(mapping) == {7, 22}


# ---------------------------------------------------------------------------
# Hostile / malformed paths: must be *absent*, never a wrong key
# ---------------------------------------------------------------------------


def test_missing_tile_level_is_dropped_not_keyed_on_the_column():
    """No tile directory between the column and `labels`/`zarr.json`.
    "Last integer-looking segment" keys these on the column (1).  Wrong keys
    are worse than missing ones: they stitch a mask into another tile's slot."""
    bad = [
        str(Path(ROOT) / "aligned_4.zarr/A/1/labels/nuclei"),
        str(Path(ROOT) / "aligned_4.zarr/A/1/zarr.json"),
    ]

    assert files_to_tile_mapping(bad) == {}


def test_zarr_json_outside_a_zarr_store_is_dropped():
    bad = [
        "/etc/brieflow/zarr.json",
        "/mnt/work/scratch/12/zarr.json",
    ]

    assert files_to_tile_mapping(bad) == {}


def test_labels_dir_outside_a_zarr_store_is_dropped():
    bad = [
        "/mnt/work/segmentation/labels/nuclei",
        "/mnt/work/segmentation/22/labels/nuclei",
    ]

    assert files_to_tile_mapping(bad) == {}


def test_non_integer_tile_segment_is_dropped():
    bad = [
        str(Path(ROOT) / "aligned_4.zarr/A/1/foo/zarr.json"),
        str(Path(ROOT) / "aligned_4.zarr/A/1/foo/labels/nuclei"),
        str(Path(ROOT) / "aligned_4.zarr/A/1/0x22/zarr.json"),
    ]

    assert files_to_tile_mapping(bad) == {}


def test_bare_store_root_is_dropped():
    assert files_to_tile_mapping([str(Path(ROOT) / "aligned_4.zarr")]) == {}


# ---------------------------------------------------------------------------
# TIFF regression: existing behaviour must not move
# ---------------------------------------------------------------------------


def test_flat_tiff_names_unchanged():
    paths = [tiff(0), tiff(12), tiff(959)]

    assert files_to_tile_mapping(paths) == {
        0: paths[0],
        12: paths[1],
        959: paths[2],
    }


def test_flat_tiff_without_tile_key_stays_absent():
    """A file with no `T-` element must not become a `None` or `0` key."""
    paths = [
        f"{ROOT}/P-4_W-A1__metadata.tsv",
        f"{ROOT}/montage.tiff",
        f"{ROOT}/P-4_W-A1_C-1__stitch_config.yml",
    ]
    mapping = files_to_tile_mapping(paths)

    assert mapping == {}
    assert None not in mapping
    assert 0 not in mapping


def test_flat_tiff_with_cycle_still_keys_on_tile():
    p = f"{ROOT}/images/P-4_W-A1_T-22_C-3__aligned.tiff"

    assert files_to_tile_mapping([p]) == {22: p}


def test_mixed_tiff_and_zarr_inputs():
    paths = [tiff(0), sentinel(7), label(22), tiff(100)]
    mapping = files_to_tile_mapping(paths)

    assert set(mapping) == {0, 7, 22, 100}
    assert mapping[0] == paths[0]
    assert Path(mapping[22]) == Path(paths[2])


def test_empty_input():
    assert files_to_tile_mapping([]) == {}

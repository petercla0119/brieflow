"""Montage crops written by a small-test pipeline run match the aligned images they were cut from.

Reads artifacts from a prior ``tests/small_test_analysis/run_brieflow.sh --zarr`` run (the CI zarr leg)
and skips when there is none. Each crop in ``<cell_class>__examples.zarr`` is compared with the same
box cut from an independent full read of its aligned tile, so a wrong chunk, offset, channel or edge
padding in the montage path fails here.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (_REPO_ROOT, _REPO_ROOT / "workflow"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib.aggregate.montage_utils import add_rect_bounds  # noqa: E402
from lib.external.cp_emulator import subimage  # noqa: E402
from lib.shared.image_io import read_image  # noqa: E402

_ANALYSIS = _REPO_ROOT / "tests" / "small_test_analysis"


def _skip_or_fail(reason):
    """Same contract as tests/test_hcs_metadata.py: a zarr leg must not pass by skipping."""
    if os.environ.get("BRIEFLOW_REQUIRE_ZARR") == "1":
        pytest.fail(f"BRIEFLOW_REQUIRE_ZARR=1 but {reason}")
    pytest.skip(reason)


def _output_dir():
    """The small-test output root that holds montage crops (zarr leg: brieflow_output_zarr)."""
    roots = sorted(_ANALYSIS.glob("brieflow_output*"), key=lambda p: p.name)
    with_crops = [
        p for p in roots if any((p / "aggregate" / "montages").glob("*__examples.zarr"))
    ]
    if with_crops:
        return with_crops[0]
    if not any((p / "aggregate").is_dir() for p in roots):
        pytest.skip(
            "no small-test brieflow output; run small_test_analysis/run_brieflow.sh --zarr first"
        )
    return next(p for p in roots if (p / "aggregate").is_dir())


def _montage_classes(out):
    montages = out / "aggregate" / "montages"
    classes = (
        sorted(p.name.split("__")[0] for p in montages.glob("*__examples.zarr"))
        if montages.is_dir()
        else []
    )
    if not classes:
        _skip_or_fail(f"no <cell_class>__examples.zarr under {montages}")
    return classes


def _resolve(image_path, out):
    """montage_data paths start with config root_fp; rebase them onto the output dir actually found."""
    p = Path(image_path)
    if p.is_absolute() and p.exists():
        return p
    rel = (
        Path(*p.parts[1:])
        if p.parts and p.parts[0].startswith("brieflow_output")
        else p
    )
    return out / rel


@pytest.fixture(scope="module")
def run():
    out = _output_dir()
    cfg = yaml.safe_load((_ANALYSIS / "config" / "config.yml").read_text())
    return out, cfg, _montage_classes(out)


def test_every_montage_group_finished(run):
    out, _, classes = run
    for cc in classes:
        m = out / "aggregate" / "montages"
        tsvs = list((m / f"{cc}__montage_data").glob("*.tsv"))
        assert tsvs, f"{cc}: no montage_data tables"
        assert (m / f"{cc}__montages_complete.flag").exists(), (
            f"{cc}: complete flag missing"
        )
        assert len(list((m / f"{cc}__montages").rglob(".crop_done"))) == len(tsvs), (
            f"{cc}: crop flags != groups"
        )


def test_montage_crops_match_the_aligned_images(run):
    import zarr

    out, cfg, classes = run
    agg = cfg.get("aggregate", {})
    num_cells, half = agg.get("montage_num_cells", 30), agg.get("montage_cell_size", 40)
    channels = cfg.get("phenotype", {}).get("channel_names")
    checked = edge = 0
    images = {}
    for cc in classes:
        m = out / "aggregate" / "montages"
        for tsv in sorted((m / f"{cc}__montage_data").glob("*.tsv")):
            cells = pd.read_csv(tsv, sep="\t").head(num_cells)
            gene, sgrna = cells.gene_symbol_0.iloc[0], cells.cell_barcode_0.iloc[0]
            group = m / f"{cc}__examples.zarr" / str(gene) / str(sgrna)
            stored = sorted(group.glob("*.zarr"), key=lambda p: int(p.stem))
            assert len(stored) == len(cells), (
                f"{tsv.name}: {len(stored)} crops for {len(cells)} cells"
            )
            bounds = add_rect_bounds(
                cells, width=half, ij=["i_0", "j_0"], bounds_col="bounds"
            )
            for crop_path, row in zip(stored, bounds.itertuples()):
                crop = read_image(crop_path)
                assert crop.shape[-2:] == (2 * half, 2 * half), crop_path
                if channels:
                    assert crop.shape[0] == len(channels), crop_path
                    meta = zarr.open_group(str(crop_path), mode="r").attrs.asdict()
                    names = [
                        c.get("label")
                        for c in meta.get("ome", meta)
                        .get("omero", {})
                        .get("channels", [])
                    ]
                    if names:
                        assert names == list(channels), crop_path
                src = _resolve(row.image_path, out)
                if src not in images:  # many crops share a tile
                    images[src] = read_image(src)
                image = images[src]
                i0, j0, i1, j1 = row.bounds
                edge += i0 < 0 or j0 < 0 or i1 > image.shape[-2] or j1 > image.shape[-1]
                np.testing.assert_array_equal(
                    crop, subimage(image, row.bounds), err_msg=str(crop_path)
                )
                checked += 1
    assert checked > 0
    print(f"checked {checked} crops ({edge} past a tile edge)")

"""The stitch rules must resolve their zarr HCS wildcards (issue #76).

On zarr the merge targets are keyed {plate}/{well} while the inputs live under
{row}/{col}, so every input has to go through ``output_to_input`` with row/col in
its expansion values. The four stitch rules did not, and Snakemake could not
build a DAG at all:

    WildcardError in rule stitch_phenotype:
    Wildcards in input files cannot be determined from output files: 'row'

That is a rule-wiring defect, so no library-level test can see it -- it only
appears when Snakemake resolves the rule graph. A dry-run is enough, and needs
no image data: the wildcard failure happens during DAG construction, before any
file is read.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ANALYSIS = Path(__file__).resolve().parent / "small_test_analysis"
SNAKEFILE = Path(__file__).resolve().parents[1] / "workflow" / "Snakefile"

# One target per modality: between them these pull in all four stitch rules
# (estimate_stitch_* feeds stitch_*).
TARGETS = {
    "phenotype": "brieflow_output_zarr/merge/eval/P-1_W-A1__phenotype_tile_qc.png",
    "sbs": "brieflow_output_zarr/merge/eval/P-1_W-A1__sbs_tile_qc.png",
}


@pytest.fixture(scope="module")
def stitch_overlay(tmp_path_factory):
    """config_zarr.yml is an overlay on config.yml; add a third for the approach."""
    p = tmp_path_factory.mktemp("cfg") / "overlay_stitch.yml"
    p.write_text("merge:\n  approach: stitch\n")
    return p


@pytest.mark.skipif(shutil.which("snakemake") is None, reason="snakemake not installed")
@pytest.mark.parametrize("modality", sorted(TARGETS))
def test_stitch_rules_resolve_zarr_wildcards(modality, stitch_overlay):
    result = subprocess.run(
        [
            "snakemake",
            "--snakefile",
            str(SNAKEFILE),
            "--configfile",
            "config/config.yml",
            "config/config_zarr.yml",
            str(stitch_overlay),
            "--dry-run",
            "--",
            TARGETS[modality],
        ],
        cwd=ANALYSIS,
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = result.stdout + result.stderr

    assert "WildcardError" not in output, (
        f"stitch rules no longer resolve their zarr row/col wildcards:\n{output}"
    )

    # Guard against a vacuous pass. If the target stops being reachable the
    # dry-run reports "Nothing to be done" and would satisfy the check above
    # while proving nothing. A built DAG either wants the raw inputs (none are
    # committed) or, where data is staged, schedules the stitch rule itself.
    built_dag = "MissingInputException" in output or f"stitch_{modality}" in output
    assert built_dag, f"DAG never reached stitch_{modality}; test is vacuous:\n{output}"

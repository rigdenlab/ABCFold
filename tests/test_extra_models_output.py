from pathlib import Path

import pytest

from abcfold.html.html_utils import parse_scores
from abcfold.output.file_handlers import CifFile, ConfidenceJsonFile

# (output fixture, test data folder, pTM, ipTM of the first model)
OUTPUTS = [
    ("intellifold_output", "intellifold_6BJ9_seed-1", 0.86, 0.85),
    ("opendde_output", "opendde_6BJ9_seed-1", 0.97, 0.97),
    ("esmfold2_output", "esmfold2_6BJ9_seed-1", 0.97, 0.95),
]


@pytest.mark.parametrize("output_name, data_dir, ptm, iptm", OUTPUTS)
def test_process_output(output_objs, output_name, data_dir, ptm, iptm):
    output = getattr(output_objs, output_name)

    assert output.output_dirs[0].name == data_dir
    assert output.seeds == ["1"]
    assert sorted(output.output["1"]) == [0, 1]
    assert all(isinstance(cif, CifFile) for cif in output.cif_files["1"])
    assert all(
        isinstance(pae, ConfidenceJsonFile) for pae in output.af3_pae_files["1"]
    )
    assert parse_scores(output.scores_files["1"][0]) == (ptm, iptm)


@pytest.mark.parametrize("output_name, data_dir, ptm, iptm", OUTPUTS)
def test_pae_to_af3_pae(output_objs, output_name, data_dir, ptm, iptm):
    output = getattr(output_objs, output_name)
    af3_tokens = output_objs.af3_output.af3_pae_files["seed-1"][0].data[
        "token_chain_ids"
    ]

    for af3_pae in output.af3_pae_files["1"]:
        assert Path(af3_pae.pathway).name.endswith("_af3_pae.json")
        pae = af3_pae.data
        assert len(pae["pae"]) == len(pae["pae"][0]) == len(af3_tokens)
        assert pae["token_chain_ids"] == af3_tokens


@pytest.mark.parametrize("output_name, data_dir, ptm, iptm", OUTPUTS)
def test_plddt_scale(output_objs, output_name, data_dir, ptm, iptm):
    output = getattr(output_objs, output_name)

    for cif_file in output.cif_files["1"]:
        assert 50 < cif_file.average_plddt <= 100
        assert sorted(cif_file.chain_lengths()) == ["A", "B", "C", "D"]

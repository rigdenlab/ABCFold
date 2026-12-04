import logging

import pandas as pd
import pytest

from abcfold.output.ipsae import ipsae_pair_labels, run_ipsae

OUTPUTS = [
    "af3_output",
    "boltz_output",
    "chai_output",
    "protenix_output",
    "openfold_output",
    "rosettafold_output",
    "intellifold_output",
    "opendde_output",
    "esmfold2_output",
]


def score_first_model(output, tmp_path):
    seed = output.seeds[0]
    cif_file = output.cif_files[seed][0]
    pae_file = output.af3_pae_files[seed][0]
    output_tsv = tmp_path / "model_ipsae.tsv"
    return run_ipsae(cif_file.pathway, pae_file.pathway, output_tsv), output_tsv


@pytest.mark.parametrize("output_name", OUTPUTS)
def test_ipsae_all_predictors(output_objs, output_name, tmp_path):
    scores, output_tsv = score_first_model(
        getattr(output_objs, output_name), tmp_path
    )

    assert scores is not None
    assert output_tsv.exists()
    pairs = {(row.type1, row.type2) for row in scores.itertuples()}
    assert ("prot", "prot") in pairs
    assert ("prot", "lig") in pairs
    assert scores["ipsae"].between(0, 1).all()


def test_ipsae_af3_scores(output_objs, tmp_path):
    scores, _ = score_first_model(output_objs.af3_output, tmp_path)

    protein_pair = scores[(scores.chn1 == "A") & (scores.chn2 == "B")].iloc[0]
    # Matches the original ipSAE d0res score for this model
    assert protein_pair.ipsae == pytest.approx(0.754583, abs=1e-6)
    assert protein_pair.ipsae12 == pytest.approx(0.754583, abs=1e-6)
    assert protein_pair.ipsae21 == pytest.approx(0.752618, abs=1e-6)

    ligand_pair = scores[(scores.chn1 == "A") & (scores.chn2 == "C")].iloc[0]
    assert ligand_pair.type2 == "lig"
    assert ligand_pair.ipsae == pytest.approx(0.648206, abs=1e-6)


def test_ipsae_failure_returns_none(output_objs, tmp_path, caplog):
    cif_file = output_objs.af3_output.cif_files["seed-1"][0]
    bad_pae = tmp_path / "bad_pae.json"
    bad_pae.write_text('{"pae": [[0.0]]}')

    with caplog.at_level(logging.WARNING, logger="logger"):
        scores = run_ipsae(cif_file.pathway, bad_pae, tmp_path / "out.tsv")

    assert scores is None
    assert "ipSAE2" in caplog.text


def test_ipsae_pair_labels():
    scores = pd.DataFrame(
        {"chn1": ["A", "A", "B", "A"], "chn2": ["B", "C", "D", "E"],
         "ipsae": [0.754583, 0.648206, float("nan"), 0.6]}
    )

    assert ipsae_pair_labels(scores, ["C", "D"]) == ["AB:0.7546", "AE:0.6"]
    assert ipsae_pair_labels(scores, ["C", "D"], ligand=True) == ["AC:0.6482"]
    assert ipsae_pair_labels(scores, [], ligand=True) == []
    assert ipsae_pair_labels(None) == []

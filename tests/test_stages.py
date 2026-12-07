import argparse
import json
import shutil
from pathlib import Path

from abcfold.stages import (BACKENDS, REPORT_ORDER, Prepared, collect_outputs,
                            load_prepared, report, selected_backends)

DATA = Path(__file__).parent / "test_data"


def test_backend_table_complete():
    assert set(REPORT_ORDER) == set(BACKENDS)
    assert list(BACKENDS)[0] == "alphafold3"  # AF3 runs first


def test_selected_backends_in_run_order():
    args = argparse.Namespace(esmfold2=True, boltz=True, alphafold3=True)
    assert selected_backends(args) == ["alphafold3", "boltz", "esmfold2"]


def test_load_prepared_template_hits(tmp_path):
    run_json = tmp_path / "abcfold_prepared.json"
    shutil.copy(DATA / "inputA.json", run_json)
    assert load_prepared(run_json).template_hits_path is None
    # an empty hits file (what the Nextflow PREPARE writes) means no hits
    (tmp_path / "all_chains.m8").write_text("")
    assert load_prepared(run_json).template_hits_path is None
    (tmp_path / "all_chains.m8").write_text("A\tB\n")
    assert load_prepared(run_json).template_hits_path == tmp_path / "all_chains.m8"


def test_report_from_backend_folders(tmp_path, test_data):
    """The report stage rebuilds the page from output folders alone."""
    out = tmp_path / "out"
    out.mkdir()
    # folder names as the runners write them
    shutil.copytree(DATA / "boltz_6BJ9_seed-1", out / "boltz_results_6BJ9_seed-1")
    shutil.copytree(DATA / "protenix_6BJ9_seed-1",
                    out / "protenix_results_6BJ9_seed-1")
    run_json = DATA / "alphafold3_6BJ9" / "6bj9_data.json"
    with open(run_json) as f:
        input_params = json.load(f)
    prepared = Prepared(run_json, input_params, "6BJ9")

    # chai1 was asked for but has no output (failed task): it is skipped
    collected = collect_outputs(
        ["boltz", "protenix", "chai1"], prepared, out, test_data.config_dict
    )
    assert [b.key for b, _ in collected] == ["boltz", "protenix"]

    args = argparse.Namespace(
        output_dir=out, ccp4cloud=False, ligand_chain=None,
        ligand_smiles=None, ligand_ccd=None,
    )
    html = report(args, collected, prepared)
    assert html is not None and html.exists()
    assert (out / "open_output.py").exists()
    models = sorted(p.name for p in (out / "output_models").glob("*.cif"))
    assert any(m.startswith("boltz_model_") for m in models)
    assert any(m.startswith("protenix_model_") for m in models)
    assert "Boltz and Protenix" in html.read_text()


def test_report_nothing_collected(tmp_path):
    args = argparse.Namespace(output_dir=tmp_path, ccp4cloud=False)
    prepared = Prepared(tmp_path / "x.json", {}, "x")
    assert report(args, [], prepared) is None


def test_read_config_stage_mode_never_writes(tmp_path):
    from abcfold.abcfold import read_config

    default = Path(__file__).parent.parent / "abcfold" / "data" / "config.ini"
    missing = tmp_path / "missing.ini"
    config = read_config(missing, default, persist=False)
    assert not missing.exists()
    assert config.get("Environments", "boltz_env")


def test_image_uses_packaged_env_names(tmp_path, monkeypatch):
    from abcfold.abcfold import read_config

    default = Path(__file__).parent.parent / "abcfold" / "data" / "config.ini"
    old = tmp_path / "old.ini"
    old.write_text("[Environments]\nboltz_env = my-old-boltz-env\n")

    monkeypatch.delenv("ABCFOLD_IN_IMAGE", raising=False)
    assert read_config(old, default, persist=False).get(
        "Environments", "boltz_env") == "my-old-boltz-env"

    monkeypatch.setenv("ABCFOLD_IN_IMAGE", "1")
    assert read_config(old, default, persist=False).get(
        "Environments", "boltz_env") != "my-old-boltz-env"

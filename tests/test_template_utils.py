import json
import tempfile
from pathlib import Path

from abcfold.template_utils import (TemplateA3MStager, build_a3m_alignment,
                                    normalise_template_cif,
                                    template_mmcif_text, write_template_cifs)


def load_template(test_data):
    with open(test_data.test_inputA_template_json) as f:
        protein = json.load(f)["sequences"][0]["protein"]
    return protein["sequence"], protein["templates"][0]


def test_template_mmcif_text():
    with tempfile.TemporaryDirectory() as temp_dir:
        cif_file = Path(temp_dir) / "t.cif"
        cif_file.write_text("data_test")

        assert template_mmcif_text({"mmcif": "data_inline"}) == "data_inline"
        assert template_mmcif_text({"mmcifPath": str(cif_file)}) == "data_test"
        assert template_mmcif_text({"mmcifPath": "/no/such/file.cif"}) is None
        assert template_mmcif_text("not a template") is None  # type: ignore


def test_build_a3m_alignment():
    assert build_a3m_alignment("ABCD", "ABCD") == ("ABCD", 1, 4)
    # Query residue 1 has no template match and template residue 2 is an
    # insertion relative to the query
    assert build_a3m_alignment("ABCD", "AXCD", [0, 2, 3], [0, 2, 3]) == (
        "A-xCD",
        1,
        4,
    )
    assert build_a3m_alignment("", "ABCD") is None
    assert build_a3m_alignment("ABCD", "ABCD", [9], [9]) is None


def test_normalise_template_cif(test_data):
    _, template = load_template(test_data)
    with tempfile.TemporaryDirectory() as temp_dir:
        out_file = Path(temp_dir) / "template.cif"
        info = normalise_template_cif(
            template["mmcif"], out_file, protenix_metadata=True
        )

        assert info is not None
        assert info.pdb_id == "6bj9"
        assert info.chain_id == "B"
        assert info.release_date == "2018-02-07"
        text = out_file.read_text()
        assert "_pdbx_audit_revision_history.revision_date" in text
        assert "peptide" in text.lower()

        bad_file = Path(temp_dir) / "bad.cif"
        assert normalise_template_cif("not an mmcif", bad_file) is None
        assert not bad_file.exists()


def test_write_template_cifs(test_data):
    _, template = load_template(test_data)
    with tempfile.TemporaryDirectory() as temp_dir:
        paths = write_template_cifs(
            [template, {"mmcif": ""}], Path(temp_dir), normalise=True
        )
        assert len(paths) == 1 and Path(paths[0]).exists()

        no_files = Path(temp_dir) / "no_files"
        paths = write_template_cifs(
            [template], no_files, normalise=False, create_files=False
        )
        assert len(paths) == 1 and not no_files.exists()


def test_template_a3m_stager(test_data):
    query, template = load_template(test_data)
    with tempfile.TemporaryDirectory() as temp_dir:
        stager = TemplateA3MStager(
            Path(temp_dir) / "mmcif", include_query=True, header_tag="[tag] "
        )
        a3m = stager.stage(query, [template, template], Path(temp_dir) / "t.a3m")

        assert a3m is not None
        headers = [line for line in a3m.read_text().splitlines() if line[0] == ">"]
        assert headers[0] == ">query"
        assert headers[1].startswith(">6bj9_B/") and "[tag] mol:protein" in headers[1]
        assert headers[2].startswith(">x000_B/")
        assert sorted(stager.release_dates) == ["6bj9", "x000"]
        assert sorted(p.name for p in stager.mmcif_dir.iterdir()) == [
            "6bj9.cif",
            "x000.cif",
        ]
        assert stager.stage(query, [{"mmcif": ""}], Path(temp_dir) / "n.a3m") is None

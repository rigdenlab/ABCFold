import copy
import json
import logging
import tempfile
from pathlib import Path

from abcfold.af3_converter import AF3Converter
from abcfold.protenix.af3_to_protenix import ProtenixJson
from abcfold.rosettafold3.af3_to_rosettafold3 import Rosettafoldjson

SEQ = "MKTAYIAKQR"
MSA = f">query\n{SEQ}\n>hit\nMKSAYIAKQR\n"


def homodimer_with_ligand():
    return {
        "name": "test",
        "modelSeeds": [1],
        "sequences": [
            {"protein": {"id": ["A", "B"], "sequence": SEQ}},
            {"ligand": {"id": "C", "ccdCodes": ["NAG", "NAG"]}},
        ],
        "bondedAtomPairs": [[["B", 5, "ND2"], ["C", 1, "C1"]]],
    }


def test_parse_seeds():
    assert AF3Converter.parse_seeds(7) == [7]
    assert AF3Converter.parse_seeds([1, 2]) == [1, 2]
    assert AF3Converter.parse_seeds([]) == [42]
    assert AF3Converter.parse_seeds(None) == [42]


def test_as_id_list_and_ccd_codes():
    assert AF3Converter.as_id_list("A") == ["A"]
    assert AF3Converter.as_id_list(["A", "B"]) == ["A", "B"]
    assert AF3Converter.as_id_list(None) == []
    assert AF3Converter.ccd_codes({"ccdCodes": "ATP"}) == ["ATP"]
    assert AF3Converter.ccd_codes({"ccdCodes": ["NAG", "NAG"]}) == ["NAG", "NAG"]
    assert AF3Converter.ccd_codes({"smiles": "CCO"}) == []


def test_modifications():
    mods = [
        {"ptmType": "SEP", "ptmPosition": 2},
        {"modificationType": "2MG", "basePosition": "4"},
        {"ptmType": "TPO"},
    ]
    found = list(AF3Converter.iter_modifications(mods))
    assert [(m.position, m.ccd, m.kind) for m in found] == [
        (2, "SEP", "ptm"),
        (4, "2MG", "base"),
    ]
    assert AF3Converter.apply_modifications("MKTA", mods[:1]) == "M(SEP)TA"
    assert AF3Converter.ccd_prefixed("ATP") == "CCD_ATP"
    assert AF3Converter.ccd_prefixed("CCD_ATP") == "CCD_ATP"


def test_patch_msa_query():
    mods = [{"ptmType": "SEP", "ptmPosition": 2}, {"ptmType": "TPO", "ptmPosition": 3}]
    assert AF3Converter.ptm_query_replacements(mods) == {1: "X", 2: "X"}
    assert AF3Converter.ptm_query_replacements(mods, {"SEP": "S"}) == {1: "S"}

    patched = AF3Converter.patch_msa_query(MSA, {1: "X", 2: "X", 99: "X"})
    assert patched.splitlines()[1] == "MXXAYIAKQR"
    assert patched.splitlines()[3] == "MKSAYIAKQR"
    assert AF3Converter.patch_msa_query(">query", {0: "X"}) == ">query"


def test_get_msa_from_path():
    with tempfile.TemporaryDirectory() as temp_dir:
        msa_file = Path(temp_dir) / "msa.a3m"
        msa_file.write_text(MSA)

        assert AF3Converter.get_msa({"unpairedMsa": MSA}, "unpairedMsa") == MSA
        entity = {"unpairedMsaPath": str(msa_file)}
        assert AF3Converter.get_msa(entity, "unpairedMsa") == MSA
        assert AF3Converter.get_msa({}, "unpairedMsa") is None


def test_convert_leaves_input_unchanged_and_resets():
    input_params = homodimer_with_ligand()
    input_params["sequences"][0]["protein"]["unpairedMsa"] = MSA
    input_params["sequences"][0]["protein"]["modifications"] = [
        {"ptmType": "SEP", "ptmPosition": 2}
    ]
    original = copy.deepcopy(input_params)

    with tempfile.TemporaryDirectory() as temp_dir:
        rosettafold_json = Rosettafoldjson(temp_dir, create_files=False)
        first = rosettafold_json.json_to_json(input_params)
        second = rosettafold_json.json_to_json(input_params)

        assert input_params == original
        assert first == second
        assert rosettafold_json.chain_ids == ["A", "B", "C"]


def test_entity_copy_bonds():
    input_params = homodimer_with_ligand()
    input_params["bondedAtomPairs"] += [
        [["Z", 1, "CA"], ["A", 1, "CA"]],
        [["A", 1, "CA"]],
    ]

    with tempfile.TemporaryDirectory() as temp_dir:
        protenix_json = ProtenixJson(temp_dir, create_files=False)
        protenix_json.json_to_json(input_params)
        bonds = protenix_json.entity_copy_bonds(input_params["bondedAtomPairs"])

    assert bonds == [
        {
            "entity1": 1,
            "copy1": 2,
            "position1": 5,
            "atom1": "ND2",
            "entity2": 2,
            "copy2": 1,
            "position2": 1,
            "atom2": "C1",
        }
    ]


def test_unsupported_features_warn(caplog):
    input_params = homodimer_with_ligand()
    input_params["sequences"][0]["protein"]["templates"] = [{"mmcif": "data_x"}]

    with tempfile.TemporaryDirectory() as temp_dir:
        with caplog.at_level(logging.WARNING, logger="logger"):
            Rosettafoldjson(temp_dir, create_files=False).json_to_json(input_params)

    assert "does not support structural templates" in caplog.text
    assert "does not support AF3 bondedAtomPairs" in caplog.text


def test_write_files_skipped_without_create_files():
    with tempfile.TemporaryDirectory() as temp_dir:
        rosettafold_json = Rosettafoldjson(temp_dir, create_files=False)
        rosettafold_json.json_to_json(homodimer_with_ligand())
        out_file = Path(temp_dir) / "out.json"
        rosettafold_json.write_json(out_file)

        assert not out_file.exists()
        assert rosettafold_json._write_msa_files({"msa.a3m": MSA}) is None


def test_write_msa_files():
    with tempfile.TemporaryDirectory() as temp_dir:
        rosettafold_json = Rosettafoldjson(temp_dir)
        msa_dir = rosettafold_json._write_msa_files(
            {"unpaired.a3m": MSA, "paired.a3m": ""}
        )

        assert msa_dir is not None
        assert sorted(p.name for p in msa_dir.iterdir()) == ["unpaired.a3m"]
        assert rosettafold_json._write_msa_files({"paired.a3m": None}) is None


def test_write_json_wraps_in_list():
    with tempfile.TemporaryDirectory() as temp_dir:
        rosettafold_json = Rosettafoldjson(temp_dir)
        rosettafold_json.json_to_json(homodimer_with_ligand())
        out_file = Path(temp_dir) / "out.json"
        rosettafold_json.write_json(out_file)

        data = json.loads(out_file.read_text())
        assert isinstance(data, list) and data[0]["name"] == "test"

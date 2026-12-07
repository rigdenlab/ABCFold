import json
import tempfile
from pathlib import Path

from abcfold.output.file_handlers import CifFile, ConfidenceJsonFile
from abcfold.output.utils import Af3Pae
from abcfold.scripts.abc_script_utils import (align_and_map, check_input_json,
                                              extract_sequence_from_mmcif,
                                              get_chains, get_mmcif,
                                              limit_json_msa_depth,
                                              limit_msa_depth)

_A3M = ">query\nMKVLA\n>h1\nMKVLA\n>h2\nMKVLG\n>h3\nMRVLA\n>h4\nMKVLA\n"


def test_get_chains(test_data):
    chains = get_chains(test_data.test_6BJ9_cif)
    assert all(isinstance(chain, str) for chain in chains)
    assert len(chains) == 2
    assert "A" in chains
    assert "B" in chains


def test_extract_sequence_from_mmcif(test_data):
    with open(test_data.test_6BJ9_cif) as f:
        sequence = extract_sequence_from_mmcif(f)
    assert isinstance(sequence, str)
    assert len(sequence) == 770
    assert sequence.startswith("A")
    assert sequence.endswith("L")
    assert sequence.count("A") == 178
    assert " " not in sequence


def test_align_and_map(test_data):
    with open(test_data.test_6BJ9_cif) as f:
        template_seq = extract_sequence_from_mmcif(f)
    query_seq = template_seq[::-1]
    query_indices, template_indices = align_and_map(query_seq, template_seq)
    assert len(query_indices) == 385
    assert len(template_indices) == 385
    assert all(isinstance(i, int) for i in query_indices)
    assert all(isinstance(i, int) for i in template_indices)
    assert query_indices[0] == 3
    assert template_indices[0] == 2


def test_get_mmcif(test_data):
    cif_str = get_mmcif(test_data.test_6BJ9_cif, "6BJ9", "A", 1, 100)
    assert isinstance(cif_str, str)
    assert len(cif_str) == 110528
    cif_list = cif_str.split("\n")

    assert cif_list[0] == "data_6BJ9"
    assert len(cif_list) == 1479

    cif_str = get_mmcif(test_data.test_6BJ9_metadata_strip_cif, "6BJ9", "A", 1, 100)

    assert "_pdbx_audit_revision_history.revision_date" in cif_str

    cif_str = get_mmcif(test_data.test_1G03_cif, "1G03", "A", 1, 100)
    assert cif_str.startswith("data_1G03")


def test_check_input_json(test_data):
    input_json = test_data.test_inputAmsa_json
    input_json1 = check_input_json(input_json, use_af3_templates=True, test=True)
    input_json2 = check_input_json(input_json, use_af3_templates=False, test=True)

    assert "templates" in input_json1["sequences"][0]["protein"]
    assert input_json1["sequences"][0]["protein"]["templates"] is None

    assert "templates" in input_json2["sequences"][0]["protein"]
    assert input_json2["sequences"][0]["protein"]["templates"] == []


def test_clash_checker(test_data):
    cif_file = Path(test_data.test_boltz_6BJ9_seed_1_).joinpath(
        "predictions", "test_mmseqs", "test_mmseqs_model_0.cif"
    )

    structure = CifFile(cif_file)
    clashes, _ = structure.check_clashes()
    assert isinstance(clashes, list)
    assert len(clashes) == 2


def test_af3_pae_reorder(test_data):
    test_cif = Path(test_data.test_alphafold3_6BJ9_).joinpath(
        "seed-1_sample-0", "model.cif"
    )
    test_pae = Path(test_data.test_alphafold3_6BJ9_).joinpath(
        "seed-1_sample-0", "confidences.json"
    )
    # /home/etk48667/dev/ABCFold/tests/test_data/alphafold3_6BJ9/6bj9_data.json
    input_params_path = Path(test_data.test_alphafold3_6BJ9_).joinpath("6bj9_data.json")

    with open(input_params_path, "r") as f:
        input_params = json.load(f)

    cif = CifFile(test_cif, input_params)
    pae = ConfidenceJsonFile(test_pae)
    pae_to_compare_tci = pae.data["token_chain_ids"][786:]

    cif.reorder_chains(["B", "A", "D", "C"])

    with tempfile.TemporaryDirectory() as temp_dir:
        cif.to_file(Path(temp_dir).joinpath("test.cif"))
        cif_file = Path(temp_dir).joinpath("test.cif")
        structure = CifFile(cif_file, input_params=input_params)
        assert [chain.id for chain in structure.get_chains()] == ["B", "A", "D", "C"]
        structure.update()
        assert [chain.id for chain in structure.get_chains()] == ["B", "A", "D", "C"]
        pae_obj = Af3Pae.from_alphafold3(pae.data, structure)

        assert (
            pae_obj.scores["token_chain_ids"][787 + 50 :]  # noqa: E203
            == pae_to_compare_tci[:51]
        )

    cif.reorder_chains(["A", "B", "C", "D"])


def test_limit_msa_depth_truncates():
    out = limit_msa_depth(_A3M, 3)
    assert out.count(">") == 3
    assert out.startswith(">query")  # query is always kept

    # multi-line sequence records are kept intact
    multiline = ">q\nMKV\nLLL\n>h1\nMKA\nLLL\n>h2\nMRV\nLLL\n"
    trimmed = limit_msa_depth(multiline, 2)
    assert trimmed.count(">") == 2
    assert "MKA\nLLL" in trimmed


def test_limit_msa_depth_no_limit():
    assert limit_msa_depth(_A3M, None) == _A3M
    assert limit_msa_depth(_A3M, 0) == _A3M
    assert limit_msa_depth(_A3M, 99).count(">") == 5  # more than available


def test_limit_json_msa_depth_inline():
    params = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "MKVLA", "unpairedMsa": _A3M}},
            {"ligand": {"id": "L", "smiles": "CCO"}},
        ]
    }
    with tempfile.TemporaryDirectory() as td:
        inp, out = Path(td) / "in.json", Path(td) / "out.json"
        inp.write_text(json.dumps(params))
        data = limit_json_msa_depth(inp, out, 2)

        assert data["sequences"][0]["protein"]["unpairedMsa"].count(">") == 2
        # original file untouched (different output path)
        orig = json.loads(inp.read_text())
        assert orig["sequences"][0]["protein"]["unpairedMsa"].count(">") == 5
        # written file matches the returned dict
        written = json.loads(out.read_text())
        assert written["sequences"][0]["protein"]["unpairedMsa"].count(">") == 2


def test_limit_json_msa_depth_from_path():
    with tempfile.TemporaryDirectory() as td:
        a3m_file = Path(td) / "msa.a3m"
        a3m_file.write_text(_A3M)
        params = {
            "sequences": [
                {"protein": {"id": "A", "sequence": "MKVLA",
                             "unpairedMsaPath": str(a3m_file)}},
            ]
        }
        inp, out = Path(td) / "in.json", Path(td) / "out.json"
        inp.write_text(json.dumps(params))
        data = limit_json_msa_depth(inp, out, 2)

        prot = data["sequences"][0]["protein"]
        # path is read, truncated, and inlined
        assert prot["unpairedMsa"].count(">") == 2
        assert "unpairedMsaPath" not in prot


def test_saved_input_dir():
    from abcfold.scripts.abc_script_utils import saved_input_dir

    with tempfile.TemporaryDirectory() as temp_dir:
        input_json = Path(temp_dir) / "abc_input.json"
        input_json.write_text(json.dumps({"name": "job1", "sequences": []}))

        input_dir = saved_input_dir(temp_dir, "protenix", input_json)

        assert input_dir == Path(temp_dir) / "protenix_job1"
        assert input_dir.is_dir()


def test_gap_indicies_by_model(test_data):
    import shutil

    from abcfold.output.utils import (get_gap_indicies_by_model,
                                      insert_none_by_minus_one)

    af3_dir = Path(test_data.test_inputA_json).parent / "alphafold3_6BJ9"
    with open(af3_dir / "6bj9_data.json") as f:
        input_params = json.load(f)

    with tempfile.TemporaryDirectory() as temp_dir:
        cif_paths = []
        for i, sample in enumerate(["seed-1_sample-0", "seed-1_sample-1"]):
            src = af3_dir / sample / "model.cif"
            cif_paths.append(shutil.copy(src, Path(temp_dir) / f"model_{i}.cif"))
        models = [CifFile(path, input_params) for path in cif_paths]

        # Remove half the atoms of one ligand from the second model
        chain = [c for c in models[1].get_chains() if models[1].check_ligand(c)][0]
        atoms = [(residue, atom) for residue in chain for atom in residue]
        for residue, atom in atoms[len(atoms) // 2:]:
            residue.detach_child(atom.id)

        gap_indicies = get_gap_indicies_by_model(*models)

        # Each model's indicies match its own pLDDTs, in any order
        for model in reversed(models):
            plddts = model.residue_plddts
            aligned = insert_none_by_minus_one(gap_indicies[id(model)], plddts)
            assert len([x for x in aligned if x is not None]) == len(plddts)
        assert len(gap_indicies[id(models[0])]) == len(gap_indicies[id(models[1])])

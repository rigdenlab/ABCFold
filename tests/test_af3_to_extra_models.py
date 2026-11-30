import json
import tempfile
from pathlib import Path

from abcfold.esmfold2.af3_to_esmfold2 import Esmfold2json
from abcfold.intellifold.af3_to_intellifold import Intellifoldjson
from abcfold.opendde.af3_to_opendde import OpenDDEjson

# flake8: noqa


def test_af3_to_opendde(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        opendde_json = OpenDDEjson(temp_dir)

        data = opendde_json.json_to_json(test_data.test_inputAB_json)

        reference = {
            "name": "2PV7",
            "modelSeeds": [1],
            "sequences": [
                {"proteinChain": {"sequence": "GMRES", "count": 2,
                                  "id": ["A", "B"]}},
                {"proteinChain": {"sequence": "YANEN", "count": 1,
                                  "id": ["C"]}},
                {"ligand": {"ligand": "CCD_ATP", "count": 2,
                            "id": ["D", "E"]}},
                {"ligand": {"ligand": "CC(=O)OC1C[NH+]2CCC1CC2", "count": 1,
                            "id": ["F"]}},
            ],
        }

        assert data == reference
        assert opendde_json.seeds == [1]
        assert opendde_json.uses_msa is False


def test_af3_to_opendde_ccd_prefix(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        opendde_json = OpenDDEjson(temp_dir)
        data = opendde_json.json_to_json(test_data.test_inputLIG_json)

        ligands = [
            entry["ligand"]["ligand"]
            for entry in data["sequences"]
            if "ligand" in entry
        ]
        # CCD codes gain the OpenDDE prefix, SMILES pass through untouched
        assert "CCD_MG" in ligands
        assert "CCCCCCCCCCCC(O)=O" in ligands


def test_af3_to_opendde_msa_written(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        opendde_json = OpenDDEjson(temp_dir)
        data = opendde_json.json_to_json(test_data.test_inputAmsa_json)

        assert opendde_json.uses_msa is True
        chain = data["sequences"][0]["proteinChain"]
        msa_path = Path(chain["unpairedMsaPath"])
        assert msa_path.exists()
        assert msa_path.read_text().startswith(">")


def test_af3_to_opendde_ptm(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        opendde_json = OpenDDEjson(temp_dir)
        data = opendde_json.json_to_json(test_data.test_inputPTM_json)

        protein = data["sequences"][0]["proteinChain"]
        rna = data["sequences"][1]["rnaSequence"]
        # AF3 numbering is 1-based and is kept, the CCD codes gain their prefix
        assert protein["modifications"] == [
            {"ptmType": "CCD_HY3", "ptmPosition": 1},
            {"ptmType": "CCD_P1L", "ptmPosition": 5},
        ]
        assert rna["modifications"] == [
            {"modificationType": "CCD_2MG", "basePosition": 1},
            {"modificationType": "CCD_5MC", "basePosition": 4},
        ]


def test_af3_to_opendde_write_json(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        opendde_json = OpenDDEjson(temp_dir)
        opendde_json.json_to_json(test_data.test_inputAB_json)

        out_file = Path(temp_dir) / "opendde.json"
        opendde_json.write_json(out_file)

        with open(out_file) as f:
            written = json.load(f)

        # OpenDDE always reads a list of jobs
        assert isinstance(written, list)
        assert written[0]["name"] == "2PV7"


def test_af3_to_intellifold(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        intellifold_json = Intellifoldjson(temp_dir)

        data = intellifold_json.json_to_json(test_data.test_inputAB_json)

        with open(test_data.test_inputAB_json) as f:
            original = json.load(f)

        assert data["dialect"] == "alphafold3"
        assert data["version"] >= 2
        assert data["name"] == "2PV7"
        assert intellifold_json.seeds == [1]
        # IntelliFold reads the AlphaFold3 dialect, so entities are passed
        # through with an empty template list added to each protein
        for converted, source in zip(data["sequences"], original["sequences"]):
            if "protein" in converted:
                assert converted["protein"].pop("templates") == []
            assert converted == source


def test_af3_to_intellifold_msa(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        intellifold_json = Intellifoldjson(temp_dir)
        data = intellifold_json.json_to_json(test_data.test_inputAmsa_json)

        assert intellifold_json.uses_msa is True
        protein = data["sequences"][0]["protein"]
        assert protein["unpairedMsa"].startswith(">")
        # IntelliFold needs both MSA keys present when the MSA is given by hand
        assert protein["pairedMsa"] == ""
        assert protein["templates"] == []


def test_af3_to_intellifold_does_not_mutate_input(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        with open(test_data.test_inputAB_json) as f:
            original = json.load(f)
        input_dict = json.loads(json.dumps(original))

        Intellifoldjson(temp_dir).json_to_json(input_dict)

        assert input_dict == original


def test_af3_to_esmfold2(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        esmfold2_json = Esmfold2json(temp_dir)

        data = esmfold2_json.json_to_json(test_data.test_inputAB_json)

        reference = {
            "name": "2PV7",
            "seeds": [1],
            "sequences": [
                {"type": "protein", "id": ["A", "B"], "sequence": "GMRES"},
                {"type": "protein", "id": ["C"], "sequence": "YANEN"},
                {"type": "ligand", "id": ["D", "E"], "ccd": ["ATP"]},
                {"type": "ligand", "id": ["F"],
                 "smiles": "CC(=O)OC1C[NH+]2CCC1CC2"},
            ],
        }

        assert data == reference


def test_af3_to_esmfold2_ptm_is_zero_based(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        esmfold2_json = Esmfold2json(temp_dir)
        data = esmfold2_json.json_to_json(test_data.test_inputPTM_json)

        # ESMFold2 Modification.position is 0-based, AF3 ptmPosition is 1-based
        assert data["sequences"][0]["modifications"] == [
            {"position": 0, "ccd": "HY3"},
            {"position": 4, "ccd": "P1L"},
        ]
        assert data["sequences"][1]["modifications"] == [
            {"position": 0, "ccd": "2MG"},
            {"position": 3, "ccd": "5MC"},
        ]


def test_af3_to_esmfold2_msa(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        esmfold2_json = Esmfold2json(temp_dir)
        data = esmfold2_json.json_to_json(test_data.test_inputAmsa_json)

        assert esmfold2_json.uses_msa is True
        msa_path = Path(data["sequences"][0]["msa_path"])
        assert msa_path.exists()
        assert msa_path.read_text().startswith(">")


def test_extra_backend_outputs_pae_and_html(test_data):
    import shutil

    from abcfold.html.html_utils import get_all_cif_files
    from abcfold.output.esmfold2 import Esmfold2Output
    from abcfold.output.intellifold import IntellifoldOutput
    from abcfold.output.opendde import OpenDDEOutput
    from abcfold.plots.pae_plot import create_pae_plots

    # Reuse the existing 6BJ9 AF3 fixture CIF + PAE matrix
    src_cif = Path(test_data.test_alphafold3_6BJ9_) / "seed-1_sample-0/model.cif"
    src_pae = Path(test_data.test_alphafold3_6BJ9_) / "seed-1_sample-0/confidences.json"
    src_summary = (
        Path(test_data.test_alphafold3_6BJ9_)
        / "seed-1_sample-0/summary_confidences.json"
    )
    input_params = json.loads(
        (Path(test_data.test_alphafold3_6BJ9_) / "6bj9_data.json").read_text()
    )
    pae_matrix = json.loads(src_pae.read_text())["pae"]
    summary_data = json.loads(src_summary.read_text())

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        # 1. IntelliFold layout: intellifold_results/6BJ9/seed-42_sample-0/
        if_dir = tmp / "intellifold_results" / "6BJ9" / "seed-42_sample-0"
        if_dir.mkdir(parents=True)
        shutil.copyfile(src_cif, if_dir / "6BJ9_seed-42_sample-0_model.cif")
        (if_dir / "6BJ9_seed-42_sample-0_summary_confidences.json").write_text(
            json.dumps(summary_data)
        )
        (if_dir / "6BJ9_seed-42_sample-0_confidences.json").write_text(
            json.dumps({"pae": pae_matrix})
        )
        io_out = IntellifoldOutput([tmp / "intellifold_results"], input_params, "6BJ9")
        assert io_out.seeds == ["42"]
        assert len(io_out.af3_pae_files["42"]) == 1
        assert "pae" in io_out.af3_pae_files["42"][0].data

        # 2. OpenDDE layout: opendde_results/6BJ9/seed_7/predictions/ (token_pair_pae)
        od_dir = tmp / "opendde_results" / "6BJ9" / "seed_7" / "predictions"
        od_dir.mkdir(parents=True)
        shutil.copyfile(src_cif, od_dir / "6BJ9_sample_0.cif")
        (od_dir / "6BJ9_summary_confidence_sample_0.json").write_text(
            json.dumps(summary_data)
        )
        (od_dir / "6BJ9_full_data_sample_0.json").write_text(
            json.dumps({"token_pair_pae": pae_matrix})
        )
        od_out = OpenDDEOutput([tmp / "opendde_results"], input_params, "6BJ9")
        assert od_out.seeds == ["7"]
        assert len(od_out.af3_pae_files["7"]) == 1
        assert "pae" in od_out.af3_pae_files["7"][0].data

        # 3. ESMFold2 layout: esmfold2_results/esmfold2_results_seed-{1,2}/
        for s in ("1", "2"):
            ef_dir = tmp / "esmfold2_results" / f"esmfold2_results_seed-{s}"
            ef_dir.mkdir(parents=True)
            shutil.copyfile(src_cif, ef_dir / f"6BJ9_seed-{s}_sample-0_model.cif")
            (ef_dir / f"6BJ9_seed-{s}_sample-0_summary_confidences.json").write_text(
                json.dumps(summary_data)
            )
            (ef_dir / f"6BJ9_seed-{s}_sample-0_confidences.json").write_text(
                json.dumps({"pae": pae_matrix})
            )
        ef_out = Esmfold2Output([tmp / "esmfold2_results"], input_params, "6BJ9")
        assert sorted(ef_out.seeds) == ["1", "2"]
        assert len(ef_out.af3_pae_files["1"]) == 1
        assert len(ef_out.af3_pae_files["2"]) == 1

        # 4. get_all_cif_files + create_pae_plots handle all three backends
        outputs = [io_out, od_out, ef_out]
        cif_dict = get_all_cif_files(outputs)
        assert set(cif_dict.keys()) == {"IntelliFold", "OpenDDE", "ESMFold2"}
        assert len(cif_dict["ESMFold2"]) == 2

        plots_dir = tmp / ".plots"
        plots_dir.mkdir()
        plot_map = create_pae_plots(outputs, plots_dir)
        assert len(plot_map) == 4
        for html_file in plot_map.values():
            assert Path(html_file).exists()


def test_af3_to_opendde_templates_and_covalent_bonds(test_data):
    from abcfold.opendde.af3_to_opendde import OpenDDEjson
    from abcfold.opendde.run_opendde import generate_opendde_command

    src_cif = (
        Path(test_data.test_alphafold3_6BJ9_) / "seed-1_sample-0/model.cif"
    ).read_text()
    af3_dict = {
        "name": "cov_tmpl",
        "modelSeeds": [1],
        "sequences": [
            {
                "protein": {
                    "id": ["A", "B"],
                    "sequence": "ACDEFGHIK",
                    "templates": [
                        {
                            "mmcif": src_cif,
                            "queryIndices": [0, 1, 2, 3, 4],
                            "templateIndices": [0, 1, 2, 3, 4],
                        }
                    ],
                }
            },
            {
                "ligand": {
                    "id": ["C", "D"],
                    "ccdCodes": ["ATP"],
                }
            },
            {
                "rna": {
                    "id": ["E"],
                    "sequence": "AUGC",
                    "unpairedMsa": ">q\nAUGC\n",
                }
            },
        ],
        "bondedAtomPairs": [
            [["A", 2, "SG"], ["C", 1, "C1"]],
            [["B", 2, "SG"], ["D", 1, "C1"]],
        ],
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        conv = OpenDDEjson(tmp_dir)
        result = conv.json_to_json(af3_dict)

        assert conv.uses_templates is True
        assert conv.uses_rna_msa is True
        assert conv.template_mmcif_dir is not None
        assert list(conv.template_mmcif_dir.glob("*.cif"))
        tmpl_path = result["sequences"][0]["proteinChain"]["templatesPath"]
        assert Path(tmpl_path).exists()

        assert result["covalent_bonds"] == [
            {
                "entity1": 1,
                "copy1": 1,
                "position1": 2,
                "atom1": "SG",
                "entity2": 2,
                "copy2": 1,
                "position2": 1,
                "atom2": "C1",
            },
            {
                "entity1": 1,
                "copy1": 2,
                "position1": 2,
                "atom1": "SG",
                "entity2": 2,
                "copy2": 2,
                "position2": 1,
                "atom2": "C1",
            },
        ]

        cmd = generate_opendde_command(
            Path(tmp_dir) / "in.json",
            Path(tmp_dir) / "out",
            {"opendde_model": "opendde_v1"},
            use_msa=False,
            use_template=conv.uses_templates,
            use_rna_msa=conv.uses_rna_msa,
        )
        assert cmd[cmd.index("--use_template") + 1] == "true"
        assert cmd[cmd.index("--use_rna_msa") + 1] == "true"


def test_intellifold_preserves_templates_and_bonded_pairs(test_data):
    from abcfold.intellifold.af3_to_intellifold import Intellifoldjson

    templates = [
        {
            "mmcif": "data_t\n#",
            "queryIndices": [0, 1],
            "templateIndices": [0, 1],
        }
    ]
    af3_dict = {
        "name": "if_test",
        "modelSeeds": [1],
        "sequences": [
            {
                "protein": {
                    "id": ["A"],
                    "sequence": "ACDEF",
                    "templates": templates,
                }
            },
            {"ligand": {"id": ["B"], "ccdCodes": ["HEM"]}},
        ],
        "bondedAtomPairs": [[["A", 2, "SG"], ["B", 1, "FE"]]],
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
        result = Intellifoldjson(tmp_dir, create_files=False).json_to_json(af3_dict)
        assert result["sequences"][0]["protein"]["templates"] == templates
        assert result["bondedAtomPairs"] == af3_dict["bondedAtomPairs"]


def test_esmfold2_warns_on_templates_and_bonded_pairs(test_data, caplog):
    from abcfold.esmfold2.af3_to_esmfold2 import Esmfold2json

    af3_dict = {
        "name": "ef_warn",
        "modelSeeds": [1],
        "sequences": [
            {
                "protein": {
                    "id": ["A"],
                    "sequence": "ACDEF",
                    "templates": [{"mmcif": "data_t\n#"}],
                }
            },
            {"ligand": {"id": ["B"], "ccdCodes": ["HEM"]}},
        ],
        "bondedAtomPairs": [[["A", 2, "SG"], ["B", 1, "FE"]]],
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
        with caplog.at_level("WARNING", logger="logger"):
            Esmfold2json(tmp_dir, create_files=False).json_to_json(af3_dict)
        messages = " ".join(r.getMessage() for r in caplog.records)
        assert "does not support structural templates" in messages
        assert "bondedAtomPairs" in messages

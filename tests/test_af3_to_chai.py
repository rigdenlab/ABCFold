import tempfile
from pathlib import Path

import pandas as pd
import pytest

from abcfold.chai1.af3_to_chai import ChaiFasta


def test_af3_to_chai(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        chai_fasta = ChaiFasta(temp_dir, config=test_data.config_dict)

        chai_fasta.json_to_fasta(test_data.test_inputAB_json)

        reference = """>protein|A
GMRES
>protein|B
GMRES
>protein|C
YANEN
>protein|D
(ATP)
>protein|E
(ATP)
>ligand|F
CC(=O)OC1C[NH+]2CCC1CC2
"""

        filename = Path(temp_dir) / "chai1.fasta"

        assert filename.exists()
        with open(filename, "r") as f:
            data = f.read()
        assert data == reference


def test_af3_to_chai_rna(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        chai_fasta = ChaiFasta(temp_dir, config=test_data.config_dict)

        chai_fasta.json_to_fasta(test_data.test_inputRNA_json)

        reference = """>rna|A\nAGCU\n"""

        filename = Path(temp_dir) / "chai1.fasta"

        assert filename.exists()
        with open(filename, "r") as f:
            data = f.read()

        assert data == reference


def test_af3_to_chai_dna(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        chai_fasta = ChaiFasta(temp_dir, config=test_data.config_dict)

        chai_fasta.json_to_fasta(test_data.test_inputDNA_json)

        reference = """>dna|A\nAGCT\n>dna|B\nAGCT\n"""

        filename = Path(temp_dir) / "chai1.fasta"

        assert filename.exists()
        with open(filename, "r") as f:
            data = f.read()

        assert data == reference


def test_af3_to_chai_ligand(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        chai_fasta = ChaiFasta(temp_dir, config=test_data.config_dict)

        chai_fasta.json_to_fasta(test_data.test_inputLIG_json)

        reference = (
            ">protein|A\n"
            "GMRESYANENQFGFKTINSDIHKIVIVGGYGKLGGLFARYLRASGYPISILDREDWAVAESILANADVV"
            "IVSVPINLTLETIERLKPYLTENMLLADLTSVKREPLAKMLEVHTGAVLGLHPMFGADIASMAKQVVVR"
            "CDGRFPERYEWLLEQIQIWGAKIYQTNATEHDHNMTYIQALRHFSTFANGLHLSKQPINLANLLALSSP"
            "IYRLELAMIGRLFAQDAELYADIIMDKSENLAVIETLKQTYDEALTFFENNDRQGFIDAFHKVRDWFGD"
            "YSEQFLKESRQLLQQANDLKQG\n"
            ">protein|B\n"
            "GMRESYANENQFGFKTINSDIHKIVIVGGYGKLGGLFARYLRASGYPISILDREDWAVAESILANADVV"
            "IVSVPINLTLETIERLKPYLTENMLLADLTSVKREPLAKMLEVHTGAVLGLHPMFGADIASMAKQVVVR"
            "CDGRFPERYEWLLEQIQIWGAKIYQTNATEHDHNMTYIQALRHFSTFANGLHLSKQPINLANLLALSSP"
            "IYRLELAMIGRLFAQDAELYADIIMDKSENLAVIETLKQTYDEALTFFENNDRQGFIDAFHKVRDWFGD"
            "YSEQFLKESRQLLQQANDLKQG\n"
            ">protein|C\n"
            "(ATP)\n"
            ">protein|D\n"
            "(ATP)\n"
            ">ligand|E\n"
            "CC(=O)OC1C[NH+]2CCC1CC2\n"
            ">ligand|G\n"
            "CCCCCCCCCCCC(O)=O\n"
            ">ligand|H\n"
            "CCCCCCCCCCCC(O)=O\n"
            ">protein|F\n"
            "(MG)\n"
        )

        filename = Path(temp_dir) / "chai1.fasta"

        assert filename.exists()
        with open(filename, "r") as f:
            data = f.read()
            print(data)

        assert data == reference


def test_af3_to_chai_ptm(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        chai_fasta = ChaiFasta(temp_dir, config=test_data.config_dict)

        chai_fasta.json_to_fasta(test_data.test_inputPTM_json)

        reference = (
            ">protein|A\n"
            "(HY3)VLS(P1L)GEWQL\n"
            ">rna|B\n"
            "(2MG)GC(5MC)\n"
        )

        filename = Path(temp_dir) / "chai1.fasta"

        assert filename.exists()
        with open(filename, "r") as f:
            data = f.read()
            print(data)

        assert data == reference


def test_chai_output_constraints(test_data):
    with tempfile.TemporaryDirectory() as temp_dir:
        chai_fasta = ChaiFasta(temp_dir, config=test_data.config_dict)

        chai_fasta.json_to_fasta(test_data.test_inputBOND_json)

        filename = Path(temp_dir) / "chai1_constraints.csv"

        assert filename.exists()

        df = pd.read_csv(filename)

        assert list(df.columns) == [
            "chainA",
            "res_idxA",
            "chainB",
            "res_idxB",
            "connection_type",
            "confidence",
            "min_distance_angstrom",
            "max_distance_angstrom",
            "comment",
            "restraint_id",
        ]

        assert len(df) == 2

        assert df.iloc[0]["chainA"] == "A"
        assert df.iloc[0]["res_idxA"] == "C387@CA"
        assert df.iloc[0]["chainB"] == "B"
        assert df.iloc[0]["res_idxB"] == "Y101@CA"
        assert df.iloc[0]["connection_type"] == "contact"
        assert df.iloc[0]["confidence"] == 1.0
        assert df.iloc[0]["min_distance_angstrom"] == 0.0
        assert df.iloc[0]["max_distance_angstrom"] == 5.5
        assert df.iloc[0]["comment"] == "Covalent Bond"
        assert df.iloc[0]["restraint_id"] == "restraint_0"


def test_chai_output_msa(test_data):
    pytest.importorskip("chai_lab")
    with tempfile.TemporaryDirectory() as temp_dir:
        chai_fasta = ChaiFasta(temp_dir, config=test_data.config_dict)

        chai_fasta.json_to_fasta(test_data.test_inputAmsa_json)

        filename = (
            Path(temp_dir)
            / "1573f21c6a9eb5fb0727d8661eef242d8c09a481f\
c008b01ba22596b3bf31151.aligned.pqt"
        )

        assert filename.exists()

        df = pd.read_parquet(filename)

        ref_columns = ["sequence", "source_database", "pairing_key", "comment"]
        assert list(df.columns) == ref_columns

        assert len(df) == 4256

        assert (
            df.iloc[0]["sequence"]
            == "GMRESYANENQFGFKTINSDIHKIVIVGGYGKLGGL\
FARYLRASGYPISILDREDWAVAESILANADVVIVSVPINLTLETIERLKPYLTENMLLADLTSVKREPLAKMLEVHT\
GAVLGLHPMFGADIASMAKQVVVRCDGRFPERYEWLLEQIQIWGAKIYQTNATEHDHNMTYIQALRHFSTFANGLHLS\
KQPINLANLLALSSPIYRLELAMIGRLFAQDAELYADIIMDKSENLAVIETLKQTYDEALTFFENNDRQGFIDAFHKV\
RDWFGDYSEQFLKESRQLLQQANDLKQG"
        )
        assert df.iloc[0]["source_database"] == "query"
        assert df.iloc[0]["pairing_key"] == ""
        assert df.iloc[0]["comment"] == "101"


def test_ccd_to_smiles(test_data):
    chai_fasta = ChaiFasta(".", config=test_data.config_dict)

    smiles = chai_fasta.ccd_to_smiles("DAO")
    assert smiles == "CCCCCCCCCCCC(O)=O"

    smiles = chai_fasta.ccd_to_smiles("NOT_A_CCD")
    assert smiles is None


def test_af3_data_json_to_fasta(output_objs):
    pytest.importorskip("chai_lab")
    try:
        af3_json = output_objs.af3_output.input_json
        with tempfile.TemporaryDirectory() as temp_dir:
            chai_fasta = ChaiFasta(temp_dir, config=output_objs.config_dict)
            chai_fasta.json_to_fasta(af3_json)
    except TypeError:
        assert False


def test_chai_ptm_msa_patched(test_data):
    import hashlib
    from unittest import mock

    input_params = {
        "name": "ptm",
        "modelSeeds": [1],
        "sequences": [{"protein": {
            "id": "A",
            "sequence": "MKTAYI",
            "modifications": [{"ptmType": "SEP", "ptmPosition": 2}],
            "unpairedMsa": ">query\nMKTAYI\n>hit\nMKSAYI\n",
        }}],
    }
    written = {}

    def capture_msa(self, msa, file_path):
        written[Path(file_path).name] = msa

    with tempfile.TemporaryDirectory() as temp_dir:
        chai_fasta = ChaiFasta(temp_dir, config=test_data.config_dict)
        with mock.patch.object(ChaiFasta, "msa_to_file", capture_msa):
            chai_fasta.json_to_fasta(input_params)
        fasta = chai_fasta.fasta.read_text()

    expected_name = hashlib.sha256(b"MXTAYI").hexdigest() + ".aligned.pqt"
    assert list(written) == [expected_name]
    assert written[expected_name].splitlines()[1] == "MXTAYI"
    assert fasta == ">protein|A\nM(SEP)TAYI\n"

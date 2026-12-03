import hashlib
import logging
import textwrap
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Optional, Union

import numpy as _  # noqa F401
import pandas as pd
import pyarrow as _  # noqa F401
import requests

from abcfold.af3_converter import AF3Converter, AF3Input, ChainId
from abcfold.output.atoms import VANDERWALLS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


ATOMS_NAMES = sorted(list(VANDERWALLS.keys()), key=len, reverse=True)


class ChaiFasta(AF3Converter):

    backend_name = "Chai-1"

    def __init__(self,
                 working_dir: Union[str, Path],
                 config: dict,
                 create_files: bool = True):
        """
        Object to convert an AlphaFold3 json to a fasta file compatible with CHAI-1

        Args:
            working_dir (Union[str, Path]): working directory to store the fasta file
            config (dict): Configuration dictionary
            create_files (bool): If True, create the fasta and constraints files

        Attributes:
            working_dir (Path): working directory to store the fasta file
            fasta (Path): path to the fasta file
            constraints (Path): path to the constraints file
            msa_file (Optional[Union[str, Path]]): path to the msa file


        """
        super().__init__(working_dir, create_files)
        self.fasta = self.working_dir / "chai1.fasta"
        self.constraints = self.working_dir / "chai1_constraints.csv"
        self.config = config
        self.msa_file: Optional[Union[str, Path]] = None
        self._fasta_parts: list = []
        self._fasta_data: Dict[str, str] = {}

    def bonded_pairs_to_file(self, bonded_pairs, fasta_data: dict):
        """
        Converts bonded pairs to a csv file compatible with CHAI-1

        Args:
            bonded_pairs (list): list of bonded pairs in AF3 format
            fasta_data (dict): dictionary with sequence data relating to IDs

        Returns:
            None
        """

        constraints_headers = [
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
        df = pd.DataFrame(columns=constraints_headers)

        for i, bonded_pair in enumerate(bonded_pairs):
            pair_data = []
            if (
                fasta_data[bonded_pair[0][0]] == "CCD-CODE_PLACEHOLDER"
                or fasta_data[bonded_pair[1][0]] == "CCD-CODE_PLACEHOLDER"
            ):
                logger.warning(
                    "Currently Chai-1 does not support most ccdcode ligands\
 in bonded pairs. This is something that we will be keeping in mind for future\
 updates"
                )
                continue
            if (
                fasta_data[bonded_pair[0][0]] == "LIGAND_PLACEHOLDER"
                or fasta_data[bonded_pair[1][0]] == "LIAGND_PLACEHOLDER"
            ):
                logger.warning(
                    "SMILES Ligand bonded paris are not implemented yet, please \
check back for updates"
                )
                continue

            for pair in bonded_pair:

                chain_id = pair[0]
                seq_idx = pair[1]
                pair_data.append(chain_id)
                res = fasta_data[chain_id][seq_idx - 1]

                pair_data.append(f"{res}{seq_idx}@{pair[2]}")

            row_data = [
                pair_data[0],
                pair_data[1],
                pair_data[2],
                pair_data[3],
                "contact",
                1.0,
                0.0,
                5.5,
                "Covalent Bond",
                f"restraint_{i}",
            ]
            df.loc[i] = row_data

        if not df.empty and self.create_files:
            df.to_csv(self.constraints, sep=",", index=False)

    def msa_to_file(self, msa: str, file_path: Union[str, Path]):
        from abcfold.chai1.check_install import ensure_chai_env
        chai_env = ensure_chai_env(self.config)
        file_path = Path(file_path).absolute()

        code = textwrap.dedent(f"""
    from pathlib import Path
    from tempfile import NamedTemporaryFile
    from chai_lab.data.parsing.msas.aligned_pqt import merge_multi_a3m_to_aligned_dataframe
    from chai_lab.data.parsing.msas.data_source import MSADataSource

    msa_string = {msa!r}
    output_file = Path({str(file_path)!r})

    with NamedTemporaryFile(suffix='.a3m', mode='w') as f:
        f.write(msa_string)
        f.flush()
        df = merge_multi_a3m_to_aligned_dataframe(
            msa_a3m_files={{Path(f.name): MSADataSource.UNIPROT}},
            insert_keys_for_sources='uniprot'
        )

    if not df.empty:
        df.to_parquet(output_file)
    """) # noqa E501

        with NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            script_path = Path(f.name)
            f.write(code)

        try:
            chai_env.run(["python", str(script_path)], quiet=True)
            logger.debug("Successfully wrote PQT file to %s", file_path)
        finally:
            script_path.unlink()

    def json_to_fasta(self, json_file_or_dict: AF3Input) -> str:
        """
        Main function to convert an AlphaFold3 json to a fasta file
        compatible with CHAI-1

        Args:
            json_file_or_dict (Union[dict, str, Path]):
            json file or dictionary

        Returns:
            str: the fasta text (also written to ``self.fasta`` if
            create_files is True)
        """
        return self.convert(json_file_or_dict)

    def _reset(self) -> None:
        super()._reset()
        self._fasta_parts = []
        self._fasta_data = {}

    def add_entity(self, entity_type: str, entity: dict) -> None:
        seq = {entity_type: entity}
        if entity_type == "protein":
            fasta_str, self._fasta_data = self.add_protein(seq, self._fasta_data)
        elif entity_type in ("rna", "dna"):
            fasta_str, self._fasta_data = self.add_nucleotide(
                seq, entity_type, self._fasta_data
            )
        else:
            fasta_str = self.add_ligand(seq, self._fasta_data)
        self._fasta_parts.append(fasta_str)

    def add_bonded_atom_pairs(self, bonded_atom_pairs: list) -> None:
        if self.create_files:
            self.bonded_pairs_to_file(bonded_atom_pairs, self._fasta_data)

    def build_output(self) -> str:
        fasta_text = "".join(self._fasta_parts)
        if self.create_files:
            self.fasta.write_text(fasta_text)
        self._ids = list(self._fasta_data.keys())
        return fasta_text

    def add_protein(self, seq: dict, fasta_data: dict):
        protein_str = ""
        for prot_id in self.as_id_list(seq["protein"]["id"]):
            temp_prot_str, fasta_data = self._add_protein(seq, prot_id, fasta_data)
            protein_str += temp_prot_str
        return protein_str, fasta_data

    def _add_protein(self, seq: dict, prot_id: ChainId, fasta_data: dict):
        sequence = seq["protein"]["sequence"]
        msa = self.get_msa(seq["protein"], "unpairedMsa")
        if msa is not None:
            # Modified residues are written as X, both in the sequence the MSA
            # file is keyed on and in the MSA's query sequence
            replacements = self.ptm_query_replacements(
                seq["protein"].get("modifications")
            )
            residues = list(sequence)
            for idx, residue in replacements.items():
                residues[idx] = residue
            sequence = "".join(residues)
            msa = self.patch_msa_query(msa, replacements)

            seq_hash = hashlib.sha256(sequence.upper().encode()).hexdigest()
            pqt_path = self.working_dir / f"{seq_hash}.aligned.pqt"

            if self.create_files:
                self.msa_to_file(msa=msa, file_path=pqt_path)
        fasta_data[prot_id] = sequence

        if "modifications" in seq["protein"]:
            sequence = self.add_modifications(sequence, seq["protein"]["modifications"])

        protein_str = f">protein|{prot_id}\n{sequence}\n"

        return protein_str, fasta_data

    def add_nucleotide(self, seq: dict, seq_type: str, fasta_data: dict):
        nucleotide_str = ""
        for nucl_id in self.as_id_list(seq[seq_type]["id"]):
            temp_nucl_str, fasta_data = self._add_nucleotide(
                seq, seq_type, nucl_id, fasta_data
            )
            nucleotide_str += temp_nucl_str
        return nucleotide_str, fasta_data

    def _add_nucleotide(
        self, seq: dict, seq_type: str, nucl_id: ChainId, fasta_data: dict
    ):
        sequence = seq[seq_type]["sequence"]
        fasta_data[nucl_id] = sequence

        if "modifications" in seq[seq_type]:
            sequence = self.add_modifications(
                sequence, seq[seq_type]["modifications"]
            )

        nucleotide_str = f">{seq_type}|{nucl_id}\n{sequence}\n"
        return nucleotide_str, fasta_data

    def ccd_to_smiles(self, ccd_id: str):

        assert isinstance(ccd_id, str), "CCD ID must be a string"
        logger.info(f"CCD code found in input: {ccd_id}")
        logger.info("Chai-1 currently only supports SMILES strings for ligands")
        logger.info("Attempting to retrieve SMILES from CCD")
        url = f"http://cactus.nci.nih.gov/chemical/structure/{ccd_id}/smiles"
        response = requests.get(url)
        if response.status_code == 200:
            ccd_data = response.text
            logger.info(f"SMILES retrieved: {ccd_data}")
            return ccd_data
        else:
            logger.warning(f"Could not retrieve SMILES for {ccd_id}")
            return None

    def add_ligand(self, seq: dict, fasta_data: dict):
        lig_ids = self.as_id_list(seq["ligand"]["id"])
        ligand_str = ""
        if "ccdCodes" in seq["ligand"]:
            ccd_codes = self.ccd_codes(seq["ligand"])
            for lig in lig_ids:
                ligand_str += (
                    f">protein|{lig}\n{''.join([f'({ccd})' for ccd in ccd_codes])}\n"
                )
                fasta_data[lig] = "CCD-CODE_PLACEHOLDER"
        if "smiles" in seq["ligand"]:
            for lig in lig_ids:
                ligand_str += f">ligand|{lig}\n{seq['ligand']['smiles']}\n"
                fasta_data[lig] = "SMILES_PLACEHOLDER"

        return ligand_str

    def add_modifications(self, sequence: str, modifications: list) -> str:
        """
        Add modifications to the fasta data

        Args:
            sequence (str): the sequence to add modifications to be added to
            modifications (list): list of modifications to be added

        Returns:
            sequence (str): the sequence with modifications added
        """
        return self.apply_modifications(sequence, modifications)

    def get_atom_name(self, atom: str) -> str:
        for name in ATOMS_NAMES:
            if atom.startswith(name):
                return name
        return ""

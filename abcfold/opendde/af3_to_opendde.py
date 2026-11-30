import json
import logging
import random
import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from abcfold.protenix.af3_to_protenix import ProtenixJson

logger = logging.getLogger("logger")

ENTITY_KEYS = {
    "protein": "proteinChain",
    "dna": "dnaSequence",
    "rna": "rnaSequence",
}


class OpenDDEjson:
    """
    Object to convert an AlphaFold3 json file to an OpenDDE JSON file.

    OpenDDE reads a list of jobs using AlphaFold-Server style entity keys
    (``proteinChain``, ``dnaSequence``, ``rnaSequence``, ``ligand``) rather than
    the single job ``alphafold3`` dialect.
    """

    def __init__(self, working_dir: Union[str, Path], create_files: bool = True):
        self.working_dir = working_dir
        self.seeds: list = [42]
        self.__create_files = create_files
        self.name = ""
        self.opendde_dict: Dict = {}
        self.uses_msa = False
        self.uses_rna_msa = False
        self.uses_templates = False
        self.template_mmcif_dir: Optional[Path] = None
        self.release_dates: Dict[str, Dict[str, str]] = {}
        self._template_counter: int = 0
        self._chain_to_entity_copy: Dict[str, Tuple[int, int]] = {}
        self._entity_counter: int = 0

    def msa_to_file(self, msa: str, file_path: Union[str, Path]):
        """
        Takes a msa string and writes it to a file

        Args:
            msa (str): msa string
            file_path (Union[str, Path]): file path to write the msa to

        Returns:
            None
        """

        with open(file_path, "w") as f:
            f.write(msa)

    def _register_chain_ids(self, chain_ids: List[str]) -> None:
        self._entity_counter += 1
        for copy_idx, cid in enumerate(chain_ids, start=1):
            self._chain_to_entity_copy[cid] = (self._entity_counter, copy_idx)

    def _write_templates_a3m(
        self, query_seq: str, templates: List[Dict[str, Any]]
    ) -> Optional[Path]:
        """
        Stage AF3 inline/path templates as normalised mmCIF files and an
        hmmsearch-style A3M file for OpenDDE's Protenix-derived template loader.

        Args:
            query_seq (str): Target protein sequence
            templates (List[Dict[str, Any]]): AF3 template entries

        Returns:
            Optional[Path]: Path to the written A3M file, or None if no valid
            templates could be staged
        """
        if not templates or not self.__create_files:
            return None

        if self.template_mmcif_dir is None:
            self.template_mmcif_dir = Path(self.working_dir) / "template_mmcifs"
            self.template_mmcif_dir.mkdir(parents=True, exist_ok=True)

        a3m_lines: List[str] = [">query", query_seq]
        written = 0

        for tmpl in templates:
            mmcif_text = tmpl.get("mmcif")
            if not mmcif_text and tmpl.get("mmcifPath"):
                mmcif_path = Path(tmpl["mmcifPath"])
                if mmcif_path.exists():
                    mmcif_text = mmcif_path.read_text()
            if not mmcif_text:
                continue

            synthetic_id = f"t{self._template_counter:03d}"
            self._template_counter += 1
            tmp_cif = self.template_mmcif_dir / f"{synthetic_id}.cif"
            info = ProtenixJson._normalise_template_cif(mmcif_text, tmp_cif)
            if info is None:
                continue

            real_pdb_id, chain_id, tmpl_seq, release_date = info
            pdb_id = real_pdb_id or synthetic_id
            final_cif = self.template_mmcif_dir / f"{pdb_id}.cif"
            if final_cif != tmp_cif:
                tmp_cif.replace(final_cif)

            self.release_dates[pdb_id] = {"release_date": release_date}

            aln = ProtenixJson._build_a3m_alignment(
                query_seq,
                tmpl_seq,
                tmpl.get("queryIndices"),
                tmpl.get("templateIndices"),
            )
            if aln is None:
                continue

            aligned_seq, start_1based, end_1based = aln
            a3m_lines.append(
                f">{pdb_id}_{chain_id}/{start_1based}-{end_1based} "
                f"[subseq from] mol:protein length:{len(tmpl_seq)}"
            )
            a3m_lines.append(aligned_seq)
            written += 1

        if written == 0:
            return None

        random_string = "".join(random.choices(string.ascii_letters, k=5))
        tmpl_dir = Path(self.working_dir) / f"tmpl_{random_string}"
        tmpl_dir.mkdir(parents=True, exist_ok=True)
        a3m_path = tmpl_dir / "templates.a3m"
        a3m_path.write_text("\n".join(a3m_lines) + "\n")
        self.uses_templates = True
        return a3m_path

    def convert_bonded_atom_pairs(
        self, bonded_atom_pairs: List[List[List[Union[str, int]]]]
    ) -> List[Dict[str, Any]]:
        """
        Convert AF3 ``bondedAtomPairs`` to OpenDDE ``covalent_bonds`` entries.

        Args:
            bonded_atom_pairs (List[List[List[Union[str, int]]]]): AF3 bonded
                atom pair specifications

        Returns:
            List[Dict[str, Any]]: OpenDDE covalent bond dictionaries
        """
        covalent_bonds: List[Dict[str, Any]] = []
        for pair in bonded_atom_pairs:
            if len(pair) != 2 or len(pair[0]) != 3 or len(pair[1]) != 3:
                logger.warning("Skipping malformed bondedAtomPairs entry: %s", pair)
                continue
            chain1, pos1, atom1 = pair[0]
            chain2, pos2, atom2 = pair[1]
            ec1 = self._chain_to_entity_copy.get(str(chain1))
            ec2 = self._chain_to_entity_copy.get(str(chain2))
            if ec1 is None or ec2 is None:
                logger.warning(
                    "Skipping bondedAtomPairs entry with unknown chain ID(s): %s",
                    pair,
                )
                continue
            covalent_bonds.append(
                {
                    "entity1": ec1[0],
                    "copy1": ec1[1],
                    "position1": int(pos1),
                    "atom1": str(atom1),
                    "entity2": ec2[0],
                    "copy2": ec2[1],
                    "position2": int(pos2),
                    "atom2": str(atom2),
                }
            )
        return covalent_bonds

    def json_to_json(
        self,
        json_file_or_dict: Union[dict, str, Path],
    ):
        """
        Main function to convert an AF3 json file or dict to an OpenDDE dictionary

        Args:
            json_file_or_dict (Union[dict, str, Path]): json file or dict

        Returns:
            Dict: OpenDDE dictionary
        """
        logger.info("Converting input json to an OpenDDE compatible json file")
        if isinstance(json_file_or_dict, (str, Path)):
            with open(json_file_or_dict, "r") as f:
                json_dict = json.load(f)
        else:
            json_dict = json_file_or_dict

        self._chain_to_entity_copy = {}
        self._entity_counter = 0

        opendde_sequences: List[Dict[str, Any]] = []
        for key, value in json_dict.items():
            if key == "name":
                self.name = value
            if key == "modelSeeds":
                if isinstance(value, list):
                    self.seeds = value
                elif isinstance(value, int):
                    self.seeds = [value]
            if key == "sequences":
                for entry in value:
                    for af3_key, opendde_key in ENTITY_KEYS.items():
                        if af3_key in entry:
                            opendde_sequences.append(
                                {
                                    opendde_key: self.convert_component(
                                        entry[af3_key], af3_key
                                    )
                                }
                            )
                    if "ligand" in entry:
                        opendde_sequences.append(
                            {"ligand": self.convert_ligand(entry["ligand"])}
                        )

        self.opendde_dict = {
            "name": self.name,
            "modelSeeds": self.seeds,
            "sequences": opendde_sequences,
        }

        bonded_pairs = json_dict.get("bondedAtomPairs")
        if bonded_pairs:
            covalent_bonds = self.convert_bonded_atom_pairs(bonded_pairs)
            if covalent_bonds:
                self.opendde_dict["covalent_bonds"] = covalent_bonds

        return self.opendde_dict

    def convert_component(self, seq_dict, entity_type) -> Dict[str, Any]:
        chain_ids = seq_dict.get("id", [])
        if isinstance(chain_ids, str):
            chain_ids = [chain_ids]
        self._register_chain_ids(chain_ids)

        chain: Dict[str, Any] = {
            "sequence": seq_dict["sequence"],
            "count": len(chain_ids) if chain_ids else 1,
        }
        if chain_ids:
            chain["id"] = chain_ids

        modifications = []
        for mod in seq_dict.get("modifications", []):
            if "ptmType" in mod and "ptmPosition" in mod:
                modifications.append(
                    {
                        "ptmType": self.ccd_prefixed(mod["ptmType"]),
                        "ptmPosition": int(mod["ptmPosition"]),
                    }
                )
            elif "modificationType" in mod and "basePosition" in mod:
                modifications.append(
                    {
                        "modificationType": self.ccd_prefixed(
                            mod["modificationType"]
                        ),
                        "basePosition": int(mod["basePosition"]),
                    }
                )
        if modifications:
            chain["modifications"] = modifications

        # OpenDDE takes MSAs as file paths, so any inline AF3 alignment is
        # written out next to the converted input.
        if entity_type in ("protein", "rna"):
            unpaired_msa = seq_dict.get("unpairedMsa")
            unpaired_msa_path = seq_dict.get("unpairedMsaPath")
            if unpaired_msa and self.__create_files:
                random_string = "".join(random.choices(string.ascii_letters, k=5))
                msa_dir = Path(self.working_dir) / random_string
                msa_dir.mkdir(parents=True, exist_ok=True)
                msa_out = msa_dir / "unpaired.a3m"
                self.msa_to_file(unpaired_msa, msa_out)
                chain["unpairedMsaPath"] = msa_out.resolve().as_posix()
                if entity_type == "rna":
                    self.uses_rna_msa = True
                else:
                    self.uses_msa = True
            elif unpaired_msa_path:
                chain["unpairedMsaPath"] = Path(unpaired_msa_path).resolve().as_posix()
                if entity_type == "rna":
                    self.uses_rna_msa = True
                else:
                    self.uses_msa = True

            paired_msa = seq_dict.get("pairedMsa")
            paired_msa_path = seq_dict.get("pairedMsaPath")
            if paired_msa and self.__create_files and entity_type == "protein":
                random_string = "".join(random.choices(string.ascii_letters, k=5))
                msa_dir = Path(self.working_dir) / random_string
                msa_dir.mkdir(parents=True, exist_ok=True)
                msa_out = msa_dir / "paired.a3m"
                self.msa_to_file(paired_msa, msa_out)
                chain["pairedMsaPath"] = msa_out.resolve().as_posix()
                self.uses_msa = True
            elif paired_msa_path and entity_type == "protein":
                chain["pairedMsaPath"] = Path(paired_msa_path).resolve().as_posix()
                self.uses_msa = True

        if entity_type == "protein":
            templates = seq_dict.get("templates")
            if templates and self.__create_files:
                a3m_path = self._write_templates_a3m(seq_dict["sequence"], templates)
                if a3m_path is not None:
                    chain["templatesPath"] = a3m_path.resolve().as_posix()

        return chain

    @staticmethod
    def ccd_prefixed(code: str) -> str:
        """
        Ensure a CCD modification or ligand code carries the ``CCD_`` prefix.

        Args:
            code (str): CCD code with or without ``CCD_`` prefix

        Returns:
            str: Code prefixed with ``CCD_``
        """
        return code if code.startswith("CCD_") else f"CCD_{code}"

    def convert_ligand(self, seq_dict) -> Dict[str, Any]:
        chain_ids = seq_dict.get("id", [])
        if isinstance(chain_ids, str):
            chain_ids = [chain_ids]
        self._register_chain_ids(chain_ids)

        if "ccdCodes" in seq_dict and seq_dict["ccdCodes"]:
            codes = seq_dict["ccdCodes"]
            if isinstance(codes, str):
                codes = [codes]
            # Several CCD codes form one ligand chain, joined by underscores.
            ligand = f"CCD_{'_'.join(codes)}"
        else:
            ligand = seq_dict["smiles"]

        ligand_chain: Dict[str, Any] = {
            "ligand": ligand,
            "count": len(chain_ids) if chain_ids else 1,
        }
        if chain_ids:
            ligand_chain["id"] = chain_ids

        return ligand_chain

    def write_json(self, out_file: Union[str, Path]):
        """
        Write the OpenDDE json to a file

        OpenDDE always reads a list of jobs, even for a single complex.

        Args:
            out_file (Union[str, Path]): output file path

        Returns:
            None
        """

        with open(out_file, "w") as f:
            json.dump([self.opendde_dict], f, indent=4)

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from abcfold.af3_converter import AF3JsonConverter
from abcfold.template_utils import TemplateA3MStager

logger = logging.getLogger("logger")

ENTITY_KEYS = {
    "protein": "proteinChain",
    "dna": "dnaSequence",
    "rna": "rnaSequence",
}


class OpenDDEjson(AF3JsonConverter):
    """
    Object to convert an AlphaFold3 json file to an OpenDDE JSON file.

    OpenDDE reads a list of jobs using AlphaFold-Server style entity keys
    (``proteinChain``, ``dnaSequence``, ``rnaSequence``, ``ligand``) rather than
    the single job ``alphafold3`` dialect.
    """

    backend_name = "OpenDDE"
    # OpenDDE always reads a list of jobs, even for a single complex.
    wrap_output_in_list = True

    def __init__(self, working_dir: Union[str, Path], create_files: bool = True):
        super().__init__(working_dir, create_files)
        self.uses_msa = False
        self.uses_rna_msa = False
        self.uses_templates = False
        self._template_stager: Optional[TemplateA3MStager] = None
        self._sequences: List[Dict[str, Any]] = []
        self._covalent_bonds: List[Dict[str, Any]] = []

    @property
    def template_mmcif_dir(self) -> Optional[Path]:
        """Folder of staged template mmCIFs, or None if no templates."""
        if self._template_stager is None:
            return None
        return self._template_stager.mmcif_dir

    @property
    def release_dates(self) -> Dict[str, Dict[str, str]]:
        """Release dates of the staged templates, keyed by template ID."""
        if self._template_stager is None:
            return {}
        return self._template_stager.release_dates

    def _reset(self) -> None:
        super()._reset()
        self._sequences = []
        self._covalent_bonds = []

    def add_entity(self, entity_type: str, entity: dict) -> None:
        if entity_type == "ligand":
            self._sequences.append({"ligand": self.convert_ligand(entity)})
        else:
            self._sequences.append(
                {ENTITY_KEYS[entity_type]: self.convert_component(entity, entity_type)}
            )

    def add_bonded_atom_pairs(self, bonded_atom_pairs: list) -> None:
        self._covalent_bonds = self.convert_bonded_atom_pairs(bonded_atom_pairs)

    def build_output(self) -> Dict:
        opendde_dict: Dict[str, Any] = {
            "name": self.name,
            "modelSeeds": self.seeds,
            "sequences": self._sequences,
        }
        if self._covalent_bonds:
            opendde_dict["covalent_bonds"] = self._covalent_bonds
        return opendde_dict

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
        if not templates or not self.create_files:
            return None
        if self._template_stager is None:
            self._template_stager = TemplateA3MStager(
                self.working_dir / "template_mmcifs",
                synthetic_id_prefix="t",
                include_query=True,
                header_tag="[subseq from] ",
            )
        a3m_path = self._template_stager.stage(
            query_seq, templates, self._new_path("tmpl_") / "templates.a3m"
        )
        if a3m_path is not None:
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
            ec1 = self._entity_and_copy(chain1)
            ec2 = self._entity_and_copy(chain2)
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

    def convert_component(self, seq_dict, entity_type) -> Dict[str, Any]:
        chain_ids = self.as_id_list(seq_dict.get("id"))
        self._register_chain_ids(chain_ids)

        chain: Dict[str, Any] = {
            "sequence": seq_dict["sequence"],
            "count": len(chain_ids) if chain_ids else 1,
        }
        if chain_ids:
            chain["id"] = chain_ids

        modifications: List[Dict[str, Any]] = []
        for mod in self.iter_modifications(seq_dict.get("modifications")):
            if mod.kind == "ptm":
                modifications.append(
                    {"ptmType": self.ccd_prefixed(mod.ccd), "ptmPosition": mod.position}
                )
            else:
                modifications.append(
                    {
                        "modificationType": self.ccd_prefixed(mod.ccd),
                        "basePosition": mod.position,
                    }
                )
        if modifications:
            chain["modifications"] = modifications

        # OpenDDE takes MSAs as file paths, so any inline AF3 alignment is
        # written out next to the converted input.
        if entity_type in ("protein", "rna"):
            uses_msa = False
            unpaired_dir = self._write_msa_files(
                {"unpaired.a3m": seq_dict.get("unpairedMsa")}
            )
            if unpaired_dir is not None:
                chain["unpairedMsaPath"] = (unpaired_dir / "unpaired.a3m").as_posix()
                uses_msa = True
            elif seq_dict.get("unpairedMsaPath"):
                chain["unpairedMsaPath"] = (
                    Path(seq_dict["unpairedMsaPath"]).resolve().as_posix()
                )
                uses_msa = True

            if uses_msa and entity_type == "rna":
                self.uses_rna_msa = True
            elif uses_msa:
                self.uses_msa = True

            if entity_type == "protein":
                paired_dir = self._write_msa_files(
                    {"paired.a3m": seq_dict.get("pairedMsa")}
                )
                if paired_dir is not None:
                    chain["pairedMsaPath"] = (paired_dir / "paired.a3m").as_posix()
                    self.uses_msa = True
                elif seq_dict.get("pairedMsaPath"):
                    chain["pairedMsaPath"] = (
                        Path(seq_dict["pairedMsaPath"]).resolve().as_posix()
                    )
                    self.uses_msa = True

        if entity_type == "protein":
            templates = seq_dict.get("templates")
            if templates and self.create_files:
                a3m_path = self._write_templates_a3m(seq_dict["sequence"], templates)
                if a3m_path is not None:
                    chain["templatesPath"] = a3m_path.resolve().as_posix()

        return chain

    def convert_ligand(self, seq_dict) -> Dict[str, Any]:
        chain_ids = self.as_id_list(seq_dict.get("id"))
        self._register_chain_ids(chain_ids)

        codes = self.ccd_codes(seq_dict)
        if codes:
            # Several CCD codes form one ligand chain, joined by underscores.
            ligand = self.ccd_prefixed("_".join(codes))
        else:
            ligand = seq_dict["smiles"]

        ligand_chain: Dict[str, Any] = {
            "ligand": ligand,
            "count": len(chain_ids) if chain_ids else 1,
        }
        if chain_ids:
            ligand_chain["id"] = chain_ids

        return ligand_chain

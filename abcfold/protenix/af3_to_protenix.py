import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from abcfold.af3_converter import AF3JsonConverter
from abcfold.template_utils import TemplateA3MStager

logger = logging.getLogger("logger")


ION_CCD_CODES = [
    # alkali / alkaline earth
    "LI", "NA", "K", "RB", "CS",
    "MG", "CA", "SR", "BA",
    # transition metals
    "ZN", "FE", "FE2", "FE3", "CU", "MN", "CO", "NI",
    "CD", "HG",
    # halides
    "F", "CL", "BR", "I",
]

# Maximum distance (Angstroms) for bonded atom pairs between polymers
CONTACT_MAX_DISTANCE = 6

ENTITY_KEYS = {
    "protein": "proteinChain",
    "rna": "rnaSequence",
    "dna": "dnaSequence",
}


class ProtenixJson(AF3JsonConverter):
    """
    Object to convert an AlphaFold3 json file to a Protenix JSON file.
    """

    backend_name = "Protenix"
    wrap_output_in_list = True

    def __init__(self, working_dir: Union[str, Path], create_files: bool = True):
        super().__init__(working_dir, create_files)
        self.release_dates_path: Optional[Path] = None
        self.obsolete_pdbs_path: Optional[Path] = None
        self._template_stager: Optional[TemplateA3MStager] = None
        self._sequences: List[Dict[str, Any]] = []
        self._covalent_bonds: List[Dict[str, Any]] = []
        self._contacts: List[Dict[str, Any]] = []
        self._ligand_chains: set = set()

    @property
    def template_mmcif_dir(self) -> Optional[Path]:
        """
        Folder of the template mmCIFs, or None if there are no templates
        """
        if self._template_stager is None:
            return None
        return self._template_stager.mmcif_dir

    @property
    def _release_dates(self) -> Dict[str, Dict[str, str]]:
        if self._template_stager is None:
            return {}
        return self._template_stager.release_dates

    def _reset(self) -> None:
        super()._reset()
        self._sequences = []
        self._covalent_bonds = []
        self._contacts = []
        self._ligand_chains = set()

    def add_entity(self, entity_type: str, entity: dict) -> None:
        if entity_type == "ligand":
            self._sequences.append(self.convert_ligand(entity))
        else:
            self._sequences.append(self.convert_polymer(entity, entity_type))

    def add_bonded_atom_pairs(self, bonded_atom_pairs: list) -> None:
        # Protenix only bonds ligands covalently, so pairs between polymers
        # become distance restraints
        ligand_pairs, polymer_pairs = [], []
        for pair in bonded_atom_pairs:
            chains = {str(atom[0]) for atom in pair if len(atom) == 3}
            if chains & self._ligand_chains:
                ligand_pairs.append(pair)
            else:
                polymer_pairs.append(pair)
        self._covalent_bonds = self.convert_bonded_atom_pairs(ligand_pairs)
        if polymer_pairs:
            logger.info(
                "Protenix cannot bond polymer atoms covalently; adding "
                "bondedAtomPairs between polymers as distance restraints "
                "(<= %s A)",
                CONTACT_MAX_DISTANCE,
            )
            self._contacts = self.convert_contacts(polymer_pairs)

    def build_output(self) -> Dict:
        protenix_dict: Dict[str, Any] = {
            "name": self.name,
            "modelSeeds": self.seeds,
            "sequences": self._sequences,
        }
        if self._covalent_bonds:
            protenix_dict["covalent_bonds"] = self._covalent_bonds
        if self._contacts:
            protenix_dict["constraint"] = {"contact": self._contacts}

        if self._release_dates and self.create_files:
            self.release_dates_path = (
                self.working_dir / "template_release_dates.json"
            )
            self.release_dates_path.write_text(json.dumps(self._release_dates))
            self.obsolete_pdbs_path = (
                self.working_dir / "template_obsolete_pdbs.json"
            )
            self.obsolete_pdbs_path.write_text("{}")

        return protenix_dict

    def _write_templates_a3m(self, query_seq: str, templates: list) -> Optional[Path]:
        """
        Write AF3 templates as mmCIFs and a Protenix A3M file

        Args:
            query_seq (str): Target query protein sequence
            templates (list): AF3 template dicts

        Returns:
            Optional[Path]: Path to the written A3M file, or None if no valid
            templates could be staged
        """
        if not self.create_files:
            return None
        if self._template_stager is None:
            self._template_stager = TemplateA3MStager(
                self.working_dir / "template_mmcif", synthetic_id_prefix="x"
            )
        return self._template_stager.stage(
            query_seq, templates, self._new_path("templates_", ".a3m")
        )

    def convert_polymer(self, seq_dict: dict, entity_type: str) -> Dict[str, Any]:
        """
        Convert an AF3 protein, RNA or DNA entity to a Protenix sequence

        Args:
            seq_dict (dict): AF3 entity
            entity_type (str): "protein", "rna" or "dna"

        Returns:
            Dict[str, Any]: Protenix sequence
        """
        sequence = seq_dict["sequence"]
        chain_ids = self.as_id_list(seq_dict.get("id"))
        self._register_chain_ids(chain_ids)

        chain: Dict[str, Any] = {
            "sequence": sequence,
            "count": len(chain_ids) if chain_ids else 1,
        }

        modifications = seq_dict.get("modifications")
        if modifications:
            prefixed = []
            for mod in modifications:
                m = dict(mod)
                for key in ("ptmType", "modificationType"):
                    if key in m:
                        m[key] = self.ccd_prefixed(str(m[key]))
                prefixed.append(m)
            chain["modifications"] = prefixed

        if entity_type == "protein":
            msa_dir = self._write_msa_files(
                {
                    "non_pairing.a3m": self.get_msa(seq_dict, "unpairedMsa"),
                    "pairing.a3m": self.get_msa(seq_dict, "pairedMsa"),
                }
            )
            if msa_dir is not None:
                chain["msa"] = {
                    "precomputed_msa_dir": msa_dir.as_posix(),
                    "pairing_db": "uniref100",
                }

            templates = seq_dict.get("templates")
            if templates and self.create_files:
                a3m_path = self._write_templates_a3m(sequence, templates)
                if a3m_path is not None:
                    chain["templatesPath"] = a3m_path.resolve().as_posix()

        return {ENTITY_KEYS[entity_type]: chain}

    def convert_protein(self, seq_dict) -> Dict[str, Any]:
        return self.convert_polymer(seq_dict, "protein")

    def convert_rna(self, seq_dict) -> Dict[str, Any]:
        return self.convert_polymer(seq_dict, "rna")

    def convert_dna(self, seq_dict) -> Dict[str, Any]:
        return self.convert_polymer(seq_dict, "dna")

    def convert_ligand(self, seq_dict) -> Dict[str, Any]:
        chain_ids = self.as_id_list(seq_dict.get("id"))
        self._register_chain_ids(chain_ids)
        self._ligand_chains.update(str(chain_id) for chain_id in chain_ids)
        count = len(chain_ids) if chain_ids else 1

        codes = self.ccd_codes(seq_dict)
        if codes:
            # Several CCD codes form one ligand chain, joined by underscores.
            ligand = self.ccd_prefixed("_".join(codes))
        else:
            ligand = seq_dict["smiles"]

        if len(codes) == 1 and codes[0].upper() in ION_CCD_CODES:
            return {"ion": {"ion": ligand, "count": count}}
        return {"ligand": {"ligand": ligand, "count": count}}

    def convert_bonded_atom_pairs(
        self, bonded_atom_pairs: List[List[List[Union[str, int]]]]
    ) -> List[Dict[str, Any]]:
        """
        Convert AF3 bondedAtomPairs that involve a ligand to Protenix
        covalent_bonds

        Args:
            bonded_atom_pairs (List[List[List[Union[str, int]]]]): AF3 bonded
                atom pairs

        Returns:
            List[Dict[str, Any]]: Protenix covalent bonds
        """
        bonds = self.entity_copy_bonds(bonded_atom_pairs)
        for bond in bonds:
            for key in ("entity1", "position1", "entity2", "position2"):
                bond[key] = str(bond[key])
        return bonds

    def convert_contacts(
        self, bonded_atom_pairs: List[List[List[Union[str, int]]]]
    ) -> List[Dict[str, Any]]:
        """
        Convert AF3 bondedAtomPairs to Protenix atom contact restraints

        Args:
            bonded_atom_pairs (List[List[List[Union[str, int]]]]): AF3 bonded
                atom pairs

        Returns:
            List[Dict[str, Any]]: Protenix contacts
        """
        contacts = []
        for bond in self.entity_copy_bonds(bonded_atom_pairs):
            contacts.append(
                {
                    "atom1": [
                        str(bond["entity1"]),
                        bond["copy1"],
                        bond["position1"],
                        bond["atom1"],
                    ],
                    "atom2": [
                        str(bond["entity2"]),
                        bond["copy2"],
                        bond["position2"],
                        bond["atom2"],
                    ],
                    "max_distance": CONTACT_MAX_DISTANCE,
                    "min_distance": 0,
                }
            )
        return contacts

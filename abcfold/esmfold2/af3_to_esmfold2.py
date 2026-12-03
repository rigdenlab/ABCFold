import logging
from pathlib import Path
from typing import Any, Dict, List, Union

from abcfold.af3_converter import AF3JsonConverter

logger = logging.getLogger("logger")


# ESMFold2 has no command line interface and no input file format: a complex is
# built in Python as a StructurePredictionInput. This writes the intermediate
# description that abcfold's generated runner turns into that object.
class Esmfold2json(AF3JsonConverter):
    """
    Object to convert an AlphaFold3 json file to an ESMFold2 input description.
    """

    backend_name = "ESMFold2"
    supports_templates = False
    supports_bonded_pairs = False

    def __init__(self, working_dir: Union[str, Path], create_files: bool = True):
        super().__init__(working_dir, create_files)
        self.uses_msa = False
        self._sequences: List[Dict[str, Any]] = []

    def _reset(self) -> None:
        super()._reset()
        self.uses_msa = False
        self._sequences = []

    def add_entity(self, entity_type: str, entity: dict) -> None:
        if entity_type == "ligand":
            self._sequences.append(self.convert_ligand(entity))
        else:
            self._sequences.append(self.convert_component(entity, entity_type))

    def build_output(self) -> Dict:
        return {
            "name": self.name,
            "seeds": self.seeds,
            "sequences": self._sequences,
        }

    def convert_component(self, seq_dict, entity_type) -> Dict[str, Any]:
        chain_ids = self.as_id_list(seq_dict.get("id"))
        self._register_chain_ids(chain_ids)

        chain: Dict[str, Any] = {
            "type": entity_type,
            "id": chain_ids,
            "sequence": seq_dict["sequence"],
        }

        # AF3 positions are 1-based, ESMFold2 Modification.position is
        # zero-indexed.
        modifications = [
            {"position": mod.position - 1, "ccd": mod.ccd}
            for mod in self.iter_modifications(seq_dict.get("modifications"))
        ]
        if modifications:
            chain["modifications"] = modifications

        # DNAInput carries no alignment.
        if entity_type in ("protein", "rna"):
            unpaired_msa = seq_dict.get("unpairedMsa")
            unpaired_msa_path = seq_dict.get("unpairedMsaPath")
            msa_dir = self._write_msa_files({"unpaired.a3m": unpaired_msa})
            if msa_dir is not None:
                chain["msa_path"] = (msa_dir / "unpaired.a3m").as_posix()
                self.uses_msa = True
            elif unpaired_msa_path:
                chain["msa_path"] = Path(unpaired_msa_path).resolve().as_posix()
                self.uses_msa = True

        return chain

    def convert_ligand(self, seq_dict) -> Dict[str, Any]:
        chain_ids = self.as_id_list(seq_dict.get("id"))
        self._register_chain_ids(chain_ids)

        ligand: Dict[str, Any] = {"type": "ligand", "id": chain_ids}

        codes = self.ccd_codes(seq_dict)
        if codes:
            # LigandInput.ccd rejects a bare string and requires a list.
            ligand["ccd"] = codes
        else:
            ligand["smiles"] = seq_dict["smiles"]

        return ligand

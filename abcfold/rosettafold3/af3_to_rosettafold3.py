import logging
from pathlib import Path
from typing import Any, Dict, List, Union

from abcfold.af3_converter import AF3JsonConverter

logger = logging.getLogger("logger")


class Rosettafoldjson(AF3JsonConverter):
    """
    Object to convert an AlphaFold3 json file to a RosettaFold3 JSON file.
    """

    backend_name = "RoseTTAFold3"
    supports_templates = False
    supports_bonded_pairs = False
    wrap_output_in_list = True

    def __init__(self, working_dir: Union[str, Path], create_files: bool = True):
        super().__init__(working_dir, create_files)
        self._components: List[Dict[str, Any]] = []

    def _reset(self) -> None:
        super()._reset()
        self._components = []

    def add_entity(self, entity_type: str, entity: dict) -> None:
        chain_ids = self.as_id_list(entity.get("id"))
        self._register_chain_ids(chain_ids)
        for chain_id in chain_ids:
            if entity_type == "ligand":
                self._components.append(self.convert_ligand(entity))
            else:
                self._components.append(self.convert_component(entity, chain_id))

    def build_output(self) -> Dict:
        return {
            "name": self.name,
            "components": self._components,
        }

    def convert_component(self, seq_dict, chain_id) -> Dict[str, Any]:
        chain: Dict[str, Any] = {
            "seq": self.apply_modifications(
                seq_dict["sequence"], seq_dict.get("modifications")
            ),
            "chain_id": chain_id,
        }

        # Modified residues are written as X in the MSA's query sequence
        msa = self.get_msa(seq_dict, "unpairedMsa")
        if msa:
            msa = self.patch_msa_query(
                msa, self.ptm_query_replacements(seq_dict.get("modifications"))
            )
        msa_dir = self._write_msa_files({"colabfold_main.a3m": msa})
        if msa_dir is not None:
            chain["msa_path"] = (msa_dir / "colabfold_main.a3m").as_posix()

        return chain

    def convert_ligand(self, seq_dict) -> Dict[str, Any]:
        ligand_chain = {}

        codes = self.ccd_codes(seq_dict)
        if codes:
            ligand_chain["ccd_code"] = codes[0]
        else:
            ligand_chain["smiles"] = seq_dict["smiles"]

        return ligand_chain

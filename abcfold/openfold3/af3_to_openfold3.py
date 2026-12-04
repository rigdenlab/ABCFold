import logging
from pathlib import Path
from typing import Any, Dict, List, Union

from abcfold.af3_converter import AF3JsonConverter
from abcfold.template_utils import write_template_cifs

logger = logging.getLogger("logger")


class OpenfoldJson(AF3JsonConverter):
    """
    Object to convert an AlphaFold3 json file to a OpenFold 3 JSON file.
    """

    backend_name = "OpenFold 3"
    supports_bonded_pairs = False

    def __init__(self, working_dir: Union[str, Path], create_files: bool = True):
        super().__init__(working_dir, create_files)
        self._use_templates = False
        self._use_msas = False
        self._chains: List[Dict[str, Any]] = []

    def _reset(self) -> None:
        super()._reset()
        self._use_templates = False
        self._use_msas = False
        self._chains = []

    def add_entity(self, entity_type: str, entity: dict) -> None:
        self._register_chain_ids(self.as_id_list(entity.get("id")))
        if entity_type == "ligand":
            chain = self.convert_ligand(entity)
        else:
            chain = self.convert_polymer(entity, entity_type)
        if chain.get("main_msa_file_paths"):
            self._use_msas = True
        self._chains.append(chain)

    def build_output(self) -> Dict:
        query: Dict[str, Any] = {}
        if self._use_msas:
            query["use_msas"] = True
            query["use_main_msas"] = True
            query["use_paired_msas"] = False
        query["chains"] = self._chains
        return {"queries": {self.name: query}}

    def convert_polymer(self, seq_dict: dict, entity_type: str) -> Dict[str, Any]:
        """
        Convert an AF3 protein, RNA or DNA entity to an OpenFold 3 chain

        Args:
            seq_dict (dict): AF3 entity
            entity_type (str): "protein", "rna" or "dna"

        Returns:
            Dict[str, Any]: OpenFold 3 chain
        """
        chain: Dict[str, Any] = {
            "molecule_type": entity_type,
            "chain_ids": seq_dict.get("id", []),
            "sequence": seq_dict["sequence"],
        }

        modifications = list(self.iter_modifications(seq_dict.get("modifications")))
        if modifications:
            chain["non_canonical_residues"] = {
                str(mod.position): mod.ccd for mod in modifications
            }

        if entity_type == "protein":
            templates = seq_dict.get("templates")
            if templates and self.create_files:
                cif_paths = write_template_cifs(
                    templates, self.working_dir, normalise=False
                )
                if cif_paths:
                    chain["template_cif_paths"] = cif_paths
                    self._use_templates = True

            msa_dir = self._write_msa_files(
                {"colabfold_main.a3m": self.get_msa(seq_dict, "unpairedMsa")}
            )
            if msa_dir is not None:
                chain["main_msa_file_paths"] = [msa_dir.as_posix()]

        return chain

    def convert_protein(self, seq_dict) -> Dict[str, Any]:
        return self.convert_polymer(seq_dict, "protein")

    def convert_rna(self, seq_dict) -> Dict[str, Any]:
        return self.convert_polymer(seq_dict, "rna")

    def convert_dna(self, seq_dict) -> Dict[str, Any]:
        return self.convert_polymer(seq_dict, "dna")

    def convert_ligand(self, seq_dict) -> Dict[str, Any]:
        ligand_chain: Dict[str, Any] = {
            "molecule_type": "ligand",
            "chain_ids": seq_dict.get("id", []),
        }

        codes = self.ccd_codes(seq_dict)
        if codes:
            ligand_chain["ccd_codes"] = codes[0]
        else:
            ligand_chain["smiles"] = seq_dict["smiles"]

        return ligand_chain

    def write_yaml(self, out_file: Union[str, Path]):
        """
        Write the OpenFold 3 runner yaml file

        Args:
            out_file (Union[str, Path]): output file path

        Returns:
            str: the yaml text
        """
        seeds_str = f"[{', '.join(str(s) for s in self.seeds)}]"

        lines = [
            "model_update:",
            "  presets:",
            "    - predict",
            "    - low_mem",
            "  custom:",
            "    settings:",
            "      memory:",
            "        eval:",
            "          use_cueq_triangle_kernels: true",
            "          use_deepspeed_evo_attention: false",
            "experiment_settings:",
            "  mode: predict",
            f"  seeds: {seeds_str}",
            f"  use_templates: {str(self._use_templates).lower()}",
        ]

        yaml_string = "\n".join(lines)

        try:
            if self.create_files:
                Path(out_file).write_text(yaml_string)
        except Exception:
            logger.debug("Could not write yaml to %s", out_file)

        return yaml_string

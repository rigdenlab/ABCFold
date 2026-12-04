import logging
from pathlib import Path
from typing import Dict, Union

from abcfold.af3_converter import AF3JsonConverter
from abcfold.alphafold3.ccd_one_letter import CCD_NAME_TO_ONE_LETTER

logger = logging.getLogger("logger")

# IntelliFold v2 runs a vendored AlphaFold 3 JAX engine, so it reads the AF3
# dialect directly. Version 2 of the dialect is the lowest that accepts the
# *Path fields used for templates and alignments.
AF3_DIALECT = "alphafold3"
AF3_VERSION = 2


class Intellifoldjson(AF3JsonConverter):
    """
    Object to convert an AlphaFold3 json file to an IntelliFold JSON file.

    IntelliFold v2 consumes the AlphaFold 3 dialect, so this normalises the
    input rather than remapping it: seeds are collected, and any chain carrying
    an unpaired alignment gets an explicit empty ``pairedMsa`` so the engine
    does not attempt its own pairing.
    """

    backend_name = "IntelliFold"

    def __init__(self, working_dir: Union[str, Path], create_files: bool = True):
        super().__init__(working_dir, create_files)
        self.uses_msa = False
        self._af3: Dict = {}

    def _reset(self) -> None:
        super()._reset()
        self.uses_msa = False

    def _prepare(self, af3: dict) -> None:
        # A copy of the input, edited in place and returned as the output
        self._af3 = af3
        af3["modelSeeds"] = self.seeds

    def add_entity(self, entity_type: str, entity: dict) -> None:
        self._register_chain_ids(self.as_id_list(entity.get("id")))
        if entity_type not in ("protein", "rna"):
            return

        if entity.get("unpairedMsa") or entity.get("unpairedMsaPath"):
            self.uses_msa = True
            # An explicit empty pairedMsa is required whenever unpairedMsa is
            # set by hand.
            if entity_type == "protein" and not entity.get("pairedMsaPath"):
                entity["pairedMsa"] = entity.get("pairedMsa", "")
            # Like AlphaFold 3, IntelliFold maps PTM residues in the query
            # sequence to their CCD parent 1-letter codes before checking that
            # the first MSA sequence matches the query.
            if entity_type == "protein" and entity.get("unpairedMsa"):
                entity["unpairedMsa"] = self.patch_msa_query(
                    entity["unpairedMsa"],
                    self.ptm_query_replacements(
                        entity.get("modifications"), CCD_NAME_TO_ONE_LETTER
                    ),
                )

        if entity_type == "protein":
            entity.setdefault("templates", [])

    def add_bonded_atom_pairs(self, bonded_atom_pairs: list) -> None:
        """
        Bonded atom pairs are passed through in the AF3 input unchanged

        Args:
            bonded_atom_pairs (list): AF3 bonded atom pairs
        """

    def build_output(self) -> Dict:
        self._af3["dialect"] = AF3_DIALECT
        self._af3["version"] = max(
            int(self._af3.get("version", AF3_VERSION)), AF3_VERSION
        )
        return self._af3

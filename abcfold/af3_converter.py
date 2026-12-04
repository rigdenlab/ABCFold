"""
Shared base class for converting AlphaFold3 input JSON into the input format of
another structure predictor (Boltz, Chai-1, Protenix, OpenFold3, ...).

Each predictor gets a subclass that implements three hooks:

* ``add_entity``: handle one AF3 ``protein`` / ``rna`` / ``dna`` / ``ligand``
  entry
* ``add_bonded_atom_pairs``: handle AF3 ``bondedAtomPairs`` (only called when
  ``supports_bonded_pairs`` is True)
* ``build_output``: assemble and return the converted input

Predictors whose input is a JSON document subclass ``AF3JsonConverter``, which
adds ``json_to_json`` and ``write_json``.

``convert`` drives those hooks and handles the steps every predictor shares:
loading the input, reading ``name`` and ``modelSeeds``, and warning about AF3
features the predictor can't use.
"""

import copy
import json
import logging
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import (Any, Dict, Iterator, List, Mapping, NamedTuple, Optional,
                    Tuple, Union)

logger = logging.getLogger("logger")

DEFAULT_SEEDS = [42]
ENTITY_TYPES = ("protein", "rna", "dna", "ligand")

ChainId = Union[str, int]
AF3Input = Union[dict, str, Path]


class Modification(NamedTuple):
    """A residue modification read from an AF3 entity."""

    position: int  # 1-based, as in AF3
    ccd: str
    kind: str  # "ptm" (protein) or "base" (RNA/DNA)


class AF3Converter(ABC):
    """
    Base class for objects that convert an AlphaFold3 input JSON into another
    predictor's input format.

    Args:
        working_dir (Union[str, Path]): Directory for any files the converted
            input refers to (MSAs, templates, ...)
        create_files (bool): If False, convert without writing anything to disk
            (used when re-reading an input after a run, e.g. for chain IDs)

    Attributes:
        working_dir (Path): Directory for files the converted input refers to
        name (str): Job name from the AF3 input
        seeds (List[int]): Model seeds from the AF3 input
        output (Any): The converted input, set by ``convert``
    """

    #: Name used in log messages
    backend_name: str = "the target predictor"
    #: Whether the predictor can use AF3 structural templates
    supports_templates: bool = True
    #: Whether the predictor can use AF3 ``bondedAtomPairs``
    supports_bonded_pairs: bool = True

    def __init__(self, working_dir: Union[str, Path], create_files: bool = True):
        self.working_dir = Path(working_dir)
        self.name: str = ""
        self.seeds: List[int] = list(DEFAULT_SEEDS)
        self.output: Any = None
        self._create_files = create_files
        self._ids: List[ChainId] = []
        self._chain_to_entity_copy: Dict[ChainId, Tuple[int, int]] = {}
        self._entity_counter: int = 0

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def convert(self, json_file_or_dict: AF3Input) -> Any:
        """
        Convert an AF3 input JSON file or dict to this predictor's format.

        The input is never modified: dicts are deep-copied before conversion.

        Args:
            json_file_or_dict (Union[dict, str, Path]): AF3 json file or dict

        Returns:
            Any: The converted input (also stored as ``self.output``)
        """
        logger.info("Converting input json to %s format", self.backend_name)
        af3 = self.load_af3_json(json_file_or_dict)

        self._reset()
        self.name = af3.get("name", "")
        self.seeds = self.parse_seeds(af3.get("modelSeeds"))
        self._prepare(af3)

        for entry in af3.get("sequences", []):
            for entity_type in ENTITY_TYPES:
                if entity_type in entry:
                    self._warn_if_templates_unsupported(
                        entity_type, entry[entity_type]
                    )
                    self.add_entity(entity_type, entry[entity_type])

        bonded_pairs = af3.get("bondedAtomPairs")
        if bonded_pairs and isinstance(bonded_pairs, list):
            if self.supports_bonded_pairs:
                self.add_bonded_atom_pairs(bonded_pairs)
            else:
                logger.warning(
                    "%s does not support AF3 bondedAtomPairs in ABCFold; "
                    "ignoring bondedAtomPairs",
                    self.backend_name,
                )

        self.output = self.build_output()
        return self.output

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------
    def _reset(self) -> None:
        """Clear state from any previous ``convert`` call."""
        self._ids = []
        self._chain_to_entity_copy = {}
        self._entity_counter = 0

    def _prepare(self, af3: dict) -> None:
        """Called after name and seeds are read, before any entity is added."""

    @abstractmethod
    def add_entity(self, entity_type: str, entity: dict) -> None:
        """
        Add one AF3 entity to the converted input.

        Args:
            entity_type (str): One of "protein", "rna", "dna", "ligand"
            entity (dict): The AF3 entity dict (e.g. ``entry["protein"]``)
        """

    def add_bonded_atom_pairs(self, bonded_atom_pairs: list) -> None:
        """Add AF3 ``bondedAtomPairs``; required if supports_bonded_pairs."""
        raise NotImplementedError(
            f"{type(self).__name__} sets supports_bonded_pairs but does not "
            "implement add_bonded_atom_pairs"
        )

    @abstractmethod
    def build_output(self) -> Any:
        """Assemble and return the converted input."""

    # ------------------------------------------------------------------
    # Input helpers
    # ------------------------------------------------------------------
    @staticmethod
    def load_af3_json(json_file_or_dict: AF3Input) -> dict:
        """
        Load an AF3 input from a file, or deep-copy it if given as a dict, so
        conversion never changes the caller's data.
        """
        if isinstance(json_file_or_dict, (str, Path)):
            with open(json_file_or_dict, "r") as f:
                return json.load(f)
        return copy.deepcopy(json_file_or_dict)

    @staticmethod
    def parse_seeds(model_seeds: Any) -> List[int]:
        """
        Read AF3 ``modelSeeds`` (an int or a list), falling back to the default
        seed when it is missing or empty.
        """
        if isinstance(model_seeds, int):
            return [model_seeds]
        if isinstance(model_seeds, list) and model_seeds:
            return list(model_seeds)
        return list(DEFAULT_SEEDS)

    @staticmethod
    def as_id_list(ids: Any) -> List[ChainId]:
        """Return AF3 chain ``id`` (a single id or a list of ids) as a list."""
        if ids is None:
            return []
        if isinstance(ids, (list, tuple)):
            return list(ids)
        return [ids]

    @staticmethod
    def ccd_codes(ligand: dict) -> List[str]:
        """Return a ligand's ``ccdCodes`` (a single code or a list) as a list."""
        codes = ligand.get("ccdCodes") or []
        return [codes] if isinstance(codes, str) else list(codes)

    @staticmethod
    def iter_modifications(modifications: Optional[list]) -> Iterator[Modification]:
        """
        Yield modifications in either AF3 form: protein ``ptmType`` /
        ``ptmPosition`` or nucleotide ``modificationType`` / ``basePosition``.
        Entries in neither form are skipped.
        """
        for mod in modifications or []:
            if "ptmType" in mod and "ptmPosition" in mod:
                yield Modification(int(mod["ptmPosition"]), mod["ptmType"], "ptm")
            elif "modificationType" in mod and "basePosition" in mod:
                yield Modification(
                    int(mod["basePosition"]), mod["modificationType"], "base"
                )

    @classmethod
    def apply_modifications(cls, sequence: str, modifications: Optional[list]) -> str:
        """
        Replace each modified residue with ``(CCD)``, e.g. ``MKT`` with a SEP
        at position 2 becomes ``M(SEP)T``.
        """
        residues = list(sequence)
        for mod in cls.iter_modifications(modifications):
            residues[mod.position - 1] = f"({mod.ccd})"
        return "".join(residues)

    @staticmethod
    def ccd_prefixed(code: str) -> str:
        """Ensure a CCD code carries the ``CCD_`` prefix."""
        return code if code.startswith("CCD_") else f"CCD_{code}"

    @staticmethod
    def patch_msa_query(msa: str, replacements: Mapping[int, str]) -> str:
        """
        Return ``msa`` with residues of its query (first) sequence replaced.

        Args:
            msa (str): A3M alignment; line 2 must hold the query sequence
            replacements (Mapping[int, str]): 0-based position -> new residue

        Returns:
            str: The patched alignment (unchanged if it has no query line)
        """
        lines = msa.splitlines()
        if len(lines) < 2 or not replacements:
            return msa
        query = list(lines[1])
        for idx, residue in replacements.items():
            if 0 <= idx < len(query):
                query[idx] = residue
        lines[1] = "".join(query)
        return "\n".join(lines)

    @classmethod
    def ptm_query_replacements(
        cls,
        modifications: Optional[list],
        one_letter: Optional[Mapping[str, str]] = None,
    ) -> Dict[int, str]:
        """
        Map each protein PTM to the residue that replaces it in an MSA query,
        for use with ``patch_msa_query``.

        Args:
            modifications (Optional[list]): AF3 modifications
            one_letter (Optional[Mapping[str, str]]): CCD code -> parent
                one-letter code. If given, PTMs are replaced by their parent
                residue (and PTMs missing from it are left alone); otherwise
                every PTM becomes X.

        Returns:
            Dict[int, str]: 0-based position -> replacement residue
        """
        replacements: Dict[int, str] = {}
        for mod in cls.iter_modifications(modifications):
            if mod.kind != "ptm":
                continue
            if one_letter is None:
                replacements[mod.position - 1] = "X"
            elif mod.ccd in one_letter:
                replacements[mod.position - 1] = one_letter[mod.ccd]
        return replacements

    @staticmethod
    def get_msa(entity: dict, key: str) -> Optional[str]:
        """
        Return an entity's MSA text: the inline ``key`` (e.g. "unpairedMsa")
        if set, otherwise the contents of the file at ``<key>Path``.
        """
        msa = entity.get(key)
        if msa:
            return msa
        msa_path = entity.get(f"{key}Path")
        if msa_path and Path(msa_path).exists():
            return Path(msa_path).read_text()
        return msa

    # ------------------------------------------------------------------
    # Chain bookkeeping
    # ------------------------------------------------------------------
    @property
    def chain_ids(self) -> List[ChainId]:
        """Chain IDs of the converted input, in input order."""
        return self._ids

    def _register_chain_ids(self, chain_ids: List[ChainId]) -> None:
        """
        Record the chains of one AF3 entity: each AF3 sequence entry is one
        entity (numbered from 1) and each of its IDs one copy (from 1).
        """
        self._entity_counter += 1
        for copy_idx, chain_id in enumerate(chain_ids, start=1):
            self._chain_to_entity_copy[chain_id] = (self._entity_counter, copy_idx)
            if chain_id not in self._ids:
                self._ids.append(chain_id)

    def _entity_and_copy(self, chain_id: ChainId) -> Optional[Tuple[int, int]]:
        """Return the (entity, copy) numbers of a registered chain."""
        if chain_id in self._chain_to_entity_copy:
            return self._chain_to_entity_copy[chain_id]
        return self._chain_to_entity_copy.get(str(chain_id))

    def entity_copy_bonds(
        self, bonded_atom_pairs: list
    ) -> List[Dict[str, Any]]:
        """
        Convert AF3 ``bondedAtomPairs`` to entity/copy-numbered bonds, as used
        by Protenix-style ``covalent_bonds``. Entities are numbered by AF3
        sequence entry and copies by position in that entry's ``id`` list.
        Malformed pairs and pairs naming unknown chains are skipped.

        Args:
            bonded_atom_pairs (list): AF3 bonded atom pairs

        Returns:
            List[Dict[str, Any]]: One dict per bond with entity1, copy1,
            position1, atom1, entity2, copy2, position2 and atom2
        """
        bonds: List[Dict[str, Any]] = []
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
            bonds.append(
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
        return bonds

    # ------------------------------------------------------------------
    # File helpers
    # ------------------------------------------------------------------
    @property
    def create_files(self) -> bool:
        return self._create_files

    def msa_to_file(self, msa: str, file_path: Union[str, Path]) -> None:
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

    def _new_path(self, prefix: str = "", suffix: str = "") -> Path:
        """Return a unique (not yet created) path inside ``working_dir``."""
        return self.working_dir / f"{prefix}{uuid.uuid4().hex}{suffix}"

    def _write_msa_files(self, msas: Mapping[str, Optional[str]]) -> Optional[Path]:
        """
        Write MSAs into one new uniquely named folder in ``working_dir``.

        Args:
            msas (Mapping[str, Optional[str]]): file name -> MSA text; empty
                MSAs are skipped

        Returns:
            Optional[Path]: The folder (absolute), or None if nothing was
            written (no MSAs, or create_files is False)
        """
        to_write = {name: msa for name, msa in msas.items() if msa}
        if not to_write or not self._create_files:
            return None
        msa_dir = self._new_path()
        msa_dir.mkdir(parents=True, exist_ok=True)
        for file_name, msa in to_write.items():
            self.msa_to_file(msa, msa_dir / file_name)
        return msa_dir.resolve()

    # ------------------------------------------------------------------
    # Warnings
    # ------------------------------------------------------------------
    def _warn_if_templates_unsupported(self, entity_type: str, entity: dict) -> None:
        if (
            not self.supports_templates
            and entity_type == "protein"
            and entity.get("templates")
        ):
            logger.warning(
                "%s does not support structural templates; ignoring "
                "templates for chain(s) %s",
                self.backend_name,
                entity.get("id", []),
            )


class AF3JsonConverter(AF3Converter):
    """
    Base class for predictors whose converted input is a JSON document.
    """

    #: Whether ``write_json`` writes the output inside a one-item list
    wrap_output_in_list: bool = False

    def json_to_json(self, json_file_or_dict: AF3Input) -> Any:
        """
        Convert an AF3 json file or dict to this predictor's JSON input.

        Args:
            json_file_or_dict (Union[dict, str, Path]): json file or dict

        Returns:
            Any: The converted input (also stored as ``self.output``)
        """
        return self.convert(json_file_or_dict)

    def write_json(self, out_file: Union[str, Path]) -> None:
        """
        Write the converted input to a JSON file (skipped if create_files is
        False).

        Args:
            out_file (Union[str, Path]): output file path

        Returns:
            None
        """
        if not self._create_files:
            return
        data = [self.output] if self.wrap_output_in_list else self.output
        with open(out_file, "w") as f:
            json.dump(data, f, indent=4)

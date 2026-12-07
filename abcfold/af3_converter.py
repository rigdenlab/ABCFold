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
    """
    A residue modification read from an AF3 entity

    Attributes:
        position (int): 1-based residue position
        ccd (str): CCD code of the modified residue
        kind (str): "ptm" for proteins, "base" for RNA/DNA
    """

    position: int
    ccd: str
    kind: str


class AF3Converter(ABC):
    """
    Base class for converting an AlphaFold3 input json to another predictor's
    input format. Subclasses implement add_entity, build_output and, if they
    support bonded atom pairs, add_bonded_atom_pairs.

    Args:
        working_dir (Union[str, Path]): Directory for files the converted input
            refers to (MSAs, templates)
        create_files (bool): If False, convert without writing any files

    Attributes:
        backend_name (str): Predictor name used in log messages
        supports_templates (bool): Whether the predictor uses AF3 templates
        supports_bonded_pairs (bool): Whether the predictor uses AF3
            bondedAtomPairs
        working_dir (Path): Directory for files the converted input refers to
        name (str): Job name from the AF3 input
        seeds (List[int]): Model seeds from the AF3 input
        output (Any): The converted input
    """

    backend_name: str = "the target predictor"
    supports_templates: bool = True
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

    def convert(self, json_file_or_dict: AF3Input) -> Any:
        """
        Convert an AF3 json file or dict to this predictor's input format

        Args:
            json_file_or_dict (Union[dict, str, Path]): AF3 json file or dict

        Returns:
            Any: The converted input, also stored as self.output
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

    def _reset(self) -> None:
        """
        Clear state from any previous conversion
        """
        self._ids = []
        self._chain_to_entity_copy = {}
        self._entity_counter = 0

    def _prepare(self, af3: dict) -> None:
        """
        Hook called after the name and seeds are read, before any entity is
        added

        Args:
            af3 (dict): The AF3 input
        """

    @abstractmethod
    def add_entity(self, entity_type: str, entity: dict) -> None:
        """
        Add one AF3 entity to the converted input

        Args:
            entity_type (str): "protein", "rna", "dna" or "ligand"
            entity (dict): The AF3 entity, e.g. entry["protein"]
        """

    def add_bonded_atom_pairs(self, bonded_atom_pairs: list) -> None:
        """
        Add AF3 bondedAtomPairs to the converted input

        Args:
            bonded_atom_pairs (list): AF3 bonded atom pairs
        """
        raise NotImplementedError(
            f"{type(self).__name__} sets supports_bonded_pairs but does not "
            "implement add_bonded_atom_pairs"
        )

    @abstractmethod
    def build_output(self) -> Any:
        """
        Assemble the converted input

        Returns:
            Any: The converted input
        """

    @staticmethod
    def load_af3_json(json_file_or_dict: AF3Input) -> dict:
        """
        Load an AF3 input from a file, or copy it if given as a dict so the
        caller's data is never changed

        Args:
            json_file_or_dict (Union[dict, str, Path]): AF3 json file or dict

        Returns:
            dict: The AF3 input
        """
        if isinstance(json_file_or_dict, (str, Path)):
            with open(json_file_or_dict, "r") as f:
                return json.load(f)
        return copy.deepcopy(json_file_or_dict)

    @staticmethod
    def parse_seeds(model_seeds: Any) -> List[int]:
        """
        Read AF3 modelSeeds, falling back to the default seed

        Args:
            model_seeds (Any): An int, a list of ints, or None

        Returns:
            List[int]: The seeds
        """
        if isinstance(model_seeds, int):
            return [model_seeds]
        if isinstance(model_seeds, list) and model_seeds:
            return list(model_seeds)
        return list(DEFAULT_SEEDS)

    @staticmethod
    def as_id_list(ids: Any) -> List[ChainId]:
        """
        Return an AF3 chain id (a single id or a list) as a list

        Args:
            ids (Any): The AF3 id field

        Returns:
            List[ChainId]: The chain ids
        """
        if ids is None:
            return []
        if isinstance(ids, (list, tuple)):
            return list(ids)
        return [ids]

    @staticmethod
    def ccd_codes(ligand: dict) -> List[str]:
        """
        Return a ligand's ccdCodes (a single code or a list) as a list

        Args:
            ligand (dict): The AF3 ligand entity

        Returns:
            List[str]: The CCD codes
        """
        codes = ligand.get("ccdCodes") or []
        return [codes] if isinstance(codes, str) else list(codes)

    @staticmethod
    def iter_modifications(modifications: Optional[list]) -> Iterator[Modification]:
        """
        Read AF3 modifications in either form: ptmType/ptmPosition (protein)
        or modificationType/basePosition (RNA/DNA)

        Args:
            modifications (Optional[list]): AF3 modifications

        Yields:
            Modification: Each modification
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
        Replace each modified residue with (CCD), e.g. MKT with SEP at
        position 2 becomes M(SEP)T

        Args:
            sequence (str): The sequence
            modifications (Optional[list]): AF3 modifications

        Returns:
            str: The sequence with modifications
        """
        residues = list(sequence)
        for mod in cls.iter_modifications(modifications):
            residues[mod.position - 1] = f"({mod.ccd})"
        return "".join(residues)

    @staticmethod
    def ccd_prefixed(code: str) -> str:
        """
        Add the CCD_ prefix to a CCD code if it is missing

        Args:
            code (str): CCD code

        Returns:
            str: The prefixed code
        """
        return code if code.startswith("CCD_") else f"CCD_{code}"

    @staticmethod
    def patch_msa_query(msa: str, replacements: Mapping[int, str]) -> str:
        """
        Replace residues in the query (first) sequence of an MSA

        Args:
            msa (str): A3M alignment with the query sequence on line 2
            replacements (Mapping[int, str]): 0-based position to new residue

        Returns:
            str: The patched MSA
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
        Get the MSA query replacement for each protein PTM

        Args:
            modifications (Optional[list]): AF3 modifications
            one_letter (Optional[Mapping[str, str]]): CCD code to parent
                one-letter code. If not given, every PTM becomes X

        Returns:
            Dict[int, str]: 0-based position to replacement residue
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
        Get an entity's MSA, inline or from the file at <key>Path

        Args:
            entity (dict): The AF3 entity
            key (str): "unpairedMsa" or "pairedMsa"

        Returns:
            Optional[str]: The MSA
        """
        msa = entity.get(key)
        if msa:
            return msa
        msa_path = entity.get(f"{key}Path")
        if msa_path and Path(msa_path).exists():
            return Path(msa_path).read_text()
        return msa

    @property
    def chain_ids(self) -> List[ChainId]:
        """
        The chain ids of the converted input, in input order
        """
        return self._ids

    def _register_chain_ids(self, chain_ids: List[ChainId]) -> None:
        """
        Record the chains of one AF3 sequence entry. Each entry is an entity
        and each of its ids a copy, both numbered from 1

        Args:
            chain_ids (List[ChainId]): The entry's chain ids
        """
        self._entity_counter += 1
        for copy_idx, chain_id in enumerate(chain_ids, start=1):
            self._chain_to_entity_copy[chain_id] = (self._entity_counter, copy_idx)
            if chain_id not in self._ids:
                self._ids.append(chain_id)

    def _entity_and_copy(self, chain_id: ChainId) -> Optional[Tuple[int, int]]:
        """
        Get the entity and copy numbers of a chain

        Args:
            chain_id (ChainId): The chain id

        Returns:
            Optional[Tuple[int, int]]: (entity, copy), or None if unknown
        """
        if chain_id in self._chain_to_entity_copy:
            return self._chain_to_entity_copy[chain_id]
        return self._chain_to_entity_copy.get(str(chain_id))

    def entity_copy_bonds(
        self, bonded_atom_pairs: list
    ) -> List[Dict[str, Any]]:
        """
        Convert AF3 bondedAtomPairs to bonds numbered by entity and copy, as
        used by Protenix and OpenDDE. Malformed pairs and unknown chains are
        skipped

        Args:
            bonded_atom_pairs (list): AF3 bonded atom pairs

        Returns:
            List[Dict[str, Any]]: Bonds with entity, copy, position and atom
            keys for each side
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

    @property
    def create_files(self) -> bool:
        """
        Whether files are written during conversion
        """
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
        """
        Get a unique, not yet created, path in the working directory

        Args:
            prefix (str): Start of the file name
            suffix (str): End of the file name

        Returns:
            Path: The path
        """
        return self.working_dir / f"{prefix}{uuid.uuid4().hex}{suffix}"

    def _write_msa_files(self, msas: Mapping[str, Optional[str]]) -> Optional[Path]:
        """
        Write MSAs to a new folder in the working directory

        Args:
            msas (Mapping[str, Optional[str]]): File name to MSA. Empty MSAs
                are skipped

        Returns:
            Optional[Path]: The folder, or None if nothing was written
        """
        to_write = {name: msa for name, msa in msas.items() if msa}
        if not to_write or not self._create_files:
            return None
        msa_dir = self._new_path()
        msa_dir.mkdir(parents=True, exist_ok=True)
        for file_name, msa in to_write.items():
            self.msa_to_file(msa, msa_dir / file_name)
        return msa_dir.resolve()

    def _warn_if_templates_unsupported(self, entity_type: str, entity: dict) -> None:
        """
        Warn if the predictor ignores the templates of a protein

        Args:
            entity_type (str): The AF3 entity type
            entity (dict): The AF3 entity
        """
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
    Base class for predictors that take a json input

    Attributes:
        wrap_output_in_list (bool): Whether write_json writes the output
            inside a list
    """

    wrap_output_in_list: bool = False

    def json_to_json(self, json_file_or_dict: AF3Input) -> Any:
        """
        Convert an AF3 json file or dict to this predictor's json input

        Args:
            json_file_or_dict (Union[dict, str, Path]): json file or dict

        Returns:
            Any: The converted input
        """
        return self.convert(json_file_or_dict)

    def write_json(self, out_file: Union[str, Path]) -> None:
        """
        Write the converted input to a json file, unless create_files is
        False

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

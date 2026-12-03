import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from abcfold.af3_converter import AF3Converter, AF3Input, ChainId
from abcfold.template_utils import write_template_cifs

DELIM = "      "

logger = logging.getLogger("logger")


class BoltzYaml(AF3Converter):
    """
    Object to convert an AlphaFold3 json file to a boltzmann yaml file.
    """

    backend_name = "Boltz"

    def __init__(
        self,
        working_dir: Union[str, Path],
        create_files: bool = True,
        template_threshold: Optional[float] = None,
    ):
        super().__init__(working_dir, create_files)
        self.yaml_string: str = ""
        self.msa_file: Optional[Union[str, Path]] = "null"
        self._id_char: str = "A"
        self._id_links: Dict[Union[str, int], list] = {}
        self._non_ligands: List[ChainId] = []
        self._id_buffer: dict = {}
        self._template_entries: List[dict] = []
        # When set (Angstroms), templates are enforced (force: true) with a
        # distance restraint bounding how far the prediction may deviate. When
        # None, templates are used softly (Boltz default, no forcing).
        self._template_threshold = template_threshold

    @property
    def id_links(self) -> Dict[Union[str, int], list]:
        return self._id_links

    def _write_template_cifs(self, templates: list) -> List[str]:
        """Write AF3 templates to normalised .cif files for Boltz.

        Boltz's ``parse_mmcif`` indexes gemmi ``structure.entities`` by subchain
        id and aligns modeled residues against each polymer entity's
        ``full_sequence``, so each template is normalised with
        ``template_utils.normalise_template_cif`` (as in
        ``affinity/boltzina_utils.py``).

        Args:
            templates (list): AF3-style template entries (``mmcif`` or
                ``mmcifPath``)

        Returns:
            List[str]: Paths to the .cif files, one per template with mmCIF
            text (malformed/empty entries are skipped).
        """
        return write_template_cifs(
            templates,
            self.working_dir,
            normalise=True,
            create_files=self.create_files,
        )

    def add_templates(self) -> str:
        """Build the top-level ``templates:`` block from collected entries.

        Each entry is emitted as ``- cif: <path>`` with the chain id(s) it was
        generated for. Boltz aligns the CIF to the query and picks the best
        matching chain. We deliberately emit only ``cif:`` (no ``chain_id`` /
        ``template_id``): with just a path, Boltz aligns the template to the
        query and finds the best matching chain itself. Supplying ``chain_id``
        pushes Boltz into its explicit chain-matching path, which does bare
        ``sequences[chain_id]`` / ``template_sequences[...]`` lookups and raises
        KeyError if the ids don't line up with its internal chain naming.

        When ``template_threshold`` is set, each template is enforced
        (``force: true``) with a distance restraint capped at that many
        Angstroms; otherwise only ``cif:`` is emitted and Boltz uses the
        template softly. Returns an empty string when there are no templates.
        """
        if not self._template_entries:
            return ""

        yaml_string = self.add_non_indented_string("templates")
        for entry in self._template_entries:
            yaml_string += f"{DELIM}- cif: {entry['cif']}\n"
            if self._template_threshold is not None:
                yaml_string += f"{DELIM}  force: true\n"
                yaml_string += (
                    f"{DELIM}  threshold: {self._template_threshold}\n"
                )
        return yaml_string

    def json_to_yaml(
        self,
        json_file_or_dict: AF3Input,
    ) -> str:
        """
        Main function to convert a json file or dict to a yaml string

        Args:
            json_file_or_dict (Union[dict, str, Path]): json file or dict

        Returns:
            str: a string representation of string
        """
        return self.convert(json_file_or_dict)

    def _reset(self) -> None:
        super()._reset()
        self.yaml_string = ""
        self._id_char = "A"
        self._id_links = {}
        self._non_ligands = []
        self._id_buffer = {}
        self._template_entries = []

    def _prepare(self, af3: dict) -> None:
        self.get_ids(af3.get("sequences", []))
        self.yaml_string += self.add_version_number("1")
        if "sequences" in af3:
            self.yaml_string += self.add_non_indented_string("sequences")

    def add_entity(self, entity_type: str, entity: dict) -> None:
        if entity_type == "ligand":
            self.yaml_string += self.add_ligand_information(entity)
        else:
            self.yaml_string += self.sequence_to_yaml({entity_type: entity})

    def add_bonded_atom_pairs(self, bonded_atom_pairs: list) -> None:
        bonded_atom_string = self.bonded_atom_pairs_to_yaml(bonded_atom_pairs)
        if "constraints" not in self.yaml_string and bonded_atom_string:
            self.yaml_string += self.add_non_indented_string("constraints")
        self.yaml_string += bonded_atom_string

    def build_output(self) -> str:
        # Templates are a top-level block; append after sequences/constraints
        # once every protein chain has been processed.
        self.yaml_string += self.add_templates()
        return self.yaml_string

    def bonded_atom_pairs_to_yaml(self, bonded_atom_pairs: list):
        yaml_string = ""
        # counter = 0
        for pair in bonded_atom_pairs:

            if (pair[0][0] == pair[1][0]) and pair[0][1] not in self._non_ligands:

                if pair[0][0] not in self._id_links:
                    continue

                # I'm sorry
                if pair[0][0] not in self._id_buffer:
                    self._id_buffer[pair[0][0]] = 0
                else:
                    self._id_buffer[pair[0][0]] += 1

                if self._id_buffer[pair[0][0]] == 0:
                    first = pair[0][0]
                    second = self._id_links[pair[0][0]][0]
                else:
                    first, second = (
                        self._id_links[pair[0][0]][self._id_buffer[pair[0][0]] - 1],
                        self._id_links[pair[0][0]][self._id_buffer[pair[0][0]]],
                    )
                if pair[0][1] < pair[1][1]:
                    pair[0] = [first, 1, pair[0][2]]
                    pair[1] = [second, 1, pair[1][2]]
                else:
                    pair[0] = [first, 1, pair[0][2]]
                    pair[1] = [second, 2, pair[1][2]]
            yaml_string += self.add_title("bond")
            yaml_string += self.add_key_and_value("atom1", pair[0])
            yaml_string += self.add_key_and_value("atom2", pair[1])

        return yaml_string

    def add_version_number(self, version: str):
        """
        Adds the version number to the yaml string

        Args:
            version (str): version number

        Returns:
            str: yaml string
        """
        return f"version: {version}\n"

    def add_non_indented_string(self, string: str):
        """
        Adds the sequence string to the yaml string

        Returns:
            str: yaml string
        """
        return f"{string}:\n"

    def add_id(self, id_: Union[str, list, int]):
        """
        Adds the id to the yaml string

        Args:
            id_ (Union[str, list, int]): id

        Returns:
            str: yaml string

        """

        if isinstance(id_, list):
            self._ids.extend([id__ for id__ in id_ if id__ not in self._ids])
            new_id = ", ".join([str(i).replace('"', "").replace("'", "") for i in id_])
        else:
            self._ids.append(id_) if id_ not in self._ids else None
            new_id = str(id_).replace('"', "").replace("'", "")

        return (
            f"{DELIM}{DELIM}id: {new_id}\n"
            if not isinstance(id_, list)
            else f"{DELIM}{DELIM}id: [{new_id}]\n"
        )

    def add_sequence(self, sequence: str):
        """
        Adds the sequence to the yaml string

        Args:
            sequence (str): sequence

        Returns:
            str: yaml string

        """
        return f"{DELIM}{DELIM}sequence: {sequence}\n"

    def add_msa(self, msa: Union[str, Path]):
        """
        Adds the msa file_path to the yaml string, double tabbed

        Args:
            msa (str): msa file_path

        Returns:
            str: yaml string
        """
        if not Path(msa).exists() and self.create_files:
            msg = f"File {msa} does not exist"
            logger.critical(msg)
            raise FileNotFoundError()
        return f"{DELIM}{DELIM}msa: {msa}\n"

    def add_modifications(self, list_of_modifications: list):
        """
        Adds the modifications to the yaml string, double tabbed

        Args:
            list_of_modifications (list): list of modifications

        Returns:
            str: yaml string
        """
        yaml_string = ""
        yaml_string += f"{DELIM}{DELIM}modifications:\n"
        for mod in self.iter_modifications(list_of_modifications):
            yaml_string += (
                f"{DELIM}{DELIM}{DELIM}- position: {mod.position}\n"
                f"{DELIM}{DELIM}{DELIM}  ccd: {mod.ccd}\n"
            )

        return yaml_string

    def add_key_and_value(self, key: str, value: Any):
        """
        Adds the key and value to the yaml string, double tabbed

        Args:
            key (str): The key on the left of ':'
            value (Any): The value on the right of ':'
        Returns:
            str: yaml string
        """
        if isinstance(value, list):
            parts = [
                f"'{item}'" if isinstance(item, str) else str(item) for item in value
            ]
            formatted = "[" + ", ".join(parts) + "]"
        else:
            formatted = f'"{value}"'
        return f"{DELIM}{DELIM}{key}: {formatted}\n"

    def add_ligand_information(self, ligand_dict: dict, linked_id=None):
        """
        Function to add ligand information to the yaml string

        Args:
            ligand_dict (dict): ligand dict

        Returns:
            str: yaml string
        """

        if "ccdCodes" in ligand_dict and len(ligand_dict["ccdCodes"]) == 0:
            return ""
        yaml_string = ""
        yaml_string += self.add_title("ligand")
        yaml_string += self.add_id(ligand_dict["id"])

        if "smiles" in ligand_dict:
            yaml_string += self.add_key_and_value("smiles", ligand_dict["smiles"])
        elif "ccdCodes" in ligand_dict:
            if isinstance(ligand_dict["ccdCodes"], str):
                yaml_string += self.add_key_and_value("ccd", ligand_dict["ccdCodes"])
            elif isinstance(ligand_dict["ccdCodes"], list):
                if linked_id is not None:

                    self._add_linked_ids(linked_id, ligand_dict["id"])

                yaml_string += self.add_key_and_value("ccd", ligand_dict["ccdCodes"][0])

                yaml_string += self.add_ligand_information(
                    {
                        "id": self.find_next_id(),
                        "ccdCodes": ligand_dict["ccdCodes"][1:],
                    },
                    linked_id=ligand_dict["id"],
                )

        else:

            msg = "Ligand must have either a smiles or ccdCCodes"
            logger.critical(msg)
            raise ValueError()

        return yaml_string

    def add_sequence_information(self, sequence_dict: dict):
        """
        Adds the sequence information of protein, rna, dna to the yaml string

        Args:
            sequence_dict (dict): sequence dict
            msa_file (Union[str, Path]): msa file_path

        Returns:
            str: yaml string
        """
        yaml_string = ""
        yaml_string += self.add_id(sequence_dict["id"])
        yaml_string += (
            self.add_sequence(sequence_dict["sequence"])
            if "sequence" in sequence_dict
            else ""
        )
        self._non_ligands.extend(self.as_id_list(sequence_dict["id"]))

        if self.msa_file is not None:
            if self.create_files:
                self.msa_to_file(
                    self.get_msa(sequence_dict, "unpairedMsa") or "", self.msa_file
                )
            yaml_string += self.add_msa(self.msa_file)

        if "modifications" in sequence_dict and sequence_dict["modifications"]:
            yaml_string += self.add_modifications(sequence_dict["modifications"])

        # Stash any templates for this chain to emit in the
        # top-level `templates:` block, bound to this chain's id(s).
        templates = sequence_dict.get("templates")
        if templates:
            for cif_path in self._write_template_cifs(templates):
                self._template_entries.append(
                    {"cif": cif_path, "chain_id": sequence_dict["id"]}
                )

        return yaml_string

    def add_title(self, name: str):
        """
        Adds the title to the yaml string

        args:
            name (str): name of the title

        Returns:
            str: yaml string
        """
        return f"{DELIM}- {name}:\n"

    def sequence_to_yaml(self, sequence_dict: dict, yaml_string: str = ""):
        """
        Adds the sequence information to the yaml string

        Args:
            sequence_dict (dict): sequence dict
            yaml_string (str): yaml string

        Returns:
            str: yaml string
        """
        for sequence_type, sequence_info_dict in sequence_dict.items():
            yaml_string += self.add_title(sequence_type)
            self.msa_file = (
                self._new_path(suffix=".a3m")
                if self.get_msa(sequence_info_dict, "unpairedMsa") is not None
                else None
            )

            yaml_string += self.add_sequence_information(sequence_info_dict)

        return yaml_string

    def write_yaml(self, file_path: Union[str, Path]):
        """
        Writes the yaml string to a file

        Args:
            file_path (Union[str, Path]): file path

        Returns:
            None
        """

        assert self.yaml_string, "No yaml string to write to file"
        assert Path(file_path).suffix == ".yaml", "File must have a .yaml extension"
        with open(file_path, "w") as f:
            f.write(self.yaml_string)

    def find_next_id(self):

        if self._id_char not in self._ids:
            return self._id_char
        while self._id_char in self._ids:
            self._id_char = chr(ord(self._id_char) + 1)
        return self._id_char

    def get_ids(self, sequences: list):
        for sequence in sequences:
            for key in sequence:
                for key2 in sequence[key]:
                    if key2 == "id":
                        if isinstance(sequence[key][key2], list):
                            self._ids.extend(sequence[key][key2])
                            continue
                        self._ids.append(sequence[key][key2])

    def _add_linked_ids(
        self, ligand_id: Union[str, int], linked_ligand_id: Union[str, int]
    ):
        if not self._id_links:
            self._id_links[ligand_id] = [linked_ligand_id]
            return
        for id_, value in self._id_links.items():
            if ligand_id in value:
                self._id_links[id_].append(linked_ligand_id)

                return

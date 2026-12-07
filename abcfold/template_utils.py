import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("logger")

DEFAULT_RELEASE_DATE = "2000-01-01"


@dataclass
class TemplateInfo:
    """
    Details of a template read by normalise_template_cif

    Attributes:
        pdb_id (Optional[str]): 4-character PDB ID, if the mmCIF has one
        chain_id (Optional[str]): First polymer chain
        sequence (str): One-letter sequence of that chain
        release_date (str): Release date, YYYY-MM-DD
    """

    pdb_id: Optional[str]
    chain_id: Optional[str]
    sequence: str
    release_date: str


def template_mmcif_text(template: dict) -> Optional[str]:
    """
    Get a template's mmCIF, inline or from the file at mmcifPath

    Args:
        template (dict): AF3 template

    Returns:
        Optional[str]: The mmCIF text
    """
    if not isinstance(template, dict):
        return None
    mmcif = template.get("mmcif")
    if mmcif:
        return mmcif
    mmcif_path = template.get("mmcifPath")
    if mmcif_path and Path(mmcif_path).exists():
        return Path(mmcif_path).read_text()
    return None


def normalise_template_cif(
    mmcif: str,
    out_file: Path,
    *,
    protenix_metadata: bool = False,
    default_date: str = DEFAULT_RELEASE_DATE,
) -> Optional[TemplateInfo]:
    """
    Write a template mmCIF with the entity records Boltz and Protenix need.
    mmCIFs written by BioPython (custom and mmseqs templates) only have
    _atom_site records, so the entities are regenerated with gemmi and each
    polymer entity's sequence is filled in from its residues

    Args:
        mmcif (str): mmCIF text
        out_file (Path): Path to write the mmCIF to
        protenix_metadata (bool): Also add the release date and _chem_comp.type
            records Protenix's template featurizer needs
        default_date (str): Release date (YYYY-MM-DD) used when the mmCIF has
            no PDB ID or revision history

    Returns:
        Optional[TemplateInfo]: The template details, or None if the mmCIF
        could not be read
    """
    try:
        import gemmi

        doc = gemmi.cif.read_string(mmcif)
        in_block = doc[0]

        pdb_id: Optional[str] = None
        entry_val = in_block.find_value("_entry.id")
        for candidate in (
            entry_val.strip("'\" ") if entry_val else None,
            in_block.name.strip() if in_block.name else None,
        ):
            if candidate and re.fullmatch(r"[0-9][a-zA-Z0-9]{3}", candidate):
                pdb_id = candidate.lower()
                break

        rev_dates = [
            v.strip("'\" ")
            for v in in_block.find_values("_pdbx_audit_revision_history.revision_date")
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v.strip("'\" "))
        ]
        release_date = min(rev_dates) if (pdb_id and rev_dates) else default_date

        st = gemmi.make_structure_from_block(in_block)
        if len(st) == 0:
            raise ValueError("template mmCIF has no models")
        st.setup_entities()

        model0 = st[0]
        chain_id: Optional[str] = None
        res_names: List[str] = []
        for entity in st.entities:
            if entity.entity_type.name != "Polymer" or not entity.subchains:
                continue
            first_subchain = entity.subchains[0]
            seq = [
                residue.name
                for chain in model0
                for residue in chain
                if residue.subchain == first_subchain
            ]
            if seq and not entity.full_sequence:
                entity.full_sequence = seq
            if chain_id is None and seq:
                for chain in model0:
                    if any(r.subchain == first_subchain for r in chain):
                        chain_id = chain.name
                        res_names = seq
                        break

        out_doc = st.make_mmcif_document()
        if protenix_metadata:
            if not chain_id or not res_names:
                raise ValueError("template mmCIF has no polymer chain")
            out_block = out_doc[0]
            if not out_block.find_values("_pdbx_audit_revision_history.revision_date"):
                out_block.set_pair("_pdbx_audit_revision_history.ordinal", "1")
                out_block.set_pair(
                    "_pdbx_audit_revision_history.revision_date", release_date
                )
            # Protenix's TemplateParser._get_protein_chains needs a
            # _chem_comp.type containing "peptide" for each polymer monomer
            # (make_mmcif_document writes "." placeholders by default)
            existing_types = list(out_block.find_values("_chem_comp.type"))
            if not any("peptide" in v.lower() for v in existing_types):
                cc_loop = out_block.init_loop("_chem_comp.", ["id", "type"])
                for comp_id in sorted(set(res_names)):
                    cc_loop.add_row([comp_id, "'L-peptide linking'"])
        out_doc.write_file(str(out_file))

        sequence = gemmi.one_letter_code(res_names) if res_names else ""
        return TemplateInfo(pdb_id, chain_id, sequence, release_date)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not normalise template CIF: %s", exc)
        return None


def build_a3m_alignment(
    query_seq: str,
    tmpl_seq: str,
    query_indices: Optional[List[int]] = None,
    template_indices: Optional[List[int]] = None,
) -> Optional[Tuple[str, int, int]]:
    """
    Build an hmmsearch-style A3M alignment from AF3 index maps. Without index
    maps the sequences are aligned position by position

    Args:
        query_seq (str): Query protein sequence
        tmpl_seq (str): Template sequence
        query_indices (Optional[List[int]]): 0-based aligned query indices
        template_indices (Optional[List[int]]): 0-based aligned template indices

    Returns:
        Optional[Tuple[str, int, int]]: (aligned sequence, 1-based start,
        1-based end), or None if no residues are aligned
    """
    q_len = len(query_seq)
    t_len = len(tmpl_seq)
    if q_len == 0 or t_len == 0:
        return None

    if query_indices and template_indices:
        raw_pairs = sorted(
            (int(q), int(t))
            for q, t in zip(query_indices, template_indices)
            if 0 <= int(q) < q_len and 0 <= int(t) < t_len
        )
        # Keep strictly increasing (q, t) pairs for a valid linear A3M
        pairs: List[Tuple[int, int]] = []
        last_q, last_t = -1, -1
        for q, t in raw_pairs:
            if q > last_q and t > last_t:
                pairs.append((q, t))
                last_q, last_t = q, t
    else:
        n = min(q_len, t_len)
        pairs = [(i, i) for i in range(n)]

    if not pairs:
        return None

    q_to_t = dict(pairs)
    start_t = pairs[0][1]
    end_t = pairs[-1][1]
    expected_t = start_t
    chars: List[str] = []

    for q in range(q_len):
        if q not in q_to_t:
            chars.append("-")
        else:
            t = q_to_t[q]
            if t > expected_t:
                chars.append(tmpl_seq[expected_t:t].lower())
            chars.append(tmpl_seq[t].upper())
            expected_t = t + 1

    return "".join(chars), start_t + 1, end_t + 1


def write_template_cifs(
    templates: list,
    working_dir: Path,
    *,
    normalise: bool,
    create_files: bool = True,
) -> List[str]:
    """
    Write each template's mmCIF to a .cif file in a new folder

    Args:
        templates (list): AF3 templates
        working_dir (Path): Folder to create the template folder in
        normalise (bool): Pass the mmCIF through normalise_template_cif,
            writing it unchanged if that fails
        create_files (bool): If False, return the paths without writing

    Returns:
        List[str]: Paths of the .cif files
    """
    cif_paths: List[str] = []
    tmpl_dir = Path(working_dir) / f"templates_{uuid.uuid4().hex}"
    for idx, template in enumerate(templates):
        mmcif = template_mmcif_text(template)
        if not mmcif:
            continue
        cif_file = tmpl_dir / f"template_{idx}.cif"
        if create_files:
            tmpl_dir.mkdir(parents=True, exist_ok=True)
            if not normalise or normalise_template_cif(mmcif, cif_file) is None:
                if normalise:
                    logger.warning("Writing template %d unchanged", idx)
                cif_file.write_text(mmcif)
        cif_paths.append(cif_file.resolve().as_posix())
    return cif_paths


class TemplateA3MStager:
    """
    Write AF3 templates as mmCIF files named by PDB ID, plus an A3M aligning
    them to the query, for Protenix and OpenDDE. Use one stager per job so
    template IDs stay unique across chains

    Args:
        mmcif_dir (Path): Folder for the mmCIF files
        synthetic_id_prefix (str): ID prefix for templates without a usable PDB
            ID, e.g. "x" gives x000, x001
        include_query (bool): Start the A3M with a >query record
        header_tag (str): Text added to each A3M header before "mol:protein"

    Attributes:
        release_dates (Dict[str, Dict[str, str]]): Release date of each
            template ID
    """

    def __init__(
        self,
        mmcif_dir: Path,
        synthetic_id_prefix: str = "x",
        include_query: bool = False,
        header_tag: str = "",
    ):
        self.mmcif_dir = Path(mmcif_dir)
        self.synthetic_id_prefix = synthetic_id_prefix
        self.include_query = include_query
        self.header_tag = header_tag
        self.release_dates: Dict[str, Dict[str, str]] = {}
        self._counter = 0

    def stage(self, query_seq: str, templates: list, a3m_path: Path) -> Optional[Path]:
        """
        Write one chain's templates and their A3M

        Args:
            query_seq (str): The chain's sequence
            templates (list): AF3 templates for the chain
            a3m_path (Path): Path to write the A3M to

        Returns:
            Optional[Path]: The A3M path, or None if no template was written
        """
        self.mmcif_dir.mkdir(parents=True, exist_ok=True)

        entries: List[str] = []
        for template in templates:
            mmcif = template_mmcif_text(template)
            if not mmcif:
                continue

            # Renamed to the PDB ID (or a synthetic ID) once it is known
            tmp_cif = self.mmcif_dir / f"_tmp_{uuid.uuid4().hex}.cif"
            info = normalise_template_cif(mmcif, tmp_cif, protenix_metadata=True)
            if info is None or info.chain_id is None:
                tmp_cif.unlink(missing_ok=True)
                continue

            if info.pdb_id and info.pdb_id not in self.release_dates:
                template_id = info.pdb_id
            else:
                template_id = f"{self.synthetic_id_prefix}{self._counter:03d}"
                self._counter += 1
            cif_file = self.mmcif_dir / f"{template_id}.cif"
            tmp_cif.replace(cif_file)

            aligned = build_a3m_alignment(
                query_seq,
                info.sequence,
                template.get("queryIndices"),
                template.get("templateIndices"),
            )
            if aligned is None:
                cif_file.unlink(missing_ok=True)
                continue
            aligned_seq, start, end = aligned

            self.release_dates[template_id] = {"release_date": info.release_date}
            header = (
                f">{template_id}_{info.chain_id}/{start}-{end} "
                f"{self.header_tag}mol:protein length:{len(info.sequence)}"
            )
            entries.append(f"{header}\n{aligned_seq}\n")

        if not entries:
            return None

        if self.include_query:
            entries.insert(0, f">query\n{query_seq}\n")
        a3m_path = Path(a3m_path)
        a3m_path.parent.mkdir(parents=True, exist_ok=True)
        a3m_path.write_text("".join(entries))
        return a3m_path

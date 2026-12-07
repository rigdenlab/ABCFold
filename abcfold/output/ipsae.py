import contextlib
import io
import logging
from pathlib import Path
from typing import Collection, List, Optional, Union

import numpy as np
import pandas as pd

from abcfold.vendor.ipsae2 import __version__ as IPSAE2_VERSION
from abcfold.vendor.ipsae2.cli import main as ipsae2_main

logger = logging.getLogger("logger")


def run_ipsae(
    model_path: Union[str, Path],
    pae_path: Union[str, Path],
    output_tsv: Union[str, Path],
) -> Optional[pd.DataFrame]:
    """
    Calculate ipSAE scores for a model with the bundled ipSAE2 and write them
    to a TSV

    Args:
        model_path (Union[str, Path]): Model mmCIF file
        pae_path (Union[str, Path]): PAE file in AlphaFold3 json format
        output_tsv (Union[str, Path]): Path to write the scores to

    Returns:
        Optional[pd.DataFrame]: One row per pair of molecules in contact, or
        None if ipSAE2 could not score the model
    """
    argv = [str(model_path), str(pae_path), "--output", str(output_tsv)]
    stdout, stderr = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = ipsae2_main(argv)
    except (Exception, SystemExit) as exc:
        exit_code = 1
        stderr.write(str(exc))
    if exit_code != 0:
        logger.warning(
            "ipSAE2 %s could not score %s: %s",
            IPSAE2_VERSION,
            Path(model_path).name,
            stderr.getvalue().strip(),
        )
        return None

    scores = pd.read_csv(output_tsv, sep="\t", dtype=str, keep_default_na=False)
    for column in ("iptm", "ipsae", "ipsae12", "ipsae21"):
        scores[column] = pd.to_numeric(scores[column], errors="coerce")
    return scores


def ipsae_pair_labels(
    scores: Optional[pd.DataFrame],
    ligand_chains: Collection[str] = (),
    ligand: bool = False,
) -> List[str]:
    """
    Format the ipSAE score of each pair of molecules for the output page

    Args:
        scores (Optional[pd.DataFrame]): Scores from run_ipsae
        ligand_chains (Collection[str]): Chain ids of the model's ligands
        ligand (bool): If True, only pairs that include a ligand chain,
            otherwise only pairs without one

    Returns:
        List[str]: Labels such as "AB:0.7546", for pairs with a score
    """
    if scores is None:
        return []
    return [
        f"{row.chn1}{row.chn2}:{np.round(row.ipsae, 4)}"
        for row in scores.itertuples()
        if pd.notna(row.ipsae)
        and (row.chn1 in ligand_chains or row.chn2 in ligand_chains) == ligand
    ]

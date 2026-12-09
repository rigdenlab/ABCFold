#!/usr/bin/env python
#
# Plot the predicted aligned error (PAE) matrix from an AlphaFold3
# ``*_confidences.json`` file as a static matplotlib heatmap.
#
# Example
# -------
#   python -m abcfold.scripts.plot_pae \
#       --input_json seed-1_sample-0/confidences.json --output pae.png

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

logger = logging.getLogger("logger")


def load_af3_pae(
    input_json: Union[str, Path],
) -> Tuple[np.ndarray, List[str]]:
    """
    Load the PAE matrix and per-token chain IDs from an AlphaFold3
    confidences json

    Args:
        input_json: Path to the AlphaFold3 confidences json

    Returns:
        Tuple of the PAE matrix and the list of token chain IDs

    Raises:
        ValueError: If the json does not contain a PAE matrix
    """
    with open(input_json) as f:
        data = json.load(f)

    if "pae" not in data:
        logger.error(f"No 'pae' key found in {input_json}")
        raise ValueError()

    pae = np.array(data["pae"], dtype=float)
    chain_ids = data.get("token_chain_ids", ["A"] * pae.shape[0])

    return pae, chain_ids


def get_chain_boundaries(chain_ids: List[str]) -> List[Tuple[str, int, int]]:
    """
    Get the start and end token index of each chain

    Args:
        chain_ids: List of per-token chain IDs

    Returns:
        List of (chain_id, start, end) tuples, end is exclusive
    """
    boundaries = []
    start = 0
    for i in range(1, len(chain_ids) + 1):
        if i == len(chain_ids) or chain_ids[i] != chain_ids[start]:
            boundaries.append((chain_ids[start], start, i))
            start = i
    return boundaries


def plot_pae(
    input_json: Union[str, Path],
    output_name: Union[str, Path],
    title: Optional[str] = None,
    cmap: str = "Greens_r",
    vmax: float = 31.75,
    dpi: int = 300,
) -> None:
    """
    Plot the PAE matrix of an AlphaFold3 model as a heatmap with chain
    boundaries marked

    Args:
        input_json: Path to the AlphaFold3 confidences json
        output_name: Path to the output image (png, pdf, svg, ...)
        title: Title of the plot, defaults to the json file name
        cmap: Matplotlib colour map for the heatmap
        vmax: Maximum PAE value for the colour scale
        dpi: Resolution of the output image

    Returns:
        None
    """
    input_json = Path(input_json)
    output_name = Path(output_name)

    pae, chain_ids = load_af3_pae(input_json)
    boundaries = get_chain_boundaries(chain_ids)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(pae, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Expected position error (Å)")

    # Draw chain boundaries and label each chain at its midpoint
    for _, _, end in boundaries[:-1]:
        ax.axhline(end - 0.5, color="black", linewidth=0.8)
        ax.axvline(end - 0.5, color="black", linewidth=0.8)

    if len(boundaries) > 1:
        midpoints = [(start + end - 1) / 2 for _, start, end in boundaries]
        labels = [chain for chain, _, _ in boundaries]
        sec_x = ax.secondary_xaxis("top")
        sec_x.set_xticks(midpoints, labels)
        sec_x.tick_params(length=0)
        sec_y = ax.secondary_yaxis("right")
        sec_y.set_yticks(midpoints, labels)
        sec_y.tick_params(length=0)

    ax.set_xlabel("Scored residue")
    ax.set_ylabel("Aligned residue")
    ax.set_title(title if title else input_json.stem, pad=25)

    fig.tight_layout()
    output_name.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_name, dpi=dpi)
    plt.close(fig)

    logger.info(f"PAE plot written to {output_name}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Plot the PAE matrix from an AlphaFold3 confidences json"
    )

    parser.add_argument(
        "--input_json", required=True, help="Input alphafold3 confidences json"
    )
    parser.add_argument(
        "--output", default="pae_plot.png", help="Output image file (png, pdf, svg)"
    )
    parser.add_argument("--title", default=None, help="Title of the plot")
    parser.add_argument(
        "--cmap", default="Greens_r", help="Matplotlib colour map for the heatmap"
    )
    parser.add_argument(
        "--vmax", type=float, default=31.75, help="Maximum PAE for the colour scale"
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output resolution")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    plot_pae(  # pragma: no cover
        args.input_json,
        args.output,
        title=args.title,
        cmap=args.cmap,
        vmax=args.vmax,
        dpi=args.dpi,
    )


if __name__ == "__main__":  # pragma: no cover
    main()

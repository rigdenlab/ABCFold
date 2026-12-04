import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Union

from abcfold.opendde.af3_to_opendde import OpenDDEjson
from abcfold.opendde.check_install import ensure_opendde_env
from abcfold.scripts.abc_script_utils import saved_input_dir

logger = logging.getLogger("logger")


def _default_opendde_root() -> Path:
    env_root = os.environ.get("OPENDDE_ROOT_DIR")
    if env_root:
        return Path(env_root)
    cache_home = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache_home) / "opendde"


def _prepare_opendde_template_overlay(
    working_dir: Path,
    template_mmcif_dir: Path,
    release_dates: Dict[str, Dict[str, str]],
) -> Path:
    """
    Build an isolated ``OPENDDE_ROOT_DIR`` overlay that symlinks persistent
    checkpoint/common assets from the user's real OpenDDE cache while pointing
    ``search_database/mmcif`` at ABCFold's staged template mmCIFs and merging
    custom template release dates into ``common/release_date_cache.json``.

    Args:
        working_dir (Path): Working directory for the overlay
        template_mmcif_dir (Path): Directory holding staged template mmCIF files
        release_dates (Dict[str, Dict[str, str]]): Release date metadata keyed
            by template PDB ID

    Returns:
        Path: Path to the overlay directory to pass via ``OPENDDE_ROOT_DIR``
    """
    real_root = _default_opendde_root()
    (real_root / "checkpoint").mkdir(parents=True, exist_ok=True)
    (real_root / "common").mkdir(parents=True, exist_ok=True)

    overlay = working_dir / "opendde_root"
    overlay.mkdir(parents=True, exist_ok=True)

    ckpt_link = overlay / "checkpoint"
    if not ckpt_link.exists():
        ckpt_link.symlink_to(real_root / "checkpoint")

    common_dir = overlay / "common"
    common_dir.mkdir(parents=True, exist_ok=True)
    for item in (real_root / "common").iterdir():
        if item.name == "release_date_cache.json":
            continue
        dest = common_dir / item.name
        if not dest.exists():
            dest.symlink_to(item)

    merged_dates: Dict[str, Dict[str, str]] = {}
    real_dates_file = real_root / "common" / "release_date_cache.json"
    if real_dates_file.exists():
        try:
            merged_dates.update(json.loads(real_dates_file.read_text()))
        except Exception:  # noqa: BLE001
            pass
    merged_dates.update(release_dates)
    (common_dir / "release_date_cache.json").write_text(json.dumps(merged_dates))

    obs_file = common_dir / "obsolete_to_successor.json"
    if not obs_file.exists():
        obs_file.write_text("{}")

    search_db = overlay / "search_database"
    search_db.mkdir(parents=True, exist_ok=True)
    mmcif_link = search_db / "mmcif"
    if not mmcif_link.exists():
        mmcif_link.symlink_to(template_mmcif_dir.resolve())

    return overlay


def run_opendde(
    input_json: Union[str, Path],
    output_dir: Union[str, Path],
    config: dict,
    save_input: bool = False,
    test: bool = False,
    number_of_models: int = 5,
) -> bool:
    """
    Run OpenDDE using the input JSON file

    Args:
        input_json (Union[str, Path]): Path to the input JSON file
        output_dir (Union[str, Path]): Path to the output directory
        config (dict): Configuration dictionary
        save_input (bool): If True, save the input JSON file and MSA to the output
        directory
        test (bool): If True, run the test command
        number_of_models (int): Number of models to generate

    Returns:
        Bool: True if the OpenDDE run was successful, False otherwise

    Raises:
        subprocess.CalledProcessError: If the OpenDDE command returns an error
    """
    input_json = Path(input_json)
    output_dir = Path(output_dir)

    logger.debug("Checking if OpenDDE is installed")
    env = ensure_opendde_env(config=config)

    with tempfile.TemporaryDirectory() as temp_dir:
        working_dir = Path(temp_dir)
        if save_input:
            working_dir = saved_input_dir(output_dir, "opendde", input_json)
            logger.info("Saving input files to %s", working_dir)

        opendde_json = OpenDDEjson(working_dir)
        opendde_json.json_to_json(input_json)

        out_file = working_dir.joinpath(f"{input_json.stem}_opendde.json")
        opendde_json.write_json(out_file)

        run_env: Optional[dict] = None
        if (
            not test
            and opendde_json.uses_templates
            and opendde_json.template_mmcif_dir is not None
        ):
            overlay_root = _prepare_opendde_template_overlay(
                working_dir,
                opendde_json.template_mmcif_dir,
                opendde_json.release_dates,
            )
            run_env = {**os.environ, "OPENDDE_ROOT_DIR": str(overlay_root)}

        opendde_out_dir = output_dir / "opendde_results"
        logger.info("Running OpenDDE using seeds: %s", opendde_json.seeds)
        cmd = (
            generate_opendde_command(
                out_file,
                opendde_out_dir,
                config,
                number_of_models,
                opendde_json.seeds,
                use_msa=opendde_json.uses_msa,
                use_template=opendde_json.uses_templates,
                use_rna_msa=opendde_json.uses_rna_msa,
            )
            if not test
            else generate_opendde_test_command()
        )

        try:
            env.run(cmd, env=run_env)
        except subprocess.CalledProcessError as e:
            stderr = e.stderr or ""
            if stderr:
                if working_dir.exists():
                    output_err_file = working_dir / "opendde_error.log"
                else:
                    output_err_file = working_dir.parent / "opendde_error.log"
                output_err_file.write_text(stderr)
                logger.error(
                    "OpenDDE run failed. Error log is in %s", output_err_file
                )
            else:
                logger.error("OpenDDE run failed")
            return False

    logger.info("OpenDDE run complete")
    logger.info("Output files are in %s", output_dir)
    return True


def generate_opendde_command(
    input_json: Union[str, Path],
    output_dir: Union[str, Path],
    config: dict,
    number_of_models: int = 5,
    seeds: Union[list, None] = None,
    use_msa: bool = False,
    use_template: bool = False,
    use_rna_msa: bool = False,
) -> list:
    """
    Generate the OpenDDE command

    Args:
        input_json (Union[str, Path]): Path to the input JSON file
        output_dir (Union[str, Path]): Path to the output directory
        config (dict): Configuration dictionary
        number_of_models (int): Number of samples to generate per seed
        seeds (list): Random seeds to use for the OpenDDE run
        use_msa (bool): If True, the converted input carries MSA paths
        use_template (bool): If True, the converted input carries template paths
        use_rna_msa (bool): If True, the converted input carries RNA MSA paths

    Returns:
        list: The OpenDDE command
    """
    seeds = seeds if seeds else [42]

    # Booleans are click bools and need an explicit value. --use_msa defaults to
    # true, which would start a ColabFold search when the input carries no
    # alignment, so it is always passed explicitly.
    cmd = [
        "opendde",
        "pred",
        "-i",
        str(input_json),
        "-o",
        str(output_dir),
        "-n",
        config["opendde_model"],
        "--seeds",
        ",".join(str(seed) for seed in seeds),
        "--sample",
        str(number_of_models),
        "--use_msa",
        "true" if use_msa else "false",
        "--use_template",
        "true" if use_template else "false",
        "--use_rna_msa",
        "true" if use_rna_msa else "false",
    ]

    return cmd


def generate_opendde_test_command() -> list:
    """
    Generate the test command for OpenDDE

    Args:
        None

    Returns:
        list: The OpenDDE test command
    """

    return [
        "opendde",
        "pred",
        "--help",
    ]

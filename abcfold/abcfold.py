import configparser
import os
import shutil
import sys
import tempfile
from pathlib import Path
from textwrap import dedent

from abcfold.argparse_utils import (alphafold_argparse_util,
                                    boltz_argparse_util, chai_argparse_util,
                                    custom_template_argpase_util,
                                    esmfold2_argparse_util,
                                    intellifold_argparse_util,
                                    main_argpase_util, mmseqs2_argparse_util,
                                    opendde_argparse_util,
                                    openfold_argparse_util,
                                    prediction_argparse_util,
                                    protenix_argparse_util,
                                    raise_argument_errors,
                                    rosettafold_argparse_util,
                                    visuals_argparse_util)
from abcfold.output.utils import verify_config_file
from abcfold.scripts.abc_script_utils import make_dir, setup_logger
from abcfold.stages import (PLOTS_DIR, PREPARED_DIR, TEMPLATE_HITS,
                            collect_outputs,
                            load_prepared, predict, prepare, report,
                            selected_backends, serve)

logger = setup_logger()

STAGES = ("prepare", "predict", "report", "serve")


def resolve_config(args, config, defaults, config_file, persist=True) -> dict:
    """
    Apply the command-line paths to the config and return it as one flat dict.

    Args:
        persist (bool): Write changed values back to the config file. The
        stage commands set this to False, because parallel tasks share the file.
    """
    updated_config = False
    if args.model_params is not None and args.model_params != defaults["model_params"]:
        config.set("Weights", "model_params", args.model_params)
        updated_config = True
    if args.database_dir is not None and args.database_dir != defaults["database_dir"]:
        config.set("Databases", "database_dir", args.database_dir)
        updated_config = True
    af3_sif = args.af3_sif_path
    if af3_sif is not None and af3_sif != defaults.get("af3_sif_path"):
        config.set("Sif_paths", "af3_sif_path", af3_sif)
        updated_config = True
    intellifold_weights = getattr(args, "intellifold_weights", None)
    if (
        intellifold_weights is not None
        and intellifold_weights != defaults.get("intellifold_weights")
    ):
        config.set("Weights", "intellifold_weights", intellifold_weights)
        updated_config = True
    if updated_config and persist:
        with open(config_file, "w") as f:
            config.write(f)

    rt_config = {}
    for section in config.sections():
        rt_config.update(dict(config.items(section)))
    return rt_config


def run(args, config, defaults, config_file):
    """Run ABCFold

    Args:
        args (argparse.Namespace): Arguments from the command line
        config (configparser.ConfigParser): Config parser object
        defaults (dict): Default values from the config file
        config_file (Path): Path to the config file


    Raises:
        SystemExit: If the database directory or model parameters directory is not found


    """
    args.output_dir = Path(args.output_dir)

    if args.mmseqs2:
        logger.info("MMSeqs2 Selected, all other MSAs will be ignored")

    # A dry run only sets up environments/weights, so skip creating output dirs.
    if not getattr(args, "dry_run", False):
        make_dir(args.output_dir, overwrite=args.override)
        make_dir(args.output_dir.joinpath(PLOTS_DIR))

    rt_config = resolve_config(args, config, defaults, config_file)

    if getattr(args, "dry_run", False):
        from abcfold.dry_run import setup_environments

        setup_environments(args, rt_config)
        return

    args = raise_argument_errors(args)

    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        prepared = prepare(args, temp_dir)

        successful = [
            key
            for key in selected_backends(args)
            if predict(key, prepared, args, rt_config, temp_dir)
        ]

        if args.no_visuals:
            logger.info("Visuals disabled")
            return

        if not successful:
            logger.error("No models were generated")
            return

        collected = collect_outputs(
            successful, prepared, args.output_dir, rt_config, args.save_input
        )
        if report(args, collected, prepared) is None:
            return

        if getattr(args, "ccp4cloud", False):
            return

        if args.no_server:
            logger.info("Server disabled")
            logger.info(
                "Run 'python open_output.py' or 'abcfold serve %s' to view "
                "the output pages", args.output_dir
            )
            return

        serve(args.output_dir)


def run_stage(stage, args, config, defaults, config_file):
    """
    Run one stage of ABCFold (``abcfold prepare|predict|report``).

    All stages take the same flags as ``abcfold``. Pass the same flags to each
    stage; only ``predict`` needs exactly one backend flag.
    """
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rt_config = resolve_config(args, config, defaults, config_file, persist=False)
    args = raise_argument_errors(args)

    if stage == "prepare":
        prepared = prepare(args, args.output_dir)
        # Keep the run JSON's own name: the backends name their models after
        # it, so the names match a plain `abcfold` run.
        out_dir = args.output_dir.joinpath(PREPARED_DIR)
        out_dir.mkdir(exist_ok=True)
        out_json = out_dir.joinpath(prepared.run_json.name)
        shutil.copy(prepared.run_json, out_json)
        if prepared.template_hits_path is not None:
            shutil.copy(prepared.template_hits_path, out_dir.joinpath(TEMPLATE_HITS))
        logger.info("Prepared input written to %s", out_json)
        return

    prepared = load_prepared(Path(args.input_json))

    if stage == "predict":
        keys = selected_backends(args)
        if len(keys) != 1:
            logger.error(
                "'abcfold predict' runs exactly one backend; got: %s",
                ", ".join(keys) or "none",
            )
            sys.exit(2)
        with tempfile.TemporaryDirectory() as temp_dir_str:
            success = predict(
                keys[0], prepared, args, rt_config, Path(temp_dir_str),
                build_output=False,
            )
        if not success:
            logger.error("%s run failed", keys[0])
            sys.exit(1)
        return

    if stage == "report":
        collected = collect_outputs(
            selected_backends(args), prepared, args.output_dir, rt_config,
            args.save_input,
        )
        if report(args, collected, prepared) is None:
            sys.exit(1)
        logger.info(
            "View the page with 'abcfold serve %s' (see README for clusters)",
            args.output_dir,
        )
        return

    raise ValueError(f"Unknown stage: {stage}")


def serve_main(argv):
    """Entry point for ``abcfold serve``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="abcfold serve",
        description=dedent("Serve an ABCFold output folder over HTTP. On a \
        cluster, use --host 127.0.0.1 --no_browser and forward the port from \
        your own computer: ssh -L 8000:localhost:8000 <cluster>"),
    )
    parser.add_argument("output_dir", help="ABCFold output folder (has index.html)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default 8000)")
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="Address to listen on (default 127.0.0.1, this computer only)",
    )
    parser.add_argument(
        "--no_browser", action="store_true", help="Do not open a web browser"
    )
    args = parser.parse_args(argv)
    serve(Path(args.output_dir), port=args.port, host=args.host,
          open_browser=not args.no_browser)


def read_config(config_file: Path, default_config_file: Path, persist: bool):
    """
    Read the user config on top of the packaged defaults.

    With ``persist=True`` (``abcfold``) a missing config file is made and old
    files get new keys, as before. With ``persist=False`` (stage commands)
    nothing is written, so parallel tasks can share one config file.
    """
    config = configparser.ConfigParser()
    if persist:
        if not config_file.exists():
            shutil.copy(default_config_file, config_file)
        else:
            verify_config_file(config_file, default_config_file)
        config.read(str(config_file))
        return _image_environments(config, default_config_file)

    config.read(str(default_config_file))
    if config_file.exists():
        user = configparser.ConfigParser()
        user.read(str(config_file))
        for section in user.sections():
            if section == "Versions":
                continue
            if not config.has_section(section):
                config.add_section(section)
            for key, value in user.items(section):
                config.set(section, key, value)
    return _image_environments(config, default_config_file)


def _image_environments(config, default_config_file: Path):
    """
    Inside an ABCFold container image (ABCFOLD_IN_IMAGE=1), always use the
    packaged env names: the image has exactly those envs, and a config file
    from an older install (for example in a shared HOME) may name others.
    """
    if os.environ.get("ABCFOLD_IN_IMAGE") != "1":
        return config
    default = configparser.ConfigParser()
    default.read(str(default_config_file))
    for section in ("Environments", "Versions"):
        if default.has_section(section):
            if not config.has_section(section):
                config.add_section(section)
            for key, value in default.items(section):
                config.set(section, key, value)
    return config


def main():
    """
    Run AlphaFold3 / Boltz / Chai-1 / OpenFold3 / Protenix / RosettaFold3
    """
    import argparse

    stage = None
    if len(sys.argv) > 1 and sys.argv[1] in STAGES:
        stage = sys.argv[1]
        if stage == "serve":
            serve_main(sys.argv[2:])
            return
        sys.argv = [f"abcfold {stage}"] + sys.argv[2:]

    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        '--config-file',
        type=str,
        default=str(Path.home() / ".abcfold_config.ini"),
        help=dedent('Path to the config file. If not provided, a config file will  \
        be created at ~/.abcfold_config.ini with default values. \
        If a config file already exists at that location, it will be used.')
    )
    config_args, remaining = config_parser.parse_known_args()

    defaults = {}
    config_file = Path(config_args.config_file)
    explicit_config = "--config-file" in " ".join(sys.argv)
    if stage is not None and explicit_config and not config_file.exists():
        # A missing file named on the command line is an error (in a
        # container it usually means the folder is not mounted).
        logger.error("Config file not found: %s", config_file)
        sys.exit(2)
    default_config_file = Path(__file__).parent.joinpath("data", "config.ini")
    config = read_config(config_file, default_config_file, persist=stage is None)
    for section in config.sections():
        defaults.update(dict(config.items(section)))

    parser = argparse.ArgumentParser(
        prog="abcfold" if stage is None else f"abcfold {stage}",
        description=dedent("Run AlphaFold3 / Boltz / Chai-1 / \
        OpenFold3 / Protenix / RosettaFold3. Stages for workflow managers: \
        'abcfold prepare|predict|report|serve --help'."),
        parents=[config_parser],
    )

    parser = main_argpase_util(parser)
    parser = alphafold_argparse_util(parser)
    parser = boltz_argparse_util(parser)
    parser = chai_argparse_util(parser)
    parser = openfold_argparse_util(parser)
    parser = protenix_argparse_util(parser)
    parser = rosettafold_argparse_util(parser)
    parser = intellifold_argparse_util(parser)
    parser = opendde_argparse_util(parser)
    parser = esmfold2_argparse_util(parser)
    parser = mmseqs2_argparse_util(parser)
    parser = custom_template_argpase_util(parser)
    parser = prediction_argparse_util(parser)
    parser = visuals_argparse_util(parser)

    parser.set_defaults(**defaults)
    args = parser.parse_args(remaining)

    if stage is not None:
        run_stage(stage, args, config, defaults, config_file)
        return

    run(
        args,
        config,
        defaults,
        config_file,
    )


if __name__ == "__main__":
    main()

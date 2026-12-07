import logging
import tempfile
from pathlib import Path

from abcfold.backend_envs import MicromambaEnv, get_backend_env

logger = logging.getLogger("logger")

INTELLIFOLD_REPO_URL = "https://github.com/IntelliGen-AI/IntelliFold.git"


def ensure_intellifold_env(config: dict) -> MicromambaEnv:
    """
    Make sure the isolated IntelliFold environment exists and holds the pinned
    version, including the vendored AlphaFold 3 JAX engine.

    Args:
        config (dict): Configuration dictionary

    Returns:
        MicromambaEnv: The IntelliFold environment
    """
    INTELLIFOLD_ENV = config["intellifold_env"]
    INTELLIFOLD_VERSION = config["intellifold_version"]

    env = get_backend_env(INTELLIFOLD_ENV, config)
    # IntelliFold v2 requires >=3.12
    env.create(python_version="3.12")

    installed = env.get_installed_version("intellifold")

    if installed != INTELLIFOLD_VERSION:
        if installed is None:
            logger.info(
                "IntelliFold not found. Installing intellifold version: %s",
                INTELLIFOLD_VERSION,
            )
        else:
            logger.info(
                "IntelliFold version mismatch (found %s). "
                "Installing correct version: %s",
                installed,
                INTELLIFOLD_VERSION,
            )

        env.pip_install([f"intellifold=={INTELLIFOLD_VERSION}"])
    else:
        logger.info("IntelliFold is already up-to-date (%s)", INTELLIFOLD_ENV)

    if env.get_installed_version("alphafold3") is None:
        logger.info(
            "Building IntelliFold's vendored AlphaFold 3 JAX engine into %s "
            "(this may take a few minutes)...",
            INTELLIFOLD_ENV,
        )
        try:
            env.conda_install(
                [
                    "cmake",
                    "ninja",
                    "cxx-compiler",
                    "git",
                    "zlib",
                    "libboost-devel",
                    "eigen",
                ],
                channels=["conda-forge"],
            )
            with tempfile.TemporaryDirectory() as tmp_dir:
                clone_dir = Path(tmp_dir) / "IntelliFold"
                env.run([
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    INTELLIFOLD_REPO_URL,
                    str(clone_dir),
                ])
                env.pip_install([
                    str(clone_dir / "third_party" / "alphafold3")
                ])
                env.run(["build_data"])
        except Exception as exc:
            raise RuntimeError(
                "Failed to automatically build IntelliFold's vendored "
                f"AlphaFold 3 JAX engine ({exc}). You can build it manually "
                f"into {INTELLIFOLD_ENV} with:\n"
                f"  git clone {INTELLIFOLD_REPO_URL}\n"
                "  cd IntelliFold\n"
                "  pip install ./third_party/alphafold3 && build_data"
            ) from exc

    return env

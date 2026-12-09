"""
Developer tasks for ABCFold (https://nox.thea.codes).

    nox -s chores        fix the formatting, then run the checks that cannot fix
    nox -s precommit     the same pre-commit hooks that GitHub Actions runs
    nox -s tests         pre-commit + pytest + nextflow lint + nf-test (ci)
    nox -l               list all sessions

Install nox with `pip install nox` (or `uv tool install nox`). Sessions use uv
to make their virtual environments if it is installed, and virtualenv if not.
"""

import os
import shutil
from pathlib import Path

import nox

ROOT = Path(__file__).parent.resolve()
PACKAGE_NAME = "abcfold"


def get_python_version():
    """The runner's Python in GitHub Actions, else .python-version, else 3.11."""
    if "GITHUB_ACTIONS" in os.environ and "Python_ROOT_DIR" in os.environ:
        return Path(os.environ["Python_ROOT_DIR"]).parent.name
    version_file = ROOT / ".python-version"
    if version_file.exists():
        return version_file.read_text().strip()
    return "3.11"


PYTHON_VERSION = get_python_version()

# The same version as the ruff hook in .pre-commit-config.yaml, so that a fix
# here gives the result that the pre-commit check in CI expects. (The hook
# itself only checks: it has no --fix.)
RUFF = "ruff==0.8.1"

# Files that `nextflow lint` checks (the same list as .github/workflows/nextflow.yml)
NEXTFLOW_FILES = ["main.nf", "nextflow/modules", "nextflow.config", "nextflow/conf"]

nox.options.reuse_existing_virtualenvs = True
nox.options.default_venv_backend = "uv|virtualenv"
nox.options.sessions = ["chores"]


def install_dev(session):
    """abcfold (editable) and the development tools."""
    session.install("-r", "requirements-dev.txt")
    session.install("-e", ".")


#
# Formatting / chores
#


@nox.session(python=PYTHON_VERSION)
def ruff_fixes(session):
    """Fix what ruff can fix (rules from pyproject.toml; abcfold/vendor is left out)."""
    session.install(RUFF)
    session.run("ruff", "check", ".", "--fix")


@nox.session(python=PYTHON_VERSION)
def ruff_format_fixes(session):
    """
    Format the code with ruff format (black style, line length 88 from
    pyproject.toml; abcfold/vendor is left out). Not in chores yet: the first
    run changes many upstream files.
    """
    session.install(RUFF)
    session.run("ruff", "format", ".")


def run_fixing_hooks(session, *hooks):
    """Run pre-commit hooks that change files. A hook that changes a file
    exits with 1: that is a fix, not a failure."""
    session.install("pre-commit")
    for hook in hooks:
        session.run("pre-commit", "run", hook, "--all-files", success_codes=[0, 1])


@nox.session(python=PYTHON_VERSION)
def isort_fixes(session):
    """Sort the imports (the isort hook from .pre-commit-config.yaml)."""
    run_fixing_hooks(session, "isort")


@nox.session(python=PYTHON_VERSION)
def whitespace_fixes(session):
    """Remove trailing whitespace and add the last newline (pre-commit hooks)."""
    run_fixing_hooks(session, "trailing-whitespace", "end-of-file-fixer")


@nox.session(python=PYTHON_VERSION)
def chores(session):
    """
    Fix the imports, ruff errors and whitespace, then run the checks that
    cannot fix (flake8, mypy and nextflow lint).
    """
    session.notify("isort_fixes")
    session.notify("ruff_fixes")
    session.notify("whitespace_fixes")
    session.notify("flake8_check")
    session.notify("mypy_check")
    session.notify("nextflow_check")


@nox.session(python=PYTHON_VERSION)
def github_actions_chores(session):
    """Same as chores, but no nextflow lint (Nextflow is not on the Python runner)."""
    session.notify("isort_fixes")
    session.notify("ruff_fixes")
    session.notify("whitespace_fixes")
    session.notify("flake8_check")
    session.notify("mypy_check")


#
# Checks / linting
#


@nox.session(python=PYTHON_VERSION)
def precommit(session):
    """All the pre-commit hooks on all files, as GitHub Actions runs them."""
    session.install("pre-commit")
    session.run("pre-commit", "run", "--all-files")


@nox.session(python=PYTHON_VERSION)
def ruff_check(session):
    session.install(RUFF)
    session.run("ruff", "check", ".")


@nox.session(python=PYTHON_VERSION)
def ruff_format_check(session):
    """Show the files that ruff format would change (changes nothing)."""
    session.install(RUFF)
    session.run("ruff", "format", ".", "--check")


@nox.session(python=PYTHON_VERSION)
def flake8_check(session):
    session.install("pre-commit")
    session.run("pre-commit", "run", "flake8", "--all-files")


@nox.session(python=PYTHON_VERSION)
def isort_check(session):
    session.install("pre-commit")
    session.run("pre-commit", "run", "isort", "--all-files")


@nox.session(python=PYTHON_VERSION)
def mypy_check(session):
    session.install("pre-commit")
    session.run("pre-commit", "run", "mypy", "--all-files")


@nox.session(python=False)
def nextflow_check(session):
    """Lint the pipeline with the Nextflow linter (strict syntax)."""
    session.run("nextflow", "lint", *NEXTFLOW_FILES, external=True)


#
# Testing
#


@nox.session(python=PYTHON_VERSION)
def tests(session):
    """Everything that needs no GPU and no images."""
    session.notify("precommit")
    session.notify("nextflow_check")
    session.notify("pytest")
    session.notify("nftest")


@nox.session(python=PYTHON_VERSION)
def pytest(session):
    """
    The Python tests. CI=true skips the tests that install or run a backend,
    as in GitHub Actions; give CI=false to run them.
    """
    install_dev(session)
    session.run(
        "pytest",
        f"--cov={PACKAGE_NAME}",
        "--cov-report=term-missing",
        "tests",
        *session.posargs,
        env={"CI": os.environ.get("CI", "true")},
    )


@nox.session(python=PYTHON_VERSION)
def nftest(session):
    """
    The Nextflow tests that need no GPU and no images (tag ci).
    The PREPARE and REPORT tests run the abcfold from this session.

        nox -s nftest -- --tag gpu    (other nf-test options)
    """
    install_dev(session)
    args = session.posargs or ["--tag", "ci"]
    session.run("nf-test", "test", *args, external=True)


@nox.session(python=PYTHON_VERSION)
def nftest_gpu(session):
    """
    The full pipeline in the images on a GPU (tag gpu). Needs the images:
    set ABCFOLD_IMAGE_DIR, and see tests/nextflow/README.md for the others.
    """
    install_dev(session)
    session.run("nf-test", "test", "--tag", "gpu", *session.posargs, external=True)


#
# Containers
#


@nox.session(python=False)
def containers(session):
    """
    Get the images (a separate step, before nextflow run): download them from
    GHCR and convert them to .sif files, or build them here.

        nox -s containers -- --image-dir /path/to/images
        nox -s containers -- --mode build --backends boltz,chai1 --image-dir DIR
        nox -s containers -- --mode verify --image-dir DIR

    All options are those of scripts/setup_containers.sh (--help).
    """
    script = ROOT / "scripts" / "setup_containers.sh"
    session.run("bash", str(script), *session.posargs, external=True)


#
# Packaging
#


@nox.session(python=PYTHON_VERSION)
def build(session):
    """Build the sdist and the wheel into dist/."""
    session.install("build")
    session.run("python", "-m", "build")


#
# Nextflow
#


@nox.session(python=False)
def nextflow(session):
    """
    Run the pipeline. All arguments go to nextflow run, for example:

        nox -s nextflow -- -profile test --image_dir /path/to/images
    """
    session.run(
        "nextflow", "run", str(ROOT / "main.nf"), *session.posargs, external=True
    )


@nox.session(python=False)
def nextflow_clean(session):
    """Remove the work folders of all earlier runs (nextflow clean -f)."""
    session.run("nextflow", "clean", "-f", external=True)


@nox.session(python=False)
def nextflow_obliterate(session):
    """
    Delete work/, .nextflow/ and the .nextflow.log files of this project.
    WARNING: this cannot be undone, and -resume will not work after it.
    """
    shutil.rmtree(ROOT / "work", ignore_errors=True)
    shutil.rmtree(ROOT / ".nextflow", ignore_errors=True)
    for log in ROOT.glob(".nextflow.log*"):
        log.unlink()

"""
Developer tasks for ABCFold (https://nox.thea.codes).

    nox -s chores        fix the formatting, then run the checks that cannot fix
    nox -s lint          all the checks, without changes (as GitHub Actions)
    nox -s tests         lint + nextflow lint + pytest + nf-test (ci)
    nox -l               list all sessions

The git pre-commit hooks (.pre-commit-config.yaml) run these sessions, so a
commit, `nox` and GitHub Actions all use the same tools at the same versions.

Install nox with `pip install nox` (or `uv tool install nox`). Sessions use uv
to make their virtual environments if it is installed, and virtualenv if not.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import nox

ROOT = Path(__file__).parent.resolve()
PACKAGE_NAME = "abcfold"


def get_python_version():
    """The Python that runs nox in GitHub Actions, else .python-version, else 3.11."""
    if "GITHUB_ACTIONS" in os.environ:
        return f"{sys.version_info.major}.{sys.version_info.minor}"
    version_file = ROOT / ".python-version"
    if version_file.exists():
        return version_file.read_text().strip()
    return "3.11"


PYTHON_VERSION = get_python_version()

# Tool versions (the versions of the earlier pre-commit hooks)
RUFF = "ruff==0.8.1"
ISORT = "isort==5.12.0"
FLAKE8 = "flake8==3.9.2"
MYPY = ["mypy==1.1.1", "types-requests"]
PRE_COMMIT_HOOKS = "pre-commit-hooks==4.0.1"  # whitespace and YAML tools

# Bundled third-party code is kept unmodified: no tool checks or changes it
EXCLUDE = "abcfold/vendor/"

# Files that `nextflow lint` checks (the same list as .github/workflows/nextflow.yml)
NEXTFLOW_FILES = ["main.nf", "nextflow/modules", "nextflow.config", "nextflow/conf"]

nox.options.reuse_existing_virtualenvs = True
nox.options.default_venv_backend = "uv|virtualenv"
nox.options.sessions = ["chores"]


def install_dev(session):
    """abcfold (editable) and the development tools."""
    session.install("-r", "requirements-dev.txt")
    session.install("-e", ".")


def tracked(*patterns):
    """The files in git that match the patterns, without abcfold/vendor/."""
    out = subprocess.run(
        ["git", "ls-files", "--", *patterns],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [f for f in out.splitlines() if f and not f.startswith(EXCLUDE)]


def text_files():
    """The text files in git (a file with a NUL byte is binary)."""
    files = []
    for name in tracked():
        path = ROOT / name
        if path.is_file() and not path.is_symlink() and b"\0" not in path.read_bytes():
            files.append(name)
    return files


#
# Formatting / chores
#


@nox.session(python=PYTHON_VERSION)
def ruff_fixes(session):
    """Fix what ruff can fix (rules from pyproject.toml)."""
    session.install(RUFF)
    session.run("ruff", "check", "--fix", *tracked("*.py"))


@nox.session(python=PYTHON_VERSION)
def ruff_format_fixes(session):
    """
    Format the code with ruff format (black style, line length 88 from
    pyproject.toml). Not in chores yet: the first run changes many upstream
    files.
    """
    session.install(RUFF)
    session.run("ruff", "format", *tracked("*.py"))


@nox.session(python=PYTHON_VERSION)
def isort_fixes(session):
    """Sort the imports."""
    session.install(ISORT)
    session.run("isort", *tracked("*.py"))


@nox.session(python=PYTHON_VERSION)
def whitespace_fixes(session):
    """Remove trailing whitespace and give each file one last newline."""
    session.install(PRE_COMMIT_HOOKS)
    files = text_files()
    # These tools exit with 1 when they change a file: a fix, not a failure
    session.run("trailing-whitespace-fixer", *files, success_codes=[0, 1])
    session.run("end-of-file-fixer", *files, success_codes=[0, 1])


@nox.session(python=PYTHON_VERSION)
def chores(session):
    """
    Fix the imports, ruff errors and whitespace, then run the checks that
    cannot fix (flake8, mypy, YAML and nextflow lint).
    """
    session.notify("isort_fixes")
    session.notify("ruff_fixes")
    session.notify("whitespace_fixes")
    session.notify("flake8_check")
    session.notify("mypy_check")
    session.notify("yaml_check")
    session.notify("nextflow_check")


@nox.session(python=PYTHON_VERSION)
def github_actions_chores(session):
    """Same as chores, but no nextflow lint (Nextflow is not on the Python runner)."""
    session.notify("isort_fixes")
    session.notify("ruff_fixes")
    session.notify("whitespace_fixes")
    session.notify("flake8_check")
    session.notify("mypy_check")
    session.notify("yaml_check")


#
# Checks / linting
#


@nox.session(python=PYTHON_VERSION)
def lint(session):
    """All the checks that change nothing (no nextflow lint: see nextflow_check)."""
    session.notify("whitespace_check")
    session.notify("yaml_check")
    session.notify("flake8_check")
    session.notify("ruff_check")
    session.notify("mypy_check")
    session.notify("isort_check")


@nox.session(python=PYTHON_VERSION)
def precommit(session):
    """The git pre-commit hooks on all files (they run the sessions here)."""
    session.install("pre-commit")
    session.run("pre-commit", "run", "--all-files")


@nox.session(python=False)
def whitespace_check(session):
    """Find trailing whitespace and files without one last newline."""
    bad = []
    for name in text_files():
        data = (ROOT / name).read_bytes()
        if not data:
            continue
        lines = data.split(b"\n")
        for number, line in enumerate(lines, start=1):
            if line.rstrip(b"\r") != line.rstrip():
                bad.append(f"{name}:{number}: trailing whitespace")
        if not data.endswith(b"\n") or data.endswith(b"\n\n"):
            bad.append(f"{name}: needs exactly one newline at the end")
    if bad:
        session.error("\n".join(bad) + "\nFix with: nox -s whitespace_fixes")


@nox.session(python=PYTHON_VERSION)
def yaml_check(session):
    session.install(PRE_COMMIT_HOOKS)
    session.run("check-yaml", *tracked("*.yaml", "*.yml"))


@nox.session(python=PYTHON_VERSION)
def ruff_check(session):
    session.install(RUFF)
    session.run("ruff", "check", *tracked("*.py"))


@nox.session(python=PYTHON_VERSION)
def ruff_format_check(session):
    """Show the files that ruff format would change (changes nothing)."""
    session.install(RUFF)
    session.run("ruff", "format", "--check", *tracked("*.py"))


@nox.session(python=PYTHON_VERSION)
def flake8_check(session):
    session.install(FLAKE8)
    session.run("flake8", "--max-line-length=88", *tracked("*.py"))


@nox.session(python=PYTHON_VERSION)
def isort_check(session):
    session.install(ISORT)
    session.run("isort", "--check-only", "--diff", *tracked("*.py"))


@nox.session(python=PYTHON_VERSION)
def mypy_check(session):
    session.install(*MYPY)
    session.run(
        "mypy", "--ignore-missing-imports", "--check-untyped-defs",
        "--scripts-are-modules", *tracked("*.py"),
    )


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
    session.notify("lint")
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

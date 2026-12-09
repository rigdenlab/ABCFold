# Nextflow tests (nf-test)

The tests use [nf-test](https://www.nf-test.com). Install it with
`curl -fsSL https://get.nf-test.com | bash`. You also need Nextflow 24.10 or
later. Run the tests from the repository root.

## CI tests: no GPU, no images

```bash
pip install .                 # the PREPARE and REPORT module tests call abcfold
nf-test test --tag ci
```

GitHub Actions runs these on every push (`.github/workflows/nextflow.yml`).

| File | What it tests |
|---|---|
| `main.nf.test` | The whole pipeline as a stub run (`-stub`: each task makes placeholder outputs and runs no tool). One PREPARE, one PREDICT per backend and one REPORT for each input. A folder input gives one report per JSON. A backend that fails is left out and the report still runs. With AlphaFold3 and no MMseqs2, the other backends get the AlphaFold3 JSON. Bad input stops the run. |
| `images.nf.test` | A missing image stops the run before any task, and the error names the setup script. A per-backend image path is used in place of `--image_dir`. |
| `modules/prepare.nf.test` | The PREPARE process with the real `abcfold prepare` (no MSA server). |
| `modules/report.nf.test` | The REPORT process with the real `abcfold report`, on the saved Boltz and Protenix outputs in `tests/test_data`. A backend that has no output is skipped. |

## GPU test: full run in the images

This test runs the whole pipeline on ubiquitin in the Apptainer images. It
checks that each backend makes a model with a mean pLDDT of at least 70, and
that the report contains it. Get the images first (a separate step):

```bash
scripts/setup_containers.sh --backends boltz --image-dir /path/to/images \
    --weights-dir /path/to/weights

ABCFOLD_IMAGE_DIR=/path/to/images \
ABCFOLD_WEIGHTS_DIR=/path/to/weights \
ABCFOLD_TEST_BACKENDS=boltz,chai1 \
nf-test test --tag gpu
```

| Variable | Meaning | Default |
|---|---|---|
| `ABCFOLD_IMAGE_DIR` | Folder with the `abcfold-<name>.sif` files | `containers/images` |
| `ABCFOLD_WEIGHTS_DIR` | Shared weights folder | none (weights go to `$HOME`) |
| `ABCFOLD_TEST_BACKENDS` | Comma list of backends | `boltz` |
| `ABCFOLD_TEST_CONFIG` | An abcfold `config.ini` (for example a Protenix model name) | none |
| `ABCFOLD_MIN_PLDDT` | Lowest mean pLDDT that passes | `70` |
| `ABCFOLD_MAX_MEMORY` | Memory limit for a task | `60 GB` |

# ABCFold

![Build Status](https://github.com/rigdenlab/ABCFold/actions/workflows/python-package.yml/badge.svg)
![Coverage](https://raw.githubusercontent.com/rigdenlab/ABCFold/refs/heads/main/.blob/coverage.svg)


Scripts to run AlphaFold3, Boltz, Chai-1, OpenFold3, Protenix, RosettaFold3, IntelliFold, OpenDDE and ESMFold2 with MMseqs2 Multiple sequence alignments (MSAs) and custom templates.

## Table of Contents
- [Installation](#installation)
- [Usage](#usage)
- [Running with Nextflow](#running-with-nextflow)
- [Common Issues](#common-issues)
- [Contributing](#contributing)

## Installation

We recommend installing this package in a micromamba environment. Python 3.11 is recommended, but the package should work with Python 3.10 and above.
For instructions on installing micromamba, check their website [here](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html).

To set up a micromamba environment, run:
```bash
micromamba env create -n abcfold python=3.11 -y
micromamba activate abcfold
```

> **Environment note**
>
> - Your main Python environment can be Conda, micromamba, or virtualenv.
> - `abcfold` will automatically create **internal micromamba environments** to run Boltz, Chai-1, OpenFold3, Protenix, RosettaFold3, IntelliFold, OpenDDE and ESMFold2 safely, therefore a micromamba installation is required.
> - This prevents package conflicts with your main environment and ensures reproducible results.


To install the package from PyPI, run:

```bash
python -m pip install abcfold
```


Or, to install the package from source, first clone the repository and then run:

```bash
python -m pip install .
```

## Development

If you wish to help develop this package, you can install the development dependencies by running:

```bash
python -m pip install -e .
python -m pip install -r requirements-dev.txt
python -m pre_commit install
```

The developer tasks are [nox](https://nox.thea.codes) sessions (`noxfile.py`). Each session makes its own virtual environment (with uv if it is installed). The pre-commit hooks run these sessions, so they need `nox` on `PATH`:

```bash
nox -s chores      # fix the imports, ruff errors and whitespace, then flake8, mypy, YAML and nextflow lint
nox -s lint        # all the checks, with no changes to files
nox -s tests       # lint + nextflow lint + pytest + nf-test (ci)
nox -s containers -- --image-dir /path/to/images   # get the images (scripts/setup_containers.sh)
nox -l             # all sessions
```

## Usage

### Running ABCfold

ABCFold will run Alphafold3, Boltz, Chai-1, OpenFold3, Protenix, RosettaFold3, IntelliFold, OpenDDE and ESMFold2 consecutively. The program takes an input of a JSON in the Alphafold3 format (For full instruction on how to format this, click [here](https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md)). An example JSON is shown below:

```json
{
  "name": "2PV7",
  "sequences": [
    {
      "protein": {
        "id": ["A", "B"],
        "sequence": "GMRESYANENQFGFKTINSDIHKIVIVGGYGKLGGLFARYLRASGYPISILDREDWAVAESILANADVVIVSVPINLTLETIERLKPYLTENMLLADLTSVKREPLAKMLEVHTGAVLGLHPMFGADIASMAKQVVVRCDGRFPERYEWLLEQIQIWGAKIYQTNATEHDHNMTYIQALRHFSTFANGLHLSKQPINLANLLALSSPIYRLELAMIGRLFAQDAELYADIIMDKSENLAVIETLKQTYDEALTFFENNDRQGFIDAFHKVRDWFGDYSEQFLKESRQLLQQANDLKQG"
      }
    }
  ],
  "modelSeeds": [1],
  "dialect": "alphafold3",
  "version": 1
}
```

Please make sure you have AlphaFold3 installed on your system (Instructions [here](https://github.com/google-deepmind/alphafold3/blob/main/docs/installation.md)) and have procured the model parameters. Boltz, Chai-1, OpenFold3, Protenix, RosettaFold3, IntelliFold, OpenDDE and ESMFold2 are installed upon runtime.

For the majority of jobs, ABCFold can be run as follows:
```bash
abcfold <input_json>  <output_dir> -abcop --mmseqs2 --model_params <path_to_af3_model_params>
```
> [!NOTE]
> `--model_params` is stored after the first run, therefore subsequent ABCFold jobs don't require this flag.

> [!NOTE]
> If you wish to run ABCFold with the AlphaFold3 JACKHMMER MSA search, you need to remove the `--mmseqs2` flag and provide the `--database` flag with the path to the directory containing the AlphaFold3 databases.
> The `--database` path will also be stored after the first run and won't be required in subsequent ABCFold jobs.

>[!WARNING]
> When using the `--mmseqs2` flag, AlphaFold3 will be run without pairedMSA information. If this is important for your target (e.g. modelling a complex), we recommend running the AlphaFold3 JACKHMMER MSA search as the pairedMSA is automatically generated.

>[!WARNING]
>`--model_params` and `--database` will need to be provided again if you do a fresh install.

However, there you may wish to use the following flags to add run time options such as the use of templates, or the number of models to create.

#### Main arguments
- `<input_json>`: Path to the input AlphaFold3 JSON file.
- `<output_dir>`: Path to the output directory.
- `-a`, `-b`, `-c`, `-o`, `-p`, `-r`, `-i`, `-d`, `-e` (`--alphafold3`, `--boltz`,`--chai1`, `--openfold3`, `--protenix`, `--rosettafold3`, `--intellifold`, `--opendde`, `--esmfold2`): Flags to run Alphafold3, Boltz, Chai-1, OpenFold3, Protenix, RosettaFold3, IntelliFold, OpenDDE and ESMFold2 respectively. If none of these flags are provided, Alphafold3 will be run by default.
- `--mmseqs2`: [optional] Flag to use MMseqs2 MSAs and templates (if specified).
- `--mmseqs_database`: [optional] The path to the database used by a local copy of MMSeqs2, provided mmseqs is installed, the inclusion of this flag allows MMseqs2 to be run locally.
- `--override`: [optional] Flag to override the existing output directory.
- `--save_input`: [optional] Flag to save the input JSON file in the output directory.
- `--max_msa_seqs`: [optional] Limit every protein MSA to this many sequences (reducing depth can let templates have more influence).
- `--dry_run`: [optional] Create the internal micromamba environments, download model weights, and run `--help` smoke tests for the selected predictors without running inference (no GPU required).

#### Alphafold3 arguments

- `--model_params`: Path to the directory containing the AlphaFold3 model parameters.
- `--database`: [optional] Path to the directory containing the AlphaFold3 databases #Note: This is not used if using the
`--mmseqs2` flag.
- `--af3_sif_path`: [optional] Path to sif file if using an AlphaFold3 singularity instead of Docker
- `--use_af3_template_search`[optional] If providing your own custom MSA or you've ran `--mmseqs2`, allow Alphafold3 to search for templates

#### OpenFold3 arguments
- `--inference_ckpt_path` [optional] Path for model checkpoint to be used for inference. If not specified, will attempt to find or download parameters in ~/.openfold3/

#### IntelliFold arguments
- `--intellifold_weights` [optional] Directory holding the IntelliFold weights. If not specified, parameters are downloaded to ~/.intellifold/model_v2/

#### Boltz-2 affinity scoring

ABCFold can score the binding affinity of a protein–ligand complex using the Boltz-2 affinity head (via Boltzina). Affinity scoring is **off by default** and is enabled by passing the ligand chemistry on the command line with either `--ligand_smiles` or `--ligand_ccd`. When enabled, every predicted complex is scored in a single batched pass — this includes the models from *all* of the sources you ran (AlphaFold3, Boltz, Chai-1, etc.), not just Boltz — and two extra columns appear in the results table:

- **Boltz-2 affinity**: predicted binding affinity as log<sub>10</sub>(IC50) in µM; lower values indicate a stronger binder.
- **Boltz-2 binder prob.**: predicted probability (0–1) that the ligand is a binder.

**Input requirements**

- Your input JSON must contain the ligand as a `ligand` entity (using `smiles` or `ccdCodes`) so that the predicted models actually include the ligand to be scored.
- Pass the *same* ligand chemistry on the command line with `--ligand_smiles` (a SMILES string) **or** `--ligand_ccd` (a CCD code) — provide only one. This tells the affinity head which ligand chemistry to score.
- If your input contains more than one ligand, use `--ligand_chain` to choose which chain to score; otherwise the ligand is auto-detected.
- Affinity scoring runs in the internal Boltz environment and, like a normal Boltz run, requires a GPU.

Example input JSON containing a ligand entity:

```json
{
  "name": "2PV7",
  "modelSeeds": [1],
  "sequences": [
    { "protein": { "id": ["A", "B"], "sequence": "GMRESYANENQFGFKTINSD..." } },
    { "ligand":  { "id": "E", "smiles": "CC(=O)OC1C[NH+]2CCC1CC2" } }
  ],
  "dialect": "alphafold3",
  "version": 1
}
```

Example run (score the ligand across all predicted models):

```bash
abcfold <input_json> <output_dir> -abc --mmseqs2 --ligand_smiles "CC(=O)OC1C[NH+]2CCC1CC2"
```

Affinity arguments:
- `--ligand_smiles`: [optional] Ligand SMILES to score with the Boltz-2 affinity head. Providing this (or `--ligand_ccd`) enables affinity scoring.
- `--ligand_ccd`: [optional] Ligand CCD code to score (alternative to `--ligand_smiles`).
- `--ligand_chain`: [optional] Restrict affinity scoring to the ligand in this chain. If omitted, the ligand is auto-detected.

#### Template arguments
- `--templates`: Flag to enable a template search
- `--num_templates`: [optional] The number of templates to use (default: 20)
- `--boltz_template_threshold`: [optional] Enforce Boltz templates (`force: true`) within this distance threshold in Ångströms.

- `--custom_template`: [optional] Path to a custom template file in mmCIF format or a list of custom templates. A more detailed decription on how to use the custom template argument can be found below Visualisation arguments.
- `--custom_template_chain`: [conditionally required] The chain ID of the chain to use in your custom template, only required if using a multi-chain template. If providing a list of custom templates, you will need to provide a list of custom template chains.
- `--target_id`: [conditionally required] The ID of the sequence the custom template relates to, only required if modelling a complex. If providing a list of custom templates, you can provide a single target ID if they all relate to the same target. Otherwise, you should provide a list of target IDs corresponding to the list of custom templates.

#### Visualisation arguments
- `--no_server`: [optional] Flag to not run the server for the output page (see below) but the pages are created , useful for running on a cluster.
- `--no_visuals`: [optional] Flag to not generate any output pages or PAE plots and only output the models.

#### Custom template usage

If you wanted to provide a custom template, `custom_a.pdb` for your protein sequence with the ID `A` and you have your template has two chains: chain `A` and chain `B` and chain `B` is what you want the template to be, you could run:

```bash
abcfold <input_json>  <output_dir> -abcopr --mmseqs2 --custom_template custom_a.pdb  --custom_template_chain B --target_id A

```

If you had multiple IDs in your input sequence, multiple template files and you wanted to provide 3 custom templates, chain `A` from `custom_a.pdb`, chain `B` from `custom_b.pdb`, and chain B from `custom_c.pdb`, where `custom_a.pdb` and `custom_b.pdb` correspond to the ID `A` and `custom_c.pdb` corresponds to the ID `B`, you could run:

```bash
abcfold <input_json>  <output_dir> -abcopr --mmseqs2 --custom_template custom_a.pdb custom_b.pdb custom_c.pdb --custom_template_chain A B B --target_id A A B

```
### Output

ABCFold will output the AlphaFold, Boltz, Chai, OpenFold3, Protenix, RosettaFold3, IntelliFold, OpenDDE and ESMFold2 models in the `<output_dir>`, it will also produce an output page containing a results table and informative [PAE viewer](https://gitlab.gwdg.de/general-microbiology/pae-viewer). This is opened automatically in your default browser unless the `--no_server` or `--no_visuals` flags are used.

The results table includes the ipSAE score for each pair of molecules in contact, calculated with a bundled, unmodified copy of [ipSAE2](https://github.com/DunbrackLab/IPSAE2) (MIT licence). The full scores for each model are written to `<model>_ipsae.tsv` next to the model. If you use these scores, please cite ipSAE2 and the ipSAE preprints (see `abcfold/vendor/ipsae2/SOURCE.md`).

Unless the `--no_visuals` flag is used, you can then open the output pages by running:

```bash
cd <output_dir>
python open_output.py
```

## Main Page Example
![main_page_example](https://raw.githubusercontent.com/rigdenlab/ABCFold/refs/heads/main/abcfold/html/static/main_page_example.png)

## PAE Viewer example
![pae_viewer_example](https://raw.githubusercontent.com/rigdenlab/ABCFold/refs/heads/main/abcfold/html/static/pae_viewer_example.png)

The output page will be available on `http://localhost:8000/index.html`. If you need to rerun the server to create the output,
you will find `open_output.py` in your `<output_dir>`. This needs to be run from your `<output_dir>`.


## Running with Nextflow

ABCFold also runs as a [Nextflow](https://www.nextflow.io/) pipeline. This is the best way to run it on an HPC cluster. Each backend runs as its own GPU task, in parallel, and each one runs in its own Apptainer/Singularity image. There is no runtime set-up on the compute nodes.

```
PREPARE (core image)   check the input, MMseqs2 MSA, templates
   └─> PREDICT (one image per backend, one GPU task each)   boltz | chai1 | protenix | ...
          └─> REPORT (core image)   ipSAE, plots, output_models/, index.html
```

The pipeline uses the same steps as the `abcfold` command (`abcfold prepare`, `abcfold predict`, `abcfold report`), so the results are the same. If a backend fails, the report still shows the backends that worked.

### The process in short

Do steps 1 and 2 once, on a node that has internet access. Then do step 3 for each run.

```bash
# 1. Get the images: download the published images and convert them to .sif files (7-9 GB per backend)
scripts/setup_containers.sh --backends boltz,chai1 --image-dir /shared/abcfold/images

# 2. Download the model weights into a shared folder (needs a GPU for --warmup)
scripts/setup_containers.sh --backends boltz,chai1 --image-dir /shared/abcfold/images \
    --weights-dir /shared/abcfold/weights --warmup

# Optional: a small test run (ubiquitin, Boltz, 1 model)
nextflow run main.nf -profile test,apptainer,local \
    --image_dir /shared/abcfold/images --weights_dir /shared/abcfold/weights

# 3. Run
nextflow run main.nf -profile apptainer,slurm \
    --input inputs/ --backends boltz,chai1 \
    --image_dir /shared/abcfold/images --weights_dir /shared/abcfold/weights \
    --outdir results --gpu_cluster_options '--gres=gpu:1'

# 4. See the results: results/<name>/index.html (see "See the results on a cluster")
```

The sections below give the details of each step.

### 1. Get the images (a separate step)

The pipeline never builds or downloads an image. Get the images once, before the first run, with `scripts/setup_containers.sh`. If an image is missing, the pipeline stops before any task starts and tells you to run the script.

On every push that changes the code in the images, GitHub Actions (`.github/workflows/containers.yml`) builds one Docker image per backend and publishes it to the GitHub Container Registry. The tags are `sha-<commit>`, the branch name, and, from `main` and from releases, the version and `latest`. The script downloads these images and converts them to Apptainer/Singularity `.sif` files. The name of each file is `abcfold-<backend>.sif`:

```bash
# Download the published images and convert them (default; tag = the version of this checkout)
scripts/setup_containers.sh --backends boltz,chai1 --image-dir /shared/abcfold/images

# Another tag: a commit or a branch
scripts/setup_containers.sh --backends boltz,chai1 --tag sha-1a2b3c4 --image-dir /shared/abcfold/images

# Build them here from containers/abcfold.def (Apptainer --fakeroot, no Docker needed)
scripts/setup_containers.sh --mode build --backends boltz,chai1 --image-dir /shared/abcfold/images

# Use an image you already have (it must contain abcfold)
scripts/setup_containers.sh --mode link  --link boltz=/data/sif/my_boltz.sif --image-dir /shared/abcfold/images

# Only check the images in the folder
scripts/setup_containers.sh --mode verify --backends all --image-dir /shared/abcfold/images
```

The script checks each new image: `abcfold` starts, and the backend's env is in the image and runs. This check needs no GPU, weights or internet.

#### Disk space

Sizes of the `.sif` files and of the weights, measured on Linux x86_64 with CUDA 12.6 (ABCFold 1.2.0). The images do not contain weights. The weights are downloaded once into `--weights_dir` and all runs share them.

| Name | Image (`abcfold-<name>.sif`) | Weights in `--weights_dir` |
|---|---:|---:|
| `core` (PREPARE, REPORT) | 0.3 GB | 0.6 GB (`common/`, shared CCD data) |
| `boltz` | 8.7 GB | 7.6 GB (`.boltz/`) |
| `chai1` | 7.7 GB | 6.6 GB (`.chai1/`) |
| `protenix` | 7.2 GB | 1.4 GB (`checkpoint/`) |
| `openfold3` | 8.3 GB | 2.2 GB (`.openfold3/`) |
| `rosettafold3` | 8.5 GB | 2.9 GB (`.rosettafold3/`) |
| `intellifold` | 8.4 GB | 1.7 GB (`.intellifold/`) |
| `opendde` | 7.1 GB | 3.1 GB (`.cache/opendde/`) |
| `esmfold2` | 7.4 GB | 25 GB (`.cache/huggingface/`) |
| **All** | **about 69 GB** | **about 51 GB** |

A download or a build also needs temporary space for the image layers. `--mode pull` puts it next to the images (set `APPTAINER_TMPDIR` and `APPTAINER_CACHEDIR` to use another place). The layer cache stays in `<image-dir>/.cache`: delete it after the download to get the space back. A local build (`--mode build`) takes 10 to 40 minutes per backend.

The script always adds the `core` image (for PREPARE and REPORT). To give one backend a different image, use a parameter, for example `--boltz_image /path/to/boltz.sif`.

Model weights are not in the images. Download them once into a shared folder, on a node that has internet access. Compute nodes often do not. `--warmup` also runs one small prediction per backend (this needs a GPU), because Boltz and Chai-1 only download their weights on first use:

```bash
scripts/setup_containers.sh --weights-dir /shared/abcfold/weights --backends boltz,chai1 --warmup
```

### 2. Run

```bash
nextflow run main.nf -profile apptainer,slurm \
    --input inputs/ \
    --backends boltz,chai1,protenix \
    --image_dir /shared/abcfold/images \
    --weights_dir /shared/abcfold/weights \
    --outdir results \
    --gpu_cluster_options '--gres=gpu:1'
```

`--input` is one AF3 JSON, a folder of JSONs, or a glob. Each input gets its own folder in `--outdir`, named after the JSON file.

Profiles (use one from each group):

| Group | Profiles |
|---|---|
| Container engine | `apptainer` (default), `singularity`, `mamba` (no containers: `abcfold` on the host makes its own micromamba envs, as the plain command does) |
| Where tasks run | `local` (one GPU task at a time), `slurm`, `sge` |
| Test | `test` (ubiquitin, Boltz, 1 model) |

By default `--mmseqs2` uses the ColabFold MSA server, so PREPARE needs internet access. If your compute nodes have none, give a local database with `--mmseqs_database` (see `setup_mmseqs_databases.sh`).

Most `abcfold` options are parameters with the same name: `--mmseqs2` (default on), `--templates`, `--number_of_models`, `--num_recycles`, `--max_msa_seqs`, `--ligand_smiles`/`--ligand_ccd`, and `--extra_args '<any other abcfold flags>'`.

AlphaFold3 needs your licensed weights (`--model_params`, `--database_dir`). There is no ABCFold image for it. Give `--alphafold3_image` (an image with abcfold and AlphaFold3), or leave it out, and the AF3 task runs `abcfold` on the host. Without `--mmseqs2`, the other backends wait for AlphaFold3 and use its MSA, as `abcfold` does.

### 3. See the results on a cluster

The pipeline never starts a web server. Each input gets `<outdir>/<name>/index.html`. To see the page:

- **Serve it on the cluster, view it on your computer.** On the login node, run:
  ```bash
  abcfold serve results/<name> --port 8000 --no_browser      # listens on 127.0.0.1 only
  ```
  Then, on your own computer, run:
  ```bash
  ssh -L 8000:localhost:8000 <you>@<cluster-login-node>
  ```
  and open http://localhost:8000/index.html.
- **Copy it.** Copy `results/<name>` to your computer and run `python open_output.py` in that folder.

### Resources

Each task asks for a fixed amount of CPU and memory (`nextflow/conf/base.config`). A GPU task that fails is tried again once with more memory. `--max_memory`, `--max_cpus` and `--max_time` are upper limits for every task. With `-profile local`, the default memory and CPU limits are the size of the computer.

### Tests

The Nextflow tests use [nf-test](https://www.nf-test.com). See `tests/nextflow/README.md`.

```bash
nf-test test --tag ci     # no GPU and no images: stub runs of the whole pipeline + the PREPARE and REPORT modules
nf-test test --tag gpu    # the whole pipeline in the images on a GPU (ubiquitin; checks the pLDDT)
```

GitHub Actions runs the `ci` tests on every push (`.github/workflows/nextflow.yml`).

### The stage commands

You can also use the stages without Nextflow. Give each stage the same flags; `predict` needs exactly one backend flag:

```bash
abcfold prepare input.json run --mmseqs2 --boltz --chai1        # writes run/prepared/input_mmseqs.json
abcfold predict run/prepared/input_mmseqs.json run_boltz --boltz      # exits non-zero if the backend fails
abcfold predict run/prepared/input_mmseqs.json run_chai --chai1
cp -r run_boltz/. run_chai/. run/                                 # one folder for the report
abcfold report  run/prepared/input_mmseqs.json run --boltz --chai1
abcfold serve   run
```

The stage commands never write to `~/.abcfold_config.ini`, so parallel tasks can share it. To run a backend that is already installed on `PATH` (no micromamba), set `ABCFOLD_RUNTIME=native` or `runtime = native` in the `[Runtime]` section of the config file.


## Extra Features

Below are scripts for adding MMseqs2 MSAs and custom templates to AlphaFold3 input JSON files.

> [!WARNING]
> These scripts will only modify the input JSON files, I.E. they will NOT run AlphaFold3, Boltz, Chai-1, OpenFold3, Protenix, RosettaFold3, IntelliFold, OpenDDE or ESMFold2.

### Adding MMseqs2 MSAs and templates

To add MMseqs2 MSAs and templates to the AlphaFold3 input JSON, you can use the `mmseqs2msa`:

#### With Templates

To run the script with templates, use the following command:

```bash
mmseqs2msa --input_json <input_json> --output_json <output_json> --templates --num_templates <num_templates>
```

- `<input_json>`: Path to the input AlphaFold3 JSON file.
- `<output_json>`: [optional] Path to the output JSON file (default: `<input_json_stem>`_mmseqs.json).
- `<num_templates>`: [optional] The number of templates to use (default: 20)
- `<mmseqs_database>`: [optional] The path to the database used by a local copy of MMSeqs2, provided mmseqs is installed, the inclusion of this flag allows MMseqs2 to be run locally.

> [!NOTE]
> If you need to install the mmseqs databases you can use setup_mmseqs_databases.sh
> This replicates the MMSeqs2 database setup from ColabFold

```
bash
MMSEQS_NO_INDEX=1 ./setup_mmseqs_databases.sh /path/to/db_folder
```


#### Without Templates

To run the script without templates, use the following command:

```bash
mmseqs2msa --input_json <input_json> --output_json <output_json>
```

- `<input_json>`: Path to the input AlphaFold3 JSON file.
- `<output_json>`: [optional] Path to the output JSON file (default: `<input_json_stem>`_mmseqs.json).


### Adding custom templates

You may wish to add custom templates to your AlphaFold3 job, e.g. homologues which have yet to be deposited in the PDB. You can do so in two ways:

#### add_custom_template.py

If you just wish to add a custom template, you can use `custom_templates`:

```bash
custom_templates --input_json <input_json> --output_json <output_json> --custom_template <custom_template> --custom_template_chain <custom_template_chain> --target_id <target_id>
```

- `<input_json>`: Path to the input AlphaFold3 JSON file.
- `<output_json>`: [optional] Path to the output JSON file (default: `<input_json_stem>`_custom_template.json).
- `<custom_template>`: [optional] Path to a custom template file in mmCIF format or a list of custom templates.
- `<custom_template_chain>`: [conditionally required] The chain ID of the chain to use in your custom template, only required if using a multi-chain template. If providing a list of custom templates, you will need to provide a list of custom template chains.
- `<target_id>`: [conditionally required] The ID of the sequence the custom template relates to, only required if modelling a complex. If providing a list of custom templates, you can provide a single target ID if they all relate to the same target. Otherwise, you should provide a list of target IDs corresponding to the list of custom templates.


#### add_mmseqs_msa.py

If you wish to add a custom template and generate an MMseqs2 MSA/templates, you can use `mmseqs2msa`:

```bash
mmseqs2msa --input_json <input_json> --output_json <output_json> --templates --num_templates <num_templates> --custom_template <custom_template> --custom_template_chain <custom_template_chain> --target_id <target_id>
```

- `<input_json>`: Path to the input AlphaFold3 JSON file.
- `<output_json>`: [optional] Path to the output JSON file (default: `<input_json_stem>`_mmseqs.json).
- `<num_templates>`: [optional] The number of templates to use (default: 20)
- `<custom_template>`: [optional] Path to a custom template file in mmCIF format or a list of custom templates.
- `<custom_template_chain>`: [conditionally required] The chain ID of the chain to use in your custom template, only required if using a multi-chain template. If providing a list of custom templates, you will need to provide a list of custom template chains.
- `<target_id>`: [conditionally required] The ID of the sequence the custom template relates to, only required if modelling a complex. If providing a list of custom templates, you can provide a single target ID if they all relate to the same target. Otherwise, you should provide a list of target IDs corresponding to the list of custom templates.


### Possible Issues

#### Using `--target_id` with homo-oligomer

Below is an example of a hetero-3-mer. When modelling a homo-oligomer, id is given as a list, you should select 1 of the identifiers in the list.

```json
{
  "name": "7ZYH",
  "sequences": [
    {
      "protein": {
        "id": "A",
        "sequence": "SNAESKIKDCPWYDRGFCKHGPLCRHRHTRRVICVNYLVGFCPEGPSCKFMHPRFELPMGTTEQ"
      }
    },
    {
      "protein": {
        "id": ["B", "C"],
        "sequence": "SNAGSINGVPLLEVDLDSFEDKPWRKPGADLSDYFNYGFNEDTWKAYCEKQKRIRMGLEVIPVTSTTNK"
      }
    }
  ],
  "modelSeeds": [1],
  "dialect": "alphafold3",
  "version": 1
}
```

If you want to add a custom template to the first sequence, you can use `--target_id A`. If you wish to add a custom template to the second sequence, use `--target_id B` or `--target_id C`.

#### Boltz limitations

If modelling multiple copies of the same sequence in Boltz, the input JSON must be set up as follows:

```json
{
  "name": "7ZYH",
  "sequences": [
    {
      "protein": {
        "id": ["A", "B"],
        "sequence": "SNAESKIKDCPWYDRGFCKHGPLCRHRHTRRVICVNYLVGFCPEGPSCKFMHPRFELPMGTTEQ"
      }
    },
  ],
  "modelSeeds": [1],
  "dialect": "alphafold3",
  "version": 1
}
```

If the identical sequences are given as seperate entities (as shown below) you will encounter an error.

```json
{
  "name": "7ZYH",
  "sequences": [
    {
      "protein": {
        "id": "A",
        "sequence": "SNAESKIKDCPWYDRGFCKHGPLCRHRHTRRVICVNYLVGFCPEGPSCKFMHPRFELPMGTTEQ"
      }
    },
    {
      "protein": {
        "id": "B",
        "sequence": "SNAESKIKDCPWYDRGFCKHGPLCRHRHTRRVICVNYLVGFCPEGPSCKFMHPRFELPMGTTEQ"
      }
    }
  ],
  "modelSeeds": [1],
  "dialect": "alphafold3",
  "version": 1
}
```

Additionally, Boltz currently lack the ability to create linked-ligands and therefore covalent bonds between the chain/ligand will be missing.

#### OpenFold3 limitations

Currently OpenFold3 is unable to create bonded-pairs or alter the number of recycles. Therefore these options will be ignored if provided.

#### IntelliFold, OpenDDE and ESMFold2 limitations

- **IntelliFold** and **OpenDDE** both support MSAs, templates (`--templates` and `--custom_template`), and covalent `bondedAtomPairs`.
- **ESMFold2** does not support structural templates upstream, and AF3 `bondedAtomPairs` mapping is not yet implemented (both emit a warning and are ignored). ESMFold2 has no command line interface, so ABCFold drives its Python API from inside the isolated environment and writes AlphaFold3-style confidence files itself; it reports no ranking score of its own, so ABCFold derives one as `0.8 * ipTM + 0.2 * pTM` to keep the results table comparable.
- `--num_recycles` is ignored by IntelliFold, OpenDDE, and ESMFold2: IntelliFold and OpenDDE keep their own defaults and ESMFold2 runs with a fixed 20 loops.


## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

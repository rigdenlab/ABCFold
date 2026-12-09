"""
The three stages of an ABCFold run: prepare, predict and report.

``abcfold`` runs all three in one process. Workflow managers (the Nextflow
pipeline in ``nextflow/``) run each stage as its own task with the
``abcfold prepare``, ``abcfold predict`` and ``abcfold report`` commands:

* prepare: check the input JSON, add the MMseqs2 MSA, templates and the MSA cap.
* predict: run ONE backend on the prepared JSON.
* report: read the backend output folders and write the plots and output page.
"""

import json
import logging
import os
import re
import shutil
import socketserver
import sys
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from abcfold.html.html_utils import (PORT, NoCacheHTTPRequestHandler,
                                     get_all_cif_files, get_model_data,
                                     get_model_sequence_data,
                                     output_open_html_script, plots,
                                     render_template)
from abcfold.output.alphafold3 import AlphafoldOutput
from abcfold.output.boltz import BoltzOutput
from abcfold.output.chai import ChaiOutput
from abcfold.output.esmfold2 import Esmfold2Output
from abcfold.output.file_handlers import superpose_models
from abcfold.output.intellifold import IntellifoldOutput
from abcfold.output.opendde import OpenDDEOutput
from abcfold.output.openfold3 import OpenfoldOutput
from abcfold.output.protenix import ProtenixOutput
from abcfold.output.rosettafold3 import RosettafoldOutput
from abcfold.output.utils import (get_gap_indicies_by_model,
                                  insert_none_by_minus_one, make_dummy_m8_file)
from abcfold.scripts.abc_script_utils import (check_input_json,
                                              limit_json_msa_depth,
                                              make_dummy_af3_db)
from abcfold.scripts.add_custom_template import add_custom_template
from abcfold.scripts.add_mmseqs_msa import add_msa_to_json

logger = logging.getLogger("logger")

HTML_DIR = Path(__file__).parent / "html"
HTML_TEMPLATE = HTML_DIR.joinpath("abcfold.html.jinja2")
PLOTS_DIR = ".plots"
PREPARED_DIR = "prepared"  # abcfold prepare writes the run JSON here
TEMPLATE_HITS = "all_chains.m8"
AF3_JSON_DIR = "af3_json"  # predict --alphafold3 copies AF3's data JSON here


@dataclass(frozen=True)
class Backend:
    """How ABCFold runs one backend and reads its output back."""

    key: str  # argparse attribute, e.g. "boltz"
    label: str  # name on the output page, e.g. "Boltz"
    output_glob: str  # output folders the runner writes into output_dir
    model_prefix: str  # prefix of the copies in output_models/
    score_key: str = "scores"
    skip_negative_idx: bool = True
    uses_ligand_chain: bool = True
    make_output: Optional[Callable] = None


def _af3_output(dirs, input_params, name, rt_config, save_input):
    return AlphafoldOutput(dirs[0], input_params, name)


def _chai_output(dirs, input_params, name, rt_config, save_input):
    return ChaiOutput(dirs, input_params, name, rt_config, save_input)


def _default_output(cls):
    def make(dirs, input_params, name, rt_config, save_input):
        return cls(dirs, input_params, name, save_input)
    return make


# Run order. AlphaFold3 is first because it can rewrite the run JSON.
BACKENDS: Dict[str, Backend] = {
    b.key: b
    for b in [
        Backend("alphafold3", "AlphaFold3", "alphafold3_*", "af3",
                score_key="summary", skip_negative_idx=False,
                make_output=_af3_output),
        Backend("boltz", "Boltz", "boltz_results*", "boltz",
                score_key="json", skip_negative_idx=False,
                make_output=_default_output(BoltzOutput)),
        Backend("chai1", "Chai-1", "chai_output*", "chai",
                make_output=_chai_output),
        Backend("protenix", "Protenix", "protenix_results*", "protenix",
                make_output=_default_output(ProtenixOutput)),
        Backend("openfold3", "OpenFold3", "openfold_results*", "openfold",
                make_output=_default_output(OpenfoldOutput)),
        Backend("rosettafold3", "RosettaFold3", "rosettafold_results*",
                "rosettafold", make_output=_default_output(RosettafoldOutput)),
        Backend("intellifold", "IntelliFold", "intellifold_results*",
                "intellifold", uses_ligand_chain=False,
                make_output=_default_output(IntellifoldOutput)),
        Backend("opendde", "OpenDDE", "opendde_results*", "opendde",
                uses_ligand_chain=False,
                make_output=_default_output(OpenDDEOutput)),
        Backend("esmfold2", "ESMFold2", "esmfold2_results*", "esmfold2",
                uses_ligand_chain=False,
                make_output=_default_output(Esmfold2Output)),
    ]
}

# Order of the models on the output page (kept from earlier releases).
REPORT_ORDER = [
    "alphafold3", "boltz", "chai1", "openfold3", "protenix", "rosettafold3",
    "intellifold", "opendde", "esmfold2",
]


def selected_backends(args) -> List[str]:
    """Return the backends selected on the command line, in run order."""
    return [key for key in BACKENDS if getattr(args, key, False)]


@dataclass
class Prepared:
    """The run JSON that the backends use, and the files made with it."""

    run_json: Path
    input_params: dict
    name: str
    template_hits_path: Optional[Path] = None
    outputs: Dict[str, Any] = field(default_factory=dict)


def load_prepared(run_json: Path) -> Prepared:
    """Read a JSON that ``abcfold prepare`` wrote."""
    run_json = Path(run_json)
    with open(run_json) as f:
        input_params = json.load(f)
    name = input_params.get("name")
    if name is None:
        logger.error("Input JSON must contain a 'name' field")
        sys.exit(1)
    hits = run_json.parent.joinpath(TEMPLATE_HITS)
    has_hits = hits.exists() and hits.stat().st_size > 0
    return Prepared(run_json, input_params, name, hits if has_hits else None)


def prepare(args, work_dir: Path) -> Prepared:
    """
    Check the input JSON and add the MSA, templates and the MSA depth cap.

    Args:
        args (argparse.Namespace): Parsed command-line arguments
        work_dir (Path): Folder for the intermediate files

    Returns:
        Prepared: The run JSON and its parameters
    """
    args.input_json = check_input_json(
        args.input_json,
        output_dir=args.output_dir,
        use_af3_templates=args.use_af3_template_search,
    )

    with open(args.input_json, "r") as f:
        input_params = json.load(f)

    name = input_params.get("name")
    if name is None:
        logger.error("Input JSON must contain a 'name' field")
        sys.exit(1)

    template_hits_path = None
    if args.mmseqs2:
        input_json = Path(args.input_json)
        if not args.output_json:
            run_json = work_dir.joinpath(
                input_json.name.replace(".json", "_mmseqs.json")
            )
        else:
            run_json = Path(args.output_json)

        input_params = add_msa_to_json(
            input_json=input_json,
            mmseqs_db=args.mmseqs_database,
            templates=args.templates,
            num_templates=args.num_templates,
            chai_template_output=work_dir.joinpath(TEMPLATE_HITS),
            input_params=input_params,
            output_json=run_json,
            to_file=True,
        )
        if args.templates:
            template_hits_path = work_dir.joinpath(TEMPLATE_HITS)
    else:
        run_json = Path(args.input_json)

    if args.custom_template is not None:
        add_custom_template(
            run_json,
            args.target_id,
            args.custom_template,
            args.custom_template_chain,
            output_json=run_json,
            to_file=True
        )

    # Optionally cap the MSA depth. Write to a temp copy so we never mutate
    # the user's original input json (run_json may point at it).
    if args.max_msa_seqs:
        limited_json = work_dir.joinpath("msa_limited.json")
        input_params = limit_json_msa_depth(
            run_json, limited_json, args.max_msa_seqs
        )
        run_json = limited_json
        logger.info(
            "Limiting MSA depth to %d sequence(s)", args.max_msa_seqs
        )

    return Prepared(run_json, input_params, name, template_hits_path)


def predict(
    key: str,
    prepared: Prepared,
    args,
    rt_config: dict,
    work_dir: Path,
    build_output: bool = True,
) -> bool:
    """
    Run one backend on the prepared JSON.

    AlphaFold3 rewrites the run JSON with its own MSA. After a good AlphaFold3
    run, ``prepared`` points to that JSON, so that later backends use it.
    With ``build_output=False`` (the predict stage) the AlphaFold3 output is
    only renamed, and ``abcfold report`` reads it later.

    Returns:
        bool: True if the backend made models
    """
    run_json = prepared.run_json
    output_dir = args.output_dir

    if key == "alphafold3":
        from abcfold.alphafold3.run_alphafold3 import run_alphafold3

        af3_database = args.database_dir
        if args.mmseqs2 or (
            any(
                seq.get("protein", {}).get("unpairedMsa")
                or seq.get("protein", {}).get("unpairedMsaPath")
                for seq in prepared.input_params["sequences"]
            )
        ):
            af3_database = make_dummy_af3_db(work_dir)

        success = run_alphafold3(
            input_json=run_json,
            output_dir=output_dir,
            model_params=args.model_params,
            database_dir=af3_database,
            number_of_models=args.number_of_models,
            num_recycles=args.num_recycles,
            sif_path=args.af3_sif_path,
            save_distogram=args.save_distogram,
            config=rt_config
        )
        if success:
            pattern = re.compile(f"^{prepared.name}.*", re.IGNORECASE)
            af3_out_dir = [
                dir_
                for dir_ in output_dir.glob("*")
                if dir_.is_dir() and pattern.match(dir_.name)
            ][0]
            if build_output:
                ao = AlphafoldOutput(
                    af3_out_dir, prepared.input_params, prepared.name
                )
                prepared.outputs[key] = ao
                prepared.run_json = ao.input_json
            else:
                af3_out_dir = af3_out_dir.rename(
                    output_dir.joinpath(f"alphafold3_{prepared.name}")
                )
                # Keep AF3's file name: later backends name their models after it
                af3_json = list(af3_out_dir.glob("*_data.json"))[0]
                json_dir = output_dir.joinpath(AF3_JSON_DIR)
                json_dir.mkdir(exist_ok=True)
                prepared.run_json = Path(
                    shutil.copy(af3_json, json_dir.joinpath(af3_json.name))
                )
                with open(prepared.run_json) as f:
                    prepared.input_params = json.load(f)
            # AF3 rewrites the run json; re-apply the MSA cap so predictors
            # run after AF3 (Boltz, Chai, ...) also see the reduced depth.
            if args.max_msa_seqs:
                prepared.input_params = limit_json_msa_depth(
                    prepared.run_json, prepared.run_json, args.max_msa_seqs
                )
        return success

    if key == "boltz":
        from abcfold.boltz.run_boltz import run_boltz

        return run_boltz(
            input_json=run_json,
            output_dir=output_dir,
            save_input=args.save_input,
            number_of_models=args.number_of_models,
            num_recycles=args.num_recycles,
            template_threshold=args.boltz_template_threshold,
            config=rt_config
        )

    if key == "chai1":
        from abcfold.chai1.run_chai1 import run_chai

        template_hits_path = None
        if args.templates and prepared.template_hits_path is not None:
            template_hits_path = prepared.template_hits_path
        elif args.templates:
            template_hits_path = make_dummy_m8_file(run_json, work_dir)

        return run_chai(
            input_json=run_json,
            output_dir=output_dir,
            save_input=args.save_input,
            number_of_models=args.number_of_models,
            num_recycles=args.num_recycles,
            template_hits_path=template_hits_path,
            mmseqs_database=args.mmseqs_database,
            config=rt_config
        )

    if key == "protenix":
        from abcfold.protenix.run_protenix import run_protenix

        return run_protenix(
            input_json=run_json,
            output_dir=output_dir,
            save_input=args.save_input,
            number_of_models=args.number_of_models,
            num_recycles=args.num_recycles,
            config=rt_config
        )

    if key == "openfold3":
        from abcfold.openfold3.run_openfold3 import run_openfold

        return run_openfold(
            input_json=run_json,
            output_dir=output_dir,
            save_input=args.save_input,
            number_of_models=args.number_of_models,
            input_ckpt=args.inference_ckpt_path,
            config=rt_config
        )

    if key == "rosettafold3":
        from abcfold.rosettafold3.run_rosettafold3 import run_rosettafold

        return run_rosettafold(
            input_json=run_json,
            output_dir=output_dir,
            save_input=args.save_input,
            number_of_models=args.number_of_models,
            config=rt_config
        )

    if key == "intellifold":
        from abcfold.intellifold.run_intellifold import run_intellifold

        return run_intellifold(
            input_json=run_json,
            output_dir=output_dir,
            save_input=args.save_input,
            number_of_models=args.number_of_models,
            config=rt_config
        )

    if key == "opendde":
        from abcfold.opendde.run_opendde import run_opendde

        return run_opendde(
            input_json=run_json,
            output_dir=output_dir,
            save_input=args.save_input,
            number_of_models=args.number_of_models,
            config=rt_config
        )

    if key == "esmfold2":
        from abcfold.esmfold2.run_esmfold2 import run_esmfold2

        return run_esmfold2(
            input_json=run_json,
            output_dir=output_dir,
            save_input=args.save_input,
            number_of_models=args.number_of_models,
            config=rt_config
        )

    raise ValueError(f"Unknown backend: {key}")


def collect_outputs(
    keys: List[str],
    prepared: Prepared,
    output_dir: Path,
    rt_config: dict,
    save_input: bool = False,
) -> List[Tuple[Backend, Any]]:
    """
    Read the output folders of each backend in ``keys``.

    A backend with no output folder is skipped with a warning, so the report
    still shows the backends that worked.

    Returns:
        list: (Backend, output object) pairs in report order
    """
    collected = []
    for key in REPORT_ORDER:
        if key not in keys:
            continue
        backend = BACKENDS[key]
        if key in prepared.outputs:
            collected.append((backend, prepared.outputs[key]))
            continue
        dirs = sorted(d for d in output_dir.glob(backend.output_glob) if d.is_dir())
        if not dirs:
            logger.warning("No %s output found in %s", backend.label, output_dir)
            continue
        assert backend.make_output is not None
        output = backend.make_output(
            dirs, prepared.input_params, prepared.name, rt_config, save_input
        )
        prepared.outputs[key] = output
        collected.append((backend, output))
    return collected


def report(
    args,
    collected: List[Tuple[Backend, Any]],
    prepared: Prepared,
) -> Optional[Path]:
    """
    Write the plots, the output_models folder and the output page.

    Returns:
        Path: The index.html path, or None if there was nothing to show
    """
    output_dir = Path(args.output_dir)
    ccp4cloud = bool(getattr(args, "ccp4cloud", False))

    if not collected:
        logger.error("No models were generated")
        return None

    output_dir.joinpath(PLOTS_DIR).mkdir(parents=True, exist_ok=True)
    outputs = [output for _, output in collected]
    plot_dict = plots(
        outputs,
        output_dir.joinpath(PLOTS_DIR),
        make_pae_plots=not ccp4cloud,
    )

    cif_models = [
        cif_file
        for cif_list in get_all_cif_files(outputs).values()
        for cif_file in cif_list
    ]
    gap_indices = get_gap_indicies_by_model(*cif_models)

    ligand_chain = getattr(args, "ligand_chain", None)
    affinity_scores: Dict[str, Dict[str, Any]] = {}
    if getattr(args, "ligand_smiles", None) or getattr(args, "ligand_ccd", None):
        from abcfold.affinity.run_affinity import (extract_affinity_msa,
                                                   run_boltz_affinity)

        affinity_msa = extract_affinity_msa(prepared.input_params, output_dir)
        affinity_scores = run_boltz_affinity(
            [cif.pathway for cif in cif_models],
            output_dir,
            smiles=args.ligand_smiles,
            ccd=args.ligand_ccd,
            ligand_chain=ligand_chain,
            msa=affinity_msa,
        )

    programs_run = []
    combined_models: List[Dict[str, Any]] = []
    for backend, run_output in collected:
        programs_run.append(backend.label)
        for seed in run_output.output.keys():
            for idx in run_output.output[seed].keys():
                if backend.skip_negative_idx and idx < 0:
                    continue
                model = run_output.output[seed][idx]["cif"]
                model.check_clashes()
                score_file = run_output.output[seed][idx][backend.score_key]
                plddt = model.residue_plddts
                pae = run_output.output[seed][idx]["af3_pae"]
                if id(model) in gap_indices:
                    plddt = insert_none_by_minus_one(gap_indices[id(model)], plddt)
                kwargs: Dict[str, Any] = {"affinity_scores": affinity_scores}
                if backend.uses_ligand_chain:
                    kwargs["ligand_chain"] = ligand_chain
                combined_models.append(
                    get_model_data(
                        model,
                        plot_dict,
                        backend.label,
                        plddt,
                        pae,
                        score_file,
                        output_dir,
                        **kwargs,
                    )
                )

    # Make the output directory for the models
    prefixes = {b.label: b.model_prefix for b in BACKENDS.values()}
    os.makedirs(output_dir.joinpath("output_models"), exist_ok=True)
    output_models: List[Union[str, Path]] = []
    for model in combined_models:
        cif_file = output_dir.joinpath(model["model_path"])
        output_name = (
            prefixes[model["model_source"]] + "_model_" + model["model_id"][-1] + ".cif"
        )
        out_path = output_dir.joinpath("output_models").joinpath(output_name)
        shutil.copy(cif_file, out_path)
        output_models.append(out_path)
    # Superpose the models
    if len(output_models) > 1:
        superpose_models(output_models)

    sequence_data = get_model_sequence_data(cif_models)
    sequence = ""
    for key in sequence_data.keys():
        sequence += sequence_data[key]
    chain_data = {}
    ref = 0
    for key in sequence_data.keys():
        chain_data["Chain " + key] = (ref, len(sequence_data[key]) + ref - 1)
        ref += len(sequence_data[key])
    results_dict = {
        "sequence": sequence,
        "models": combined_models,
        "plotly_path": Path(plot_dict["plddt"])
        .relative_to(output_dir.resolve())
        .as_posix(),
        "chain_data": chain_data,
        "ccp4cloud": ccp4cloud,
    }
    results_json = json.dumps(results_dict)

    if not output_dir.joinpath(".feature_viewer").exists():
        shutil.copytree(HTML_DIR, output_dir / ".feature_viewer")

    if len(programs_run) > 1:
        programs = (
            "Structure predictions for: "
            + ", ".join(programs_run[:-1])
            + " and "
            + programs_run[-1]
        )
    else:
        programs = "Structure predictions for: " + programs_run[0]

    html_out = output_dir.joinpath("index.html").resolve()
    render_template(
        HTML_TEMPLATE,
        html_out,
        abcfold_html_dir=".feature_viewer",
        programs=programs,
        results_json=results_json,
        version=0.1,
    )
    logger.info(f"Output page written to {html_out}")

    if ccp4cloud:
        logger.info(
            "ccp4cloud mode: local server disabled and model "
            "visualisations column omitted"
        )
        return html_out

    output_open_html_script(str(output_dir.joinpath("open_output.py")), port=PORT)
    return html_out


def serve(
    directory: Path,
    port: int = PORT,
    host: str = "",
    open_browser: bool = True,
) -> None:
    """
    Serve an ABCFold output folder over HTTP until Ctrl+C.

    On a cluster, use ``host="127.0.0.1"`` and ``open_browser=False``, then
    forward the port from your own computer:
    ``ssh -L <port>:localhost:<port> <cluster>``.
    """
    directory = Path(directory).resolve()
    if not directory.joinpath("index.html").exists():
        logger.error("No index.html in %s. Run 'abcfold report' first.", directory)
        sys.exit(1)

    os.chdir(directory)
    with socketserver.TCPServer((host, port), NoCacheHTTPRequestHandler) as httpd:
        logger.info(f"Serving at port {port}: http://localhost:{port}/index.html")
        logger.info("Press Ctrl+C to stop the server")
        if open_browser:
            webbrowser.open(f"http://localhost:{port}/index.html")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            logger.info("Server stopped")

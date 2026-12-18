import configparser
import json
import os
import re
import shutil
import socketserver
import sys
import tempfile
import webbrowser
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Tuple, Union

from abcfold.alphafold3.run_alphafold3 import run_alphafold3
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
                                  insert_none_by_minus_one, make_dummy_m8_file,
                                  verify_config_file)
from abcfold.scripts.abc_script_utils import (check_input_json,
                                              limit_json_msa_depth, make_dir,
                                              make_dummy_af3_db, setup_logger)
from abcfold.scripts.add_custom_template import add_custom_template
from abcfold.scripts.add_mmseqs_msa import add_msa_to_json

logger = setup_logger()

HTML_DIR = Path(__file__).parent / "html"
HTML_TEMPLATE = HTML_DIR.joinpath("abcfold.html.jinja2")
PLOTS_DIR = ".plots"

ModelOutput = Union[
    AlphafoldOutput, BoltzOutput, ChaiOutput,
    ProtenixOutput, OpenfoldOutput, RosettafoldOutput,
    IntellifoldOutput, OpenDDEOutput, Esmfold2Output,
]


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
    outputs: List[ModelOutput] = []

    args.output_dir = Path(args.output_dir)

    if args.mmseqs2:
        logger.info("MMSeqs2 Selected, all other MSAs will be ignored")

    # A dry run only sets up environments/weights, so skip creating output dirs.
    if not getattr(args, "dry_run", False):
        make_dir(args.output_dir, overwrite=args.override)
        make_dir(args.output_dir.joinpath(PLOTS_DIR))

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
    mmseqs_api_url = getattr(args, "mmseqs_api_url", None)
    if (
        mmseqs_api_url is not None
        and mmseqs_api_url != defaults.get("mmseqs_api_url")
    ):
        if not config.has_section("APIs"):
            config.add_section("APIs")
        config.set("APIs", "mmseqs_api_url", mmseqs_api_url)
        updated_config = True
    if updated_config:
        with open(config_file, "w") as f:
            config.write(f)

    rt_config = {}
    for section in config.sections():
        rt_config.update(dict(config.items(section)))

    if getattr(args, "dry_run", False):
        from abcfold.dry_run import setup_environments

        setup_environments(args, rt_config)
        return

    args = raise_argument_errors(args)
    # Ensure that the input json file is valid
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

    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        if args.mmseqs2:
            if not args.output_json:
                input_json = Path(args.input_json)
                run_json = temp_dir.joinpath(
                    input_json.name.replace(".json", "_mmseqs.json")
                )
            else:
                input_json = Path(args.input_json)
                run_json = Path(args.output_json)

            input_params = add_msa_to_json(
                input_json=input_json,
                mmseqs_db=args.mmseqs_database,
                templates=args.templates,
                num_templates=args.num_templates,
                chai_template_output=temp_dir.joinpath("all_chains.m8"),
                input_params=input_params,
                output_json=run_json,
                to_file=True,
                host_url=rt_config.get(
                    "mmseqs_api_url", "https://api.colabfold.com"
                ),
            )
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
            limited_json = temp_dir.joinpath("msa_limited.json")
            input_params = limit_json_msa_depth(
                run_json, limited_json, args.max_msa_seqs
            )
            run_json = limited_json
            logger.info(
                "Limiting MSA depth to %d sequence(s)", args.max_msa_seqs
            )

        successful_runs = []
        if args.alphafold3:
            af3_database = args.database_dir
            if args.mmseqs2 or (
                any(
                    seq.get("protein", {}).get("unpairedMsa")
                    or seq.get("protein", {}).get("unpairedMsaPath")
                    for seq in input_params["sequences"]
                )
            ):
                af3_database = make_dummy_af3_db(temp_dir)

            af3_success = run_alphafold3(
                input_json=run_json,
                output_dir=args.output_dir,
                model_params=args.model_params,
                database_dir=af3_database,
                number_of_models=args.number_of_models,
                num_recycles=args.num_recycles,
                sif_path=af3_sif,
                save_distogram=args.save_distogram,
                config=rt_config
            )

            if af3_success:
                pattern = re.compile(f"^{name}.*", re.IGNORECASE)
                af3_out_dir = list(
                    [
                        dir_
                        for dir_ in args.output_dir.glob("*")
                        if dir_.is_dir() and pattern.match(dir_.name)
                    ]
                )[0]
                ao = AlphafoldOutput(af3_out_dir, input_params, name)
                outputs.append(ao)
                run_json = ao.input_json
                # AF3 rewrites the run json; re-apply the MSA cap so predictors
                # run after AF3 (Boltz, Chai, ...) also see the reduced depth.
                if args.max_msa_seqs:
                    input_params = limit_json_msa_depth(
                        run_json, run_json, args.max_msa_seqs
                    )
            successful_runs.append(af3_success)

        if args.boltz:
            from abcfold.boltz.run_boltz import run_boltz

            boltz_success = run_boltz(
                input_json=run_json,
                output_dir=args.output_dir,
                save_input=args.save_input,
                number_of_models=args.number_of_models,
                num_recycles=args.num_recycles,
                template_threshold=args.boltz_template_threshold,
                config=rt_config
            )

            if boltz_success:
                bolt_out_dirs = list(args.output_dir.glob("boltz_results*"))
                bo = BoltzOutput(bolt_out_dirs, input_params, name, args.save_input)
                outputs.append(bo)
            successful_runs.append(boltz_success)

        if args.chai1:
            from abcfold.chai1.run_chai1 import run_chai

            template_hits_path = None
            if args.templates and args.mmseqs2:
                template_hits_path = temp_dir.joinpath("all_chains.m8")
            elif args.templates:
                template_hits_path = make_dummy_m8_file(run_json, temp_dir)

            chai_success = run_chai(
                input_json=run_json,
                output_dir=args.output_dir,
                save_input=args.save_input,
                number_of_models=args.number_of_models,
                num_recycles=args.num_recycles,
                template_hits_path=template_hits_path,
                mmseqs_database=args.mmseqs_database,
                config=rt_config
            )

            if chai_success:
                chai_output_dirs = list(args.output_dir.glob("chai_output*"))
                co = ChaiOutput(
                    chai_output_dirs, input_params, name, rt_config, args.save_input
                    )
                outputs.append(co)
            successful_runs.append(chai_success)

        if args.protenix:
            from abcfold.protenix.run_protenix import run_protenix

            protenix_success = run_protenix(
                input_json=run_json,
                output_dir=args.output_dir,
                save_input=args.save_input,
                number_of_models=args.number_of_models,
                num_recycles=args.num_recycles,
                config=rt_config
            )

            if protenix_success:
                protenix_output_dirs = list(args.output_dir.glob("protenix_results*"))
                po = ProtenixOutput(
                    protenix_output_dirs, input_params, name, args.save_input
                )
                outputs.append(po)
            successful_runs.append(protenix_success)

        if args.openfold3:
            from abcfold.openfold3.run_openfold3 import run_openfold

            openfold_success = run_openfold(
                input_json=run_json,
                output_dir=args.output_dir,
                save_input=args.save_input,
                number_of_models=args.number_of_models,
                input_ckpt=args.inference_ckpt_path,
                config=rt_config
            )

            if openfold_success:
                openfold_output_dirs = list(args.output_dir.glob("openfold_results*"))
                oo = OpenfoldOutput(
                    openfold_output_dirs, input_params, name, args.save_input
                )
                outputs.append(oo)
            successful_runs.append(openfold_success)

        if args.rosettafold3:
            from abcfold.rosettafold3.run_rosettafold3 import run_rosettafold

            rosettafold_success = run_rosettafold(
                input_json=run_json,
                output_dir=args.output_dir,
                save_input=args.save_input,
                number_of_models=args.number_of_models,
                config=rt_config
            )

            if rosettafold_success:
                rosettafold_output_dirs = list(
                    args.output_dir.glob("rosettafold_results*")
                )
                ro = RosettafoldOutput(
                    rosettafold_output_dirs, input_params, name, args.save_input
                )
                outputs.append(ro)

            successful_runs.append(rosettafold_success)

        if args.intellifold:
            from abcfold.intellifold.run_intellifold import run_intellifold

            intellifold_success = run_intellifold(
                input_json=run_json,
                output_dir=args.output_dir,
                save_input=args.save_input,
                number_of_models=args.number_of_models,
                config=rt_config
            )

            if intellifold_success:
                intellifold_output_dirs = list(
                    args.output_dir.glob("intellifold_results*")
                )
                io_ = IntellifoldOutput(
                    intellifold_output_dirs, input_params, name, args.save_input
                )
                outputs.append(io_)

            successful_runs.append(intellifold_success)

        if args.opendde:
            from abcfold.opendde.run_opendde import run_opendde

            opendde_success = run_opendde(
                input_json=run_json,
                output_dir=args.output_dir,
                save_input=args.save_input,
                number_of_models=args.number_of_models,
                config=rt_config
            )

            if opendde_success:
                opendde_output_dirs = list(args.output_dir.glob("opendde_results*"))
                do = OpenDDEOutput(
                    opendde_output_dirs, input_params, name, args.save_input
                )
                outputs.append(do)

            successful_runs.append(opendde_success)

        if args.esmfold2:
            from abcfold.esmfold2.run_esmfold2 import run_esmfold2

            esmfold2_success = run_esmfold2(
                input_json=run_json,
                output_dir=args.output_dir,
                save_input=args.save_input,
                number_of_models=args.number_of_models,
                config=rt_config
            )

            if esmfold2_success:
                esmfold2_output_dirs = list(
                    args.output_dir.glob("esmfold2_results*")
                )
                eo = Esmfold2Output(
                    esmfold2_output_dirs, input_params, name, args.save_input
                )
                outputs.append(eo)

            successful_runs.append(esmfold2_success)

        if args.no_visuals:
            logger.info("Visuals disabled")
            return

        if not any(successful_runs):
            logger.error("No models were generated")
            return

        plot_dict = plots(
            outputs,
            args.output_dir.joinpath(PLOTS_DIR),
            make_pae_plots=not getattr(args, "ccp4cloud", False),
        )

        programs_run = []
        cif_models = [
            cif_file
            for cif_list in get_all_cif_files(outputs).values()
            for cif_file in cif_list
        ]
        gap_indices = get_gap_indicies_by_model(*cif_models)

        ligand_chain = getattr(args, "ligand_chain", None)
        affinity_scores: Dict[str, Dict[str, Any]] = {}
        if getattr(args, "ligand_smiles", None) or getattr(
            args, "ligand_ccd", None
        ):
            from abcfold.affinity.run_affinity import (extract_affinity_msa,
                                                       run_boltz_affinity)

            affinity_msa = extract_affinity_msa(
                input_params, args.output_dir
            )
            affinity_scores = run_boltz_affinity(
                [cif.pathway for cif in cif_models],
                args.output_dir,
                smiles=args.ligand_smiles,
                ccd=args.ligand_ccd,
                ligand_chain=ligand_chain,
                msa=affinity_msa,
            )

        alphafold_models: Dict[str, List[Dict[str, Any]]] = {"models": []}

        if args.alphafold3:
            if af3_success:
                programs_run.append("AlphaFold3")
                for seed in ao.output.keys():
                    for idx in ao.output[seed].keys():
                        model = ao.output[seed][idx]["cif"]
                        model.check_clashes()
                        score_file = ao.output[seed][idx]["summary"]
                        plddt = model.residue_plddts
                        pae = ao.output[seed][idx]["af3_pae"]
                        if id(model) in gap_indices:
                            plddt = insert_none_by_minus_one(
                                gap_indices[id(model)], plddt
                            )
                        model_data = get_model_data(
                            model,
                            plot_dict,
                            "AlphaFold3",
                            plddt,
                            pae,
                            score_file,
                            args.output_dir,
                            affinity_scores=affinity_scores,
                            ligand_chain=ligand_chain,
                        )
                        alphafold_models["models"].append(model_data)

        boltz_models: Dict[str, List[Dict[str, Any]]] = {"models": []}
        if args.boltz:
            if boltz_success:
                programs_run.append("Boltz")
                for seed in bo.output.keys():
                    for idx in bo.output[seed].keys():
                        model = bo.output[seed][idx]["cif"]
                        model.check_clashes()
                        score_file = bo.output[seed][idx]["json"]
                        plddt = model.residue_plddts
                        pae = bo.output[seed][idx]["af3_pae"]
                        if id(model) in gap_indices:
                            plddt = insert_none_by_minus_one(
                                gap_indices[id(model)], plddt
                            )
                        model_data = get_model_data(
                            model,
                            plot_dict,
                            "Boltz",
                            plddt,
                            pae,
                            score_file,
                            args.output_dir,
                            affinity_scores=affinity_scores,
                            ligand_chain=ligand_chain,
                        )
                        boltz_models["models"].append(model_data)

        chai_models: Dict[str, List[Dict[str, Any]]] = {"models": []}
        if args.chai1:
            if chai_success:
                programs_run.append("Chai-1")
                for seed in co.output.keys():
                    for idx in co.output[seed].keys():
                        if idx >= 0:
                            model = co.output[seed][idx]["cif"]
                            model.check_clashes()
                            score_file = co.output[seed][idx]["scores"]
                            plddt = model.residue_plddts
                            pae = co.output[seed][idx]["af3_pae"]
                            if id(model) in gap_indices:
                                plddt = insert_none_by_minus_one(
                                    gap_indices[id(model)], plddt
                                )
                            model_data = get_model_data(
                                model,
                                plot_dict,
                                "Chai-1",
                                plddt,
                                pae,
                                score_file,
                                args.output_dir,
                                affinity_scores=affinity_scores,
                                ligand_chain=ligand_chain,
                            )
                            chai_models["models"].append(model_data)

        openfold_models: Dict[str, List[Dict[str, Any]]] = {"models": []}
        if args.openfold3:
            if openfold_success:
                programs_run.append("OpenFold3")
                for seed in oo.output.keys():
                    for idx in oo.output[seed].keys():
                        if idx >= 0:
                            model = oo.output[seed][idx]["cif"]
                            model.check_clashes()
                            score_file = oo.output[seed][idx]["scores"]
                            plddt = model.residue_plddts
                            pae = oo.output[seed][idx]["af3_pae"]
                            if id(model) in gap_indices:
                                plddt = insert_none_by_minus_one(
                                    gap_indices[id(model)], plddt
                                )
                            model_data = get_model_data(
                                model,
                                plot_dict,
                                "OpenFold3",
                                plddt,
                                pae,
                                score_file,
                                args.output_dir,
                                affinity_scores=affinity_scores,
                                ligand_chain=ligand_chain,
                            )
                            openfold_models["models"].append(model_data)

        protenix_models: Dict[str, List[Dict[str, Any]]] = {"models": []}
        if args.protenix:
            if protenix_success:
                programs_run.append("Protenix")
                for seed in po.output.keys():
                    for idx in po.output[seed].keys():
                        if idx >= 0:
                            model = po.output[seed][idx]["cif"]
                            model.check_clashes()
                            score_file = po.output[seed][idx]["scores"]
                            plddt = model.residue_plddts
                            pae = po.output[seed][idx]["af3_pae"]
                            if id(model) in gap_indices:
                                plddt = insert_none_by_minus_one(
                                    gap_indices[id(model)], plddt
                                )
                            model_data = get_model_data(
                                model,
                                plot_dict,
                                "Protenix",
                                plddt,
                                pae,
                                score_file,
                                args.output_dir,
                                affinity_scores=affinity_scores,
                                ligand_chain=ligand_chain,
                            )
                            protenix_models["models"].append(model_data)

        rosettafold_models: Dict[str, List[Dict[str, Any]]] = {"models": []}
        if args.rosettafold3:
            if rosettafold_success:
                programs_run.append("RosettaFold3")
                for seed in ro.output.keys():
                    for idx in ro.output[seed].keys():
                        if idx >= 0:
                            model = ro.output[seed][idx]["cif"]
                            model.check_clashes()
                            score_file = ro.output[seed][idx]["scores"]
                            plddt = model.residue_plddts
                            pae = ro.output[seed][idx]["af3_pae"]
                            if id(model) in gap_indices:
                                plddt = insert_none_by_minus_one(
                                    gap_indices[id(model)], plddt
                                )
                            model_data = get_model_data(
                                model,
                                plot_dict,
                                "RosettaFold3",
                                plddt,
                                pae,
                                score_file,
                                args.output_dir,
                                affinity_scores=affinity_scores,
                                ligand_chain=ligand_chain,
                            )
                            rosettafold_models["models"].append(model_data)

        # Backends added after RosettaFold3 all expose the same seed/sample
        # output shape, so they are collected in one pass.
        extra_models: Dict[str, List[Dict[str, Any]]] = {"models": []}
        extra_runs: List[Tuple[ModelOutput, str]] = []
        if args.intellifold and intellifold_success:
            extra_runs.append((io_, "IntelliFold"))
        if args.opendde and opendde_success:
            extra_runs.append((do, "OpenDDE"))
        if args.esmfold2 and esmfold2_success:
            extra_runs.append((eo, "ESMFold2"))

        for run_output, program in extra_runs:
            programs_run.append(program)
            for seed in run_output.output.keys():
                for idx in run_output.output[seed].keys():
                    if idx < 0:
                        continue
                    model = run_output.output[seed][idx]["cif"]
                    model.check_clashes()
                    score_file = run_output.output[seed][idx]["scores"]
                    plddt = model.residue_plddts
                    pae = run_output.output[seed][idx]["af3_pae"]
                    if id(model) in gap_indices:
                        plddt = insert_none_by_minus_one(
                            gap_indices[id(model)], plddt
                        )
                    model_data = get_model_data(
                        model,
                        plot_dict,
                        program,
                        plddt,
                        pae,
                        score_file,
                        args.output_dir,
                        affinity_scores=affinity_scores,
                    )
                    extra_models["models"].append(model_data)

        combined_models = (
            alphafold_models["models"] +
            boltz_models["models"] +
            chai_models["models"] +
            openfold_models["models"] +
            protenix_models["models"] +
            rosettafold_models["models"] +
            extra_models["models"]
        )

        # Make the output directory for the models
        os.makedirs(args.output_dir.joinpath("output_models"), exist_ok=True)
        output_models = []
        for model in combined_models:
            cif_file = args.output_dir.joinpath(model["model_path"])
            if model["model_source"] == "AlphaFold3":
                output_name = "af3_model_" + model["model_id"][-1] + ".cif"
            elif model["model_source"] == "Boltz":
                output_name = "boltz_model_" + model["model_id"][-1] + ".cif"
            elif model["model_source"] == "Chai-1":
                output_name = "chai_model_" + model["model_id"][-1] + ".cif"
            elif model["model_source"] == "OpenFold3":
                output_name = "openfold_model_" + model["model_id"][-1] + ".cif"
            elif model["model_source"] == "Protenix":
                output_name = "protenix_model_" + model["model_id"][-1] + ".cif"
            elif model["model_source"] == "RosettaFold3":
                output_name = "rosettafold_model_" + model["model_id"][-1] + ".cif"
            elif model["model_source"] == "IntelliFold":
                output_name = "intellifold_model_" + model["model_id"][-1] + ".cif"
            elif model["model_source"] == "OpenDDE":
                output_name = "opendde_model_" + model["model_id"][-1] + ".cif"
            elif model["model_source"] == "ESMFold2":
                output_name = "esmfold2_model_" + model["model_id"][-1] + ".cif"
            shutil.copy(
                cif_file,
                args.output_dir.joinpath("output_models").joinpath(output_name),
            )
            output_models.append(
                args.output_dir.joinpath("output_models").joinpath(output_name)
            )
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
            .relative_to(args.output_dir.resolve())
            .as_posix(),
            "chain_data": chain_data,
            "ccp4cloud": bool(getattr(args, "ccp4cloud", False)),
        }
        results_json = json.dumps(results_dict)

        if not args.output_dir.joinpath(".feature_viewer").exists():
            shutil.copytree(HTML_DIR, args.output_dir / ".feature_viewer")

        if len(programs_run) > 1:
            programs = (
                "Structure predictions for: "
                + ", ".join(programs_run[:-1])
                + " and "
                + programs_run[-1]
            )
        else:
            programs = "Structure predictions for: " + programs_run[0]

        HTML_OUT = args.output_dir.joinpath("index.html")
        html_out = Path(HTML_OUT).resolve()
        render_template(
            HTML_TEMPLATE,
            html_out,
            abcfold_html_dir=".feature_viewer",
            programs=programs,
            results_json=results_json,
            version=0.1,
        )
        logger.info(f"Output page written to {HTML_OUT}")

        os.chdir(args.output_dir)

        if getattr(args, "ccp4cloud", False):
            logger.info(
                "ccp4cloud mode: local server disabled and model "
                "visualisations column omitted"
            )
            return

        output_open_html_script("open_output.py", port=PORT)

        if args.no_server:
            logger.info("Server disabled")
            logger.info(
                "Run 'python open_output.py' in the output directory to \
view the output pages"
            )
            return

        try:
            # Start the server
            with socketserver.TCPServer(("", PORT), NoCacheHTTPRequestHandler) as httpd:
                logger.info(
                    f"Serving at port {PORT}: http://localhost:{PORT}/index.html"
                )
                logger.info("Press Ctrl+C to stop the server")
                # Open the main HTML page in the default web browser
                webbrowser.open(f"http://localhost:{PORT}/index.html")
                # Keep the server running
                httpd.serve_forever()
        except KeyboardInterrupt:
            logger.info("Server stopped")
            httpd.server_close()
            sys.exit(0)


def main():
    """
    Run AlphaFold3 / Boltz / Chai-1 / OpenFold3 / Protenix / RosettaFold3
    """
    import argparse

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
    default_config_file = Path(__file__).parent.joinpath("data", "config.ini")
    if not config_file.exists():
        shutil.copy(default_config_file, config_file)
    else:
        verify_config_file(config_file, default_config_file)

    config = configparser.ConfigParser()
    config.read(str(config_file))
    for section in config.sections():
        defaults.update(dict(config.items(section)))

    parser = argparse.ArgumentParser(
        description=dedent("Run AlphaFold3 / Boltz / Chai-1 / \
        OpenFold3 / Protenix / RosettaFold3"),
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

    run(
        args,
        config,
        defaults,
        config_file,
    )


if __name__ == "__main__":
    main()

import os
import tempfile

import pytest

from abcfold.intellifold.run_intellifold import (
    generate_intellifold_command, generate_intellifold_test_command,
    run_intellifold)


@pytest.mark.skipif(os.getenv("CI") == "true", reason="Skipping test in CI environment")
def test_run_intellifold(test_data):

    with tempfile.TemporaryDirectory() as temp_dir:
        assert run_intellifold(
            test_data.test_inputA_json,
            temp_dir,
            config=test_data.config_dict,
            save_input=True,
            test=True,
        )


def test_generate_intellifold_command():
    input_json = "/road/to/nowhere.json"
    output_dir = "/road/to/nowhere"
    model_dir = "/road/to/model_v2"

    cmd = generate_intellifold_command(
        input_json=input_json,
        output_dir=output_dir,
        model_dir=model_dir,
        number_of_models=5,
    )

    assert cmd[:3] == ["intellifold", "predict", input_json]
    assert f"--model-dir={model_dir}" in cmd
    assert f"--output-dir={output_dir}" in cmd
    # Engine flags come after the bare "--"
    engine_flags = cmd[cmd.index("--") + 1:]
    assert "--num_diffusion_samples=5" in engine_flags
    assert "--force_output_dir" in engine_flags
    assert "--norun_data_pipeline" in engine_flags
    assert "--resolve_msa_overlaps=false" in engine_flags


def test_generate_intellifold_command_data_pipeline():
    cmd = generate_intellifold_command(
        input_json="/road/to/nowhere.json",
        output_dir="/road/to/nowhere",
        model_dir="/road/to/model_v2",
        run_data_pipeline=True,
    )

    assert "--norun_data_pipeline" not in cmd
    assert "--resolve_msa_overlaps=false" not in cmd


def test_generate_intellifold_test_command():
    assert generate_intellifold_test_command() == ["intellifold", "predict", "--help"]

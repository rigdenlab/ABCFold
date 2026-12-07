import os
import tempfile

import pytest

from abcfold.opendde.run_opendde import (generate_opendde_command,
                                         generate_opendde_test_command,
                                         run_opendde)


@pytest.mark.skipif(os.getenv("CI") == "true", reason="Skipping test in CI environment")
def test_run_opendde(test_data):

    with tempfile.TemporaryDirectory() as temp_dir:
        assert run_opendde(
            test_data.test_inputA_json,
            temp_dir,
            config=test_data.config_dict,
            save_input=True,
            test=True,
        )


def flag_value(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_generate_opendde_command(test_data):
    input_json = "/road/to/nowhere.json"
    output_dir = "/road/to/nowhere"

    cmd = generate_opendde_command(
        input_json=input_json,
        output_dir=output_dir,
        config=test_data.config_dict,
        number_of_models=5,
        seeds=[1, 2],
        use_msa=True,
    )

    assert cmd[:2] == ["opendde", "pred"]
    assert flag_value(cmd, "-i") == input_json
    assert flag_value(cmd, "-o") == output_dir
    assert flag_value(cmd, "-n") == test_data.config_dict["opendde_model"]
    assert flag_value(cmd, "--seeds") == "1,2"
    assert flag_value(cmd, "--sample") == "5"
    assert flag_value(cmd, "--use_msa") == "true"
    assert flag_value(cmd, "--use_template") == "false"
    assert flag_value(cmd, "--use_rna_msa") == "false"


def test_generate_opendde_command_defaults(test_data):
    cmd = generate_opendde_command(
        input_json="/road/to/nowhere.json",
        output_dir="/road/to/nowhere",
        config=test_data.config_dict,
    )

    # Without an MSA the flag must still be passed as false, otherwise OpenDDE
    # starts its own MSA search
    assert flag_value(cmd, "--use_msa") == "false"
    assert flag_value(cmd, "--seeds") == "42"


def test_generate_opendde_test_command():
    assert generate_opendde_test_command() == ["opendde", "pred", "--help"]

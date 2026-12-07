import os
import tempfile
from pathlib import Path

import pytest

from abcfold.esmfold2.run_esmfold2 import (RUNNER, generate_esmfold2_command,
                                           generate_esmfold2_test_command,
                                           run_esmfold2)


@pytest.mark.skipif(os.getenv("CI") == "true", reason="Skipping test in CI environment")
def test_run_esmfold2(test_data):

    with tempfile.TemporaryDirectory() as temp_dir:
        assert run_esmfold2(
            test_data.test_inputA_json,
            temp_dir,
            config=test_data.config_dict,
            save_input=True,
            test=True,
        )


def test_generate_esmfold2_command():
    input_json = "/road/to/nowhere.json"
    output_dir = "/road/to/nowhere"
    options_file = "/road/to/options.json"

    cmd = generate_esmfold2_command(
        input_json=input_json,
        output_dir=output_dir,
        options_file=options_file,
    )

    assert cmd == ["python", str(RUNNER), input_json, output_dir, options_file]
    assert Path(RUNNER).exists()


def test_generate_esmfold2_test_command():
    cmd = generate_esmfold2_test_command()

    assert cmd[:2] == ["python", "-c"]
    assert "from esm.models.esmfold2 import" in cmd[2]

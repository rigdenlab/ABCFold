import sys

import pytest

from abcfold.backend_envs import (MicromambaEnv, NativeEnv, get_backend_env,
                                  get_runtime)


def test_runtime_default(monkeypatch):
    monkeypatch.delenv("ABCFOLD_RUNTIME", raising=False)
    assert get_runtime() == "micromamba"
    assert get_runtime({"runtime": "native"}) == "native"


def test_runtime_env_wins(monkeypatch):
    monkeypatch.setenv("ABCFOLD_RUNTIME", "native")
    assert get_runtime({"runtime": "micromamba"}) == "native"
    assert isinstance(get_backend_env("abcfold-boltz-py311"), NativeEnv)


def test_runtime_unknown(monkeypatch):
    monkeypatch.setenv("ABCFOLD_RUNTIME", "docker")
    with pytest.raises(ValueError):
        get_runtime()


def test_micromamba_selected(monkeypatch):
    monkeypatch.delenv("ABCFOLD_RUNTIME", raising=False)
    monkeypatch.setattr(MicromambaEnv, "_find_micromamba", staticmethod(lambda: "mm"))
    env = get_backend_env("abcfold-boltz-py311", {"runtime": "micromamba"})
    assert type(env) is MicromambaEnv


def test_native_env_never_installs():
    env = NativeEnv("abcfold-boltz-py311")
    assert env.env_exists()
    env.create(python_version="3.11")  # no-op
    assert env.get_installed_version("pytest") is not None
    assert env.get_installed_version("surely-not-a-real-package") is None
    env.ensure_package("pytest")  # present: no error
    with pytest.raises(RuntimeError, match="native"):
        env.ensure_package("surely-not-a-real-package")
    with pytest.raises(RuntimeError, match="native"):
        env.conda_install(["kalign"])


def test_native_env_runs_on_path():
    env = NativeEnv("x")
    out = env.run(["python", "-c", "import sys; print(sys.executable)"],
                  capture_output=True)
    assert out is not None
    assert out.strip() == sys.executable
    assert env.which("python") or env.which("python3")

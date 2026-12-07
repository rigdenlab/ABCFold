import os
import shutil
import subprocess
import sys
from typing import Optional


def _run_command(cmd: list[str],
                 capture_output: bool = False,
                 quiet: bool = False,
                 env: Optional[dict] = None) -> Optional[str]:
    if capture_output or quiet:
        stdout_lines = []
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        ) as proc:
            if proc.stdout is None:
                return None

            for line in proc.stdout:
                if not quiet:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                stdout_lines.append(line)

            _, stderr = proc.communicate()

            if proc.returncode != 0:
                if stderr and not quiet:
                    sys.stderr.write(stderr)
                    sys.stderr.flush()
                raise subprocess.CalledProcessError(
                    proc.returncode,
                    cmd,
                    output="".join(stdout_lines),
                    stderr=stderr
                )

        return "".join(stdout_lines) if capture_output else None

    else:
        # Quiet is False and capture_output is False → just run
        subprocess.check_call(cmd, env=env)
        return None


class MicromambaEnv:
    def __init__(self, env_name: str):
        self.env_name = env_name
        self.micromamba = self._find_micromamba()

    @staticmethod
    def _find_micromamba() -> str:
        for candidate in [
            shutil.which("micromamba"),
            os.path.expanduser("~/micromamba/bin/micromamba"),
            os.path.expanduser("~/.local/bin/micromamba"),
        ]:
            if candidate and os.path.exists(candidate):
                return candidate
        raise RuntimeError(
            "micromamba binary not found. "
            "Ensure micromamba is installed and on PATH."
        )

    def get_installed_version(self, package: str) -> Optional[str]:
        """
        Return installed version of `package` inside the env,
        or None if the package is not installed.
        """
        code = (
            "from importlib.metadata import version, PackageNotFoundError\n"
            "import sys\n"
            f"pkg='{package}'\n"
            "try:\n"
            "    print(version(pkg))\n"
            "except PackageNotFoundError:\n"
            "    sys.exit(1)"
        )

        try:
            out = subprocess.check_output(
                [
                    self.micromamba,
                    "run",
                    "-n", self.env_name,
                    "python",
                    "-c", code,
                ],
                text=True,
            )
            return out.strip()
        except subprocess.CalledProcessError:
            return None

    def ensure_package(self, package: str, version: Optional[str] = None):
        """
        Ensure a package (optionally pinned to a version) is installed.
        """
        installed = self.get_installed_version(package)

        if installed is not None:
            if version is None or installed == version:
                return
            raise RuntimeError(
                f"{package}=={installed} is installed in {self.env_name}, "
                f"but {version} is required"
            )

        spec = f"{package}=={version}" if version else package
        self.pip_install([spec])

    def _run(self, args: list[str]):
        return subprocess.check_call([self.micromamba, *args])

    def which(self, command: str) -> bool:
        """Return True if `command` is on PATH inside the env."""
        try:
            subprocess.check_output(
                [self.micromamba, "run", "-n", self.env_name, "which", command],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return True
        except subprocess.CalledProcessError:
            return False

    def env_exists(self) -> bool:
        out = subprocess.check_output(
            [self.micromamba, "env", "list"],
            text=True,
        )
        return any(
            line.split()[0] == self.env_name
            for line in out.splitlines()
            if line.strip()
        )

    def create(self, *, python_version: str):
        if self.env_exists():
            return
        self._run([
            "create",
            "-y",
            "-n", self.env_name,
            f"python={python_version}",
        ])

    def pip_install(self, packages: list[str]):
        self._run([
            "run",
            "-n", self.env_name,
            "python", "-m", "pip", "install",
            "--break-system-packages",
            *packages,
        ])

    def conda_install(
        self,
        packages: list[str],
        *,
        channels: Optional[list[str]] = None,
    ):
        cmd = [
            "install",
            "-y",
            "-n", self.env_name,
        ]

        if channels:
            for ch in channels:
                cmd.extend(["-c", ch])

        cmd.extend(packages)

        self._run(cmd)

    def run(self,
            command: list[str],
            capture_output: bool = False,
            quiet: bool = False,
            env: Optional[dict] = None) -> Optional[str]:
        cmd = [self.micromamba, "run", "-n", self.env_name, *command]
        return _run_command(cmd, capture_output, quiet, env)

    def remove(self):
        self._run([
            "remove",
            "-n", self.env_name,
            "--all",
            "-y",
        ])


class NativeEnv(MicromambaEnv):
    """
    Run a backend that is already installed on PATH, with no micromamba.

    Use this inside a container that has the backend in its own Python
    (for example an image you built yourself). Nothing is ever installed:
    a missing or wrong package raises an error that names the package.
    """

    def __init__(self, env_name: str):
        self.env_name = env_name
        self.micromamba = ""

    def get_installed_version(self, package: str) -> Optional[str]:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version(package)
        except PackageNotFoundError:
            return None

    def which(self, command: str) -> bool:
        return shutil.which(command) is not None

    def env_exists(self) -> bool:
        return True

    def create(self, *, python_version: str):
        return None

    def pip_install(self, packages: list[str]):
        raise RuntimeError(
            f"ABCFOLD_RUNTIME=native: cannot install {packages} for "
            f"{self.env_name}. Add them to the container image, or use the "
            "micromamba runtime."
        )

    def conda_install(
        self,
        packages: list[str],
        *,
        channels: Optional[list[str]] = None,
    ):
        self.pip_install(packages)

    def ensure_package(self, package: str, version: Optional[str] = None):
        installed = self.get_installed_version(package)
        if installed is None or (version is not None and installed != version):
            self.pip_install([f"{package}=={version}" if version else package])

    def remove(self):
        return None

    def run(self,
            command: list[str],
            capture_output: bool = False,
            quiet: bool = False,
            env: Optional[dict] = None) -> Optional[str]:
        if command and command[0] == "python":
            command = [sys.executable, *command[1:]]
        return _run_command(command, capture_output, quiet, env)


RUNTIMES = ("micromamba", "native")


def get_runtime(config: Optional[dict] = None) -> str:
    """
    Return the backend runtime: the ABCFOLD_RUNTIME environment variable
    first, then 'runtime' in the config file, then 'micromamba'.
    """
    runtime = os.environ.get("ABCFOLD_RUNTIME")
    if not runtime and config:
        runtime = config.get("runtime")
    runtime = (runtime or "micromamba").strip().lower()
    if runtime not in RUNTIMES:
        raise ValueError(
            f"Unknown ABCFold runtime '{runtime}'. Use one of: {', '.join(RUNTIMES)}"
        )
    return runtime


def get_backend_env(env_name: str, config: Optional[dict] = None) -> MicromambaEnv:
    """Return the environment object that runs one backend."""
    if get_runtime(config) == "native":
        return NativeEnv(env_name)
    return MicromambaEnv(env_name)

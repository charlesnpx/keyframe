import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import validate_install


ROOT = Path(__file__).resolve().parents[1]
BASE_REQUIREMENTS = [
    "mlx==0.32.0; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
    "mlx-whisper==0.4.3; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
]
VALID_REQUIREMENTS = [
    *BASE_REQUIREMENTS,
    "uv>=0.8.14; sys_platform == 'linux' and platform_machine == 'x86_64'",
]


def _isolated_import_module(importable_modules=()):
    allowed_paddle = set(importable_modules)

    def _fake_import(name):
        if name in validate_install.FORBIDDEN_PADDLE_MODULES and name not in allowed_paddle:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return object()

    return _fake_import


def _stub_clean_install_metadata(
    monkeypatch,
    requirements=VALID_REQUIREMENTS,
    *,
    versions=None,
    importable_paddle=(),
    system="Linux",
    machine="x86_64",
    supports_mlx=False,
):
    dist_versions = {"keyframe": "0.10.0"} if versions is None else dict(versions)
    monkeypatch.setattr(
        validate_install.importlib_metadata,
        "requires",
        lambda name: requirements if name == "keyframe" else [],
    )
    monkeypatch.setattr(
        validate_install,
        "_distribution_version",
        lambda name: dist_versions.get(name),
    )
    monkeypatch.setattr(validate_install.platform, "system", lambda: system)
    monkeypatch.setattr(validate_install.platform, "machine", lambda: machine)
    monkeypatch.setattr(validate_install, "_is_supported_mlx_runtime", lambda: supports_mlx)
    monkeypatch.setattr(
        validate_install.importlib,
        "import_module",
        _isolated_import_module(importable_paddle),
    )
    monkeypatch.setattr(validate_install.sys, "version_info", (3, 12, 0))


def test_project_metadata_isolates_paddle_and_gates_uv():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    dependencies = project["dependencies"]
    optional_deps = project.get("optional-dependencies", {})

    for requirement in dependencies:
        name = validate_install._requirement_name(requirement)
        assert name not in validate_install.FORBIDDEN_PADDLE_DISTRIBUTIONS, requirement

    assert "paddle" not in optional_deps
    for extra_reqs in optional_deps.values():
        for requirement in extra_reqs:
            name = validate_install._requirement_name(requirement)
            assert name not in validate_install.FORBIDDEN_PADDLE_DISTRIBUTIONS, requirement

    assert any(
        validate_install._requirement_name(requirement) == "uv"
        and "sys_platform == 'linux'" in requirement
        and "platform_machine == 'x86_64'" in requirement
        for requirement in dependencies
    )


def test_validate_install_accepts_uv_gated_metadata_without_paddle(monkeypatch):
    _stub_clean_install_metadata(monkeypatch)

    report = validate_install.validate_install()

    assert report["passed"] is True
    assert report["paddle_isolated"] is True


@pytest.mark.parametrize(
    "forbidden_requirement",
    [
        "paddleocr; sys_platform == 'linux' and platform_machine == 'x86_64'",
        "paddleocr; extra == 'paddle'",
        "paddlepaddle==3.3.1; sys_platform == 'linux' and platform_machine == 'x86_64'",
        "paddlepaddle==3.3.1; sys_platform == 'linux' and platform_machine == 'x86_64' and extra == 'paddle'",
        "paddlepaddle-gpu==3.3.1; sys_platform == 'linux' and platform_machine == 'x86_64'",
    ],
)
def test_validate_install_rejects_paddle_requirements_in_metadata(
    monkeypatch, forbidden_requirement
):
    _stub_clean_install_metadata(
        monkeypatch,
        [*VALID_REQUIREMENTS, forbidden_requirement],
    )

    with pytest.raises(
        validate_install.InstallValidationError,
        match="must not declare Paddle dependencies",
    ):
        validate_install.validate_install()


@pytest.mark.parametrize("dist_name", ("paddlepaddle", "paddlepaddle-gpu", "paddleocr"))
def test_validate_install_rejects_paddle_distribution_in_main_venv(monkeypatch, dist_name):
    _stub_clean_install_metadata(
        monkeypatch,
        versions={"keyframe": "0.10.0", dist_name: "3.3.1"},
    )

    with pytest.raises(
        validate_install.InstallValidationError,
        match="unexpected Paddle distributions",
    ):
        validate_install.validate_install()


@pytest.mark.parametrize("module_name", ("paddle", "paddleocr"))
def test_validate_install_rejects_paddle_importable_in_main_venv(monkeypatch, module_name):
    _stub_clean_install_metadata(
        monkeypatch,
        importable_paddle=(module_name,),
    )

    with pytest.raises(
        validate_install.InstallValidationError,
        match=f"must not allow importing {module_name!r}",
    ):
        validate_install.validate_install()


def test_validate_install_rejects_broken_paddle_module_in_main_venv(monkeypatch):
    _stub_clean_install_metadata(monkeypatch)

    def _nested_missing_dep(name):
        if name == "paddle":
            raise ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")
        if name == "paddleocr":
            raise ModuleNotFoundError("No module named 'paddleocr'", name="paddleocr")
        return object()

    monkeypatch.setattr(validate_install.importlib, "import_module", _nested_missing_dep)

    with pytest.raises(
        validate_install.InstallValidationError,
        match="found 'paddle' in the main venv",
    ):
        validate_install.validate_install()


def test_validate_install_enforces_uv_platform_gate(monkeypatch):
    for uv_reqs, match in (
        ([], "missing the uv dependency"),
        (["uv>=0.8.14"], "unconditional Linux x86_64 platform gate"),
        (
            ["uv>=0.8.14; sys_platform == 'linux' and platform_machine == 'x86_64' and extra == 'paddle'"],
            "unconditional Linux x86_64 platform gate",
        ),
        (
            ["uv>=0.8.14; sys_platform == 'linux' or platform_machine == 'x86_64'"],
            "unconditional Linux x86_64 platform gate",
        ),
    ):
        _stub_clean_install_metadata(
            monkeypatch,
            [*BASE_REQUIREMENTS, *uv_reqs],
        )
        with pytest.raises(validate_install.InstallValidationError, match=match):
            validate_install.validate_install()

    _stub_clean_install_metadata(
        monkeypatch,
        versions={
            "keyframe": "0.10.0",
            "mlx": "0.32.0",
            "mlx-whisper": "0.4.3",
            "uv": "0.8.14",
        },
        system="Darwin",
        machine="arm64",
        supports_mlx=True,
    )
    with pytest.raises(validate_install.InstallValidationError, match="unexpected uv"):
        validate_install.validate_install("darwin-arm64", setup_paddle=True)


def test_validate_install_darwin_arm64_clean_install_skips_paddle_setup(monkeypatch):
    import keyframe.paddle_runtime as paddle_runtime_mod

    _stub_clean_install_metadata(
        monkeypatch,
        versions={
            "keyframe": "0.10.0",
            "mlx": "0.32.0",
            "mlx-whisper": "0.4.3",
        },
        system="Darwin",
        machine="arm64",
        supports_mlx=True,
    )
    monkeypatch.setattr(
        paddle_runtime_mod,
        "ensure_paddle_worker",
        lambda: pytest.fail("ensure_paddle_worker should not run on Darwin arm64"),
    )

    report = validate_install.validate_install("darwin-arm64", setup_paddle=True)

    assert report["passed"] is True
    assert report["supports_mlx"] is True
    assert report["installed_uv"] is None
    assert report["paddle_setup"] is None
    assert report["model_acquisition_attempted"] is False


def test_validate_install_linux_setup_paddle_verifies_isolated_worker_and_post_isolation(
    tmp_path, monkeypatch
):
    import keyframe.paddle_runtime as paddle_runtime_mod
    from keyframe.paddle_runtime import PADDLE_VERSION, PADDLEOCR_VERSION, PaddleWorkerSelection

    fake_uv = tmp_path / "uv"
    fake_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_uv.chmod(0o755)
    worker_py = tmp_path / "paddle-venv" / "bin" / "python"
    worker_py.parent.mkdir(parents=True)
    worker_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    worker_py.chmod(0o755)

    linux_versions = {
        "keyframe": "0.10.0",
        "uv": "0.8.14",
    }
    _stub_clean_install_metadata(
        monkeypatch,
        versions=linux_versions,
        system="Linux",
        machine="x86_64",
    )
    monkeypatch.setattr(
        validate_install,
        "_distribution_version",
        lambda name: linux_versions.get(name),
    )
    monkeypatch.setitem(sys.modules, "uv", SimpleNamespace(find_uv_bin=lambda: str(fake_uv)))

    selection = PaddleWorkerSelection(
        status="cpu",
        distribution="paddlepaddle",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="cpu",
        worker_python=str(worker_py),
        venv_dir=str(tmp_path / "paddle-venv"),
        reason="ok",
    )
    monkeypatch.setattr(
        paddle_runtime_mod,
        "ensure_paddle_worker",
        lambda: selection,
    )

    report = validate_install.validate_install("linux-x86_64", setup_paddle=True)
    assert report["passed"] is True
    assert report["paddle_isolated"] is True
    assert report["paddle_setup"]["worker_python"] == str(worker_py)
    assert report["paddle_setup"]["paddleocr_version"] == PADDLEOCR_VERSION

    # Rejects unexpected paddleocr_version in worker selection.
    bad_ocr_version = PaddleWorkerSelection(
        status="cpu",
        distribution="paddlepaddle",
        version=PADDLE_VERSION,
        paddleocr_version="3.7.0",
        ocr_device="cpu",
        worker_python=str(worker_py),
        venv_dir=str(tmp_path / "paddle-venv"),
        reason="ok",
    )
    monkeypatch.setattr(paddle_runtime_mod, "ensure_paddle_worker", lambda: bad_ocr_version)
    with pytest.raises(
        validate_install.InstallValidationError,
        match="did not produce a usable isolated 3.3.1 / paddleocr 3.8.0 worker",
    ):
        validate_install.validate_install("linux-x86_64", setup_paddle=True)

    # Rejects a Paddle distribution leaking into the main venv after setup.
    def leak_distribution():
        linux_versions["paddlepaddle"] = PADDLE_VERSION
        return selection

    monkeypatch.setattr(paddle_runtime_mod, "ensure_paddle_worker", leak_distribution)
    with pytest.raises(
        validate_install.InstallValidationError,
        match="post-setup main venv contains unexpected Paddle distributions",
    ):
        validate_install.validate_install("linux-x86_64", setup_paddle=True)

    # Rejects paddleocr becoming importable in the main venv after setup.
    linux_versions.pop("paddlepaddle", None)

    def leak_import():
        monkeypatch.setattr(
            validate_install.importlib,
            "import_module",
            _isolated_import_module(("paddleocr",)),
        )
        return selection

    monkeypatch.setattr(paddle_runtime_mod, "ensure_paddle_worker", leak_import)
    with pytest.raises(
        validate_install.InstallValidationError,
        match="post-setup main venv must not allow importing 'paddleocr'",
    ):
        validate_install.validate_install("linux-x86_64", setup_paddle=True)

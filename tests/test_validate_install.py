import tomllib
from pathlib import Path

import pytest

from scripts import validate_install


ROOT = Path(__file__).resolve().parents[1]
BASE_REQUIREMENTS = [
    "mlx==0.32.0; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
    "mlx-whisper==0.4.3; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
    "paddlepaddle==3.3.1; sys_platform == 'linux' and platform_machine == 'x86_64' and extra == 'paddle'",
    "paddleocr; extra == 'paddle'",
]
VALID_REQUIREMENTS = [
    *BASE_REQUIREMENTS,
    "paddleocr; sys_platform == 'linux' and platform_machine == 'x86_64'",
    "uv>=0.8.14; sys_platform == 'linux' and platform_machine == 'x86_64'",
]


def test_project_metadata_defers_engine_selection_but_retains_paddleocr():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    dependencies = project["dependencies"]
    paddle_extra = project["optional-dependencies"]["paddle"]

    assert not any(
        requirement.split(";", 1)[0].strip().startswith("paddlepaddle")
        for requirement in dependencies
    )
    assert any(
        requirement.startswith("paddleocr;")
        and "sys_platform == 'linux'" in requirement
        and "platform_machine == 'x86_64'" in requirement
        for requirement in dependencies
    )
    assert any(
        requirement.split(";", 1)[0].strip().startswith("uv")
        and "sys_platform == 'linux'" in requirement
        and "platform_machine == 'x86_64'" in requirement
        for requirement in dependencies
    )
    assert any(
        requirement.startswith("paddlepaddle==3.3.1;")
        for requirement in paddle_extra
    )


def _stub_clean_install_metadata(monkeypatch, requirements=VALID_REQUIREMENTS):
    monkeypatch.setattr(
        validate_install.importlib_metadata,
        "requires",
        lambda name: requirements if name == "keyframe" else [],
    )
    monkeypatch.setattr(
        validate_install,
        "_distribution_version",
        lambda name: "0.8.1" if name == "keyframe" else None,
    )
    monkeypatch.setattr(validate_install, "_is_supported_mlx_runtime", lambda: False)
    monkeypatch.setattr(validate_install.importlib, "import_module", lambda name: object())
    monkeypatch.setattr(validate_install.sys, "version_info", (3, 13, 0))


def test_validate_install_accepts_gated_paddleocr_and_pinned_cpu_extra(monkeypatch):
    _stub_clean_install_metadata(monkeypatch)

    report = validate_install.validate_install()

    assert report["passed"] is True


def test_validate_install_rejects_paddle_extras_without_default_linux_marker(monkeypatch):
    _stub_clean_install_metadata(monkeypatch, BASE_REQUIREMENTS)

    with pytest.raises(validate_install.InstallValidationError, match="Linux x86_64"):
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
            [
                *BASE_REQUIREMENTS,
                "paddleocr; sys_platform == 'linux' and platform_machine == 'x86_64'",
                *uv_reqs,
            ],
        )
        with pytest.raises(validate_install.InstallValidationError, match=match):
            validate_install.validate_install()

    _stub_clean_install_metadata(monkeypatch)
    monkeypatch.setattr(validate_install.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(validate_install.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(validate_install, "_is_supported_mlx_runtime", lambda: True)
    darwin_versions = {"keyframe": "0.8.1", "mlx": "0.32.0", "mlx-whisper": "0.4.3", "uv": "0.8.14"}
    monkeypatch.setattr(validate_install, "_distribution_version", lambda name: darwin_versions.get(name))
    with pytest.raises(validate_install.InstallValidationError, match="unexpected uv"):
        validate_install.validate_install("darwin-arm64", setup_paddle=True)


def test_validate_install_linux_setup_paddle_verifies_isolated_worker_python(
    tmp_path, monkeypatch
):
    import sys
    from types import SimpleNamespace
    import keyframe.paddle_runtime as paddle_runtime_mod
    from keyframe.paddle_runtime import PADDLE_VERSION, PADDLEOCR_VERSION, PaddleWorkerSelection

    fake_uv = tmp_path / "uv"
    fake_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_uv.chmod(0o755)
    worker_py = tmp_path / "paddle-venv" / "bin" / "python"
    worker_py.parent.mkdir(parents=True)
    worker_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    worker_py.chmod(0o755)

    _stub_clean_install_metadata(monkeypatch)
    monkeypatch.setattr(validate_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(validate_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setitem(sys.modules, "uv", SimpleNamespace(find_uv_bin=lambda: str(fake_uv)))

    linux_versions = {
        "keyframe": "0.8.1",
        "paddleocr": PADDLEOCR_VERSION,
        "uv": "0.8.14",
    }
    monkeypatch.setattr(
        validate_install,
        "_distribution_version",
        lambda name: linux_versions.get(name),
    )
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
    assert report["paddle_setup"]["worker_python"] == str(worker_py)

    # Rejects a Paddle engine leaking into the main venv after setup.
    def leak_paddle():
        linux_versions["paddlepaddle"] = PADDLE_VERSION
        return selection

    monkeypatch.setattr(paddle_runtime_mod, "ensure_paddle_worker", leak_paddle)
    with pytest.raises(validate_install.InstallValidationError, match="leaked a Paddle engine"):
        validate_install.validate_install("linux-x86_64", setup_paddle=True)

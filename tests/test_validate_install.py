import tomllib
from pathlib import Path

import pytest

from scripts import validate_install


ROOT = Path(__file__).resolve().parents[1]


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
        requirement.startswith("paddlepaddle==3.3.1;")
        for requirement in paddle_extra
    )


def _stub_clean_install_metadata(monkeypatch, requirements):
    monkeypatch.setattr(
        validate_install.importlib_metadata,
        "requires",
        lambda name: requirements if name == "keyframe" else [],
    )
    monkeypatch.setattr(
        validate_install,
        "_distribution_version",
        lambda name: "0.7.0" if name == "keyframe" else None,
    )
    monkeypatch.setattr(validate_install, "_is_supported_mlx_runtime", lambda: False)
    monkeypatch.setattr(validate_install.importlib, "import_module", lambda name: object())
    monkeypatch.setattr(validate_install.sys, "version_info", (3, 13, 0))


def test_validate_install_accepts_gated_paddleocr_and_pinned_cpu_extra(monkeypatch):
    _stub_clean_install_metadata(
        monkeypatch,
        [
            "mlx==0.32.0; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
            "mlx-whisper==0.4.3; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
            "paddlepaddle==3.3.1; sys_platform == 'linux' and platform_machine == 'x86_64' and extra == 'paddle'",
            "paddleocr; extra == 'paddle'",
            "paddleocr; sys_platform == 'linux' and platform_machine == 'x86_64'",
        ],
    )

    report = validate_install.validate_install()

    assert report["passed"] is True


def test_validate_install_rejects_paddle_extras_without_default_linux_marker(monkeypatch):
    _stub_clean_install_metadata(
        monkeypatch,
        [
            "mlx==0.32.0; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
            "mlx-whisper==0.4.3; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
            "paddlepaddle==3.3.1; sys_platform == 'linux' and platform_machine == 'x86_64' and extra == 'paddle'",
            "paddleocr; extra == 'paddle'",
        ],
    )

    with pytest.raises(validate_install.InstallValidationError, match="Linux x86_64"):
        validate_install.validate_install()


def test_validate_install_reports_model_acquisition_attempted_only_on_linux_paddle_setup(
    monkeypatch,
):
    from keyframe import paddle_runtime

    valid_requirements = [
        "mlx==0.32.0; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
        "mlx-whisper==0.4.3; sys_platform == 'darwin' and platform_machine == 'arm64' and platform_release >= '23.0.0'",
        "paddlepaddle==3.3.1; sys_platform == 'linux' and platform_machine == 'x86_64' and extra == 'paddle'",
        "paddleocr; extra == 'paddle'",
        "paddleocr; sys_platform == 'linux' and platform_machine == 'x86_64'",
    ]

    # 1. Darwin ARM64 with setup_paddle=True: no Paddle setup, no model acquisition.
    _stub_clean_install_metadata(monkeypatch, valid_requirements)
    monkeypatch.setattr(validate_install.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(validate_install.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(validate_install, "_is_supported_mlx_runtime", lambda: True)
    darwin_versions = {
        "keyframe": "0.7.0",
        "mlx": "0.32.0",
        "mlx-whisper": "0.4.3",
    }
    monkeypatch.setattr(
        validate_install,
        "_distribution_version",
        lambda name: darwin_versions.get(name),
    )
    darwin_report = validate_install.validate_install(
        "darwin-arm64",
        setup_paddle=True,
    )
    assert darwin_report["passed"] is True
    assert darwin_report["paddle_setup"] is None
    assert darwin_report["model_acquisition_attempted"] is False

    # 2. Linux x86_64 with setup_paddle=False: no Paddle setup, no model acquisition.
    _stub_clean_install_metadata(monkeypatch, valid_requirements)
    monkeypatch.setattr(validate_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(validate_install.platform, "machine", lambda: "x86_64")
    linux_versions = {
        "keyframe": "0.7.0",
        "paddleocr": "3.0.0",
    }
    monkeypatch.setattr(
        validate_install,
        "_distribution_version",
        lambda name: linux_versions.get(name),
    )
    linux_no_setup = validate_install.validate_install(
        "linux-x86_64",
        setup_paddle=False,
    )
    assert linux_no_setup["passed"] is True
    assert linux_no_setup["paddle_setup"] is None
    assert linux_no_setup["model_acquisition_attempted"] is False

    # 3. Linux x86_64 with setup_paddle=True: runs Paddle setup/OCR verification.
    def fake_ensure_paddle_runtime():
        linux_versions["paddlepaddle"] = "3.3.1"
        return paddle_runtime.PaddleRuntimeSelection(
            schema_version=1,
            status="cpu",
            distribution="paddlepaddle",
            version="3.3.1",
            ocr_device="cpu",
            cuda_flavor=None,
            reason="verified CPU Paddle",
            changed=True,
            ocr_verified=True,
        )

    monkeypatch.setattr(
        paddle_runtime,
        "ensure_paddle_runtime",
        fake_ensure_paddle_runtime,
    )
    linux_with_setup = validate_install.validate_install(
        "linux-x86_64",
        setup_paddle=True,
    )
    assert linux_with_setup["passed"] is True
    assert linux_with_setup["paddle_setup"]["status"] == "cpu"
    assert linux_with_setup["model_acquisition_attempted"] is True

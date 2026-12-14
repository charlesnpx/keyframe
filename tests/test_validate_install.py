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
        lambda name: "0.7.0" if name == "keyframe" else None,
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
    darwin_versions = {"keyframe": "0.7.0", "mlx": "0.32.0", "mlx-whisper": "0.4.3", "uv": "0.8.14"}
    monkeypatch.setattr(validate_install, "_distribution_version", lambda name: darwin_versions.get(name))
    with pytest.raises(validate_install.InstallValidationError, match="unexpected uv"):
        validate_install.validate_install("darwin-arm64", setup_paddle=True)

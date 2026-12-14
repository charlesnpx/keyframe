import io
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

from keyframe import cli
from keyframe.cli import delegated_result


def test_delegated_result_accepts_tools_target_without_files(tmp_path):
    result = delegated_result("plan", "tools", install_root=str(tmp_path / "stage"))

    assert result["targets"] == {"tools": {"files": []}}


def test_install_skill_script_rejects_unsupported_python_without_writing_targets(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name in ("python3", "python3.11", "python3.12", "python3.13"):
        path = fake_bin / name
        path.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        path.chmod(0o755)

    install_root = tmp_path / "stage"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:/usr/bin:/bin",
    }
    env.pop("PYTHON", None)

    result = subprocess.run(
        ["/bin/bash", "install-skill.sh", "--install-root", str(install_root)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert "requires Python >=3.11,<3.14" in result.stderr
    assert not (install_root / ".claude").exists()
    assert not (install_root / ".codex").exists()


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class _FakeNonTTY(io.StringIO):
    def isatty(self) -> bool:
        return False


def test_install_skills_offers_setup_paddle_on_linux_x86_64(monkeypatch, capsys):
    monkeypatch.setattr(cli, "install_skills", lambda target, install_root=None: ["Claude skill"])
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")

    setup_calls = []
    monkeypatch.setattr(cli, "cmd_setup_paddle", lambda args: setup_calls.append(args) or 0)

    # Interactive TTY answering "y" invokes cmd_setup_paddle with default args.
    prompts = []
    monkeypatch.setattr(cli.sys, "stdin", _FakeTTY())
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "y")
    cli.cmd_install_skills(
        SimpleNamespace(target="all", plan=False, uninstall=False, json=False, install_root=None)
    )
    assert prompts == ["Run `keyframe setup-paddle` now to prepare Linux Paddle OCR? [y/N] "]
    assert len(setup_calls) == 1
    assert setup_calls[0].force is False
    assert setup_calls[0].json is False
    assert setup_calls[0].timeout is None
    capsys.readouterr()

    # Interactive TTY answering "n" skips setup.
    setup_calls.clear()
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    cli.cmd_install_skills(
        SimpleNamespace(target="all", plan=False, uninstall=False, json=False, install_root=None)
    )
    assert setup_calls == []
    capsys.readouterr()

    # Non-TTY prints concise hint without invoking setup.
    monkeypatch.setattr(cli.sys, "stdin", _FakeNonTTY())
    cli.cmd_install_skills(
        SimpleNamespace(target="all", plan=False, uninstall=False, json=False, install_root=None)
    )
    out = capsys.readouterr().out
    assert (
        "Tip: run `keyframe setup-paddle` to prepare the Linux Paddle OCR runtime before your first video job."
        in out
    )
    assert setup_calls == []

    # Non-Linux platforms neither prompt nor print the tip.
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cli.platform, "machine", lambda: "arm64")
    cli.cmd_install_skills(
        SimpleNamespace(target="all", plan=False, uninstall=False, json=False, install_root=None)
    )
    out = capsys.readouterr().out
    assert "setup-paddle" not in out
    assert setup_calls == []


def test_install_skills_delegated_flags_skip_paddle_offer(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cli.sys, "stdin", _FakeNonTTY())

    setup_calls = []
    monkeypatch.setattr(cli, "cmd_setup_paddle", lambda args: setup_calls.append(args) or 0)
    monkeypatch.setattr("builtins.input", lambda _p: (_ for _ in ()).throw(AssertionError("unexpected prompt")))

    stage = str(tmp_path / "stage")
    for args, expect_json in (
        (SimpleNamespace(target="all", plan=False, uninstall=False, json=True, install_root=stage), True),
        (SimpleNamespace(target="all", plan=True, uninstall=False, json=False, install_root=stage), False),
        (SimpleNamespace(target="all", plan=False, uninstall=True, json=False, install_root=stage), False),
        (SimpleNamespace(target="all", plan=False, uninstall=False, json=False, install_root=stage), False),
    ):
        cli.cmd_install_skills(args)
        out = capsys.readouterr().out
        assert "setup-paddle" not in out
        if expect_json:
            payload = json.loads(out)
            assert payload["kind"] == "delegated"
    assert setup_calls == []


def test_install_skills_prints_tip_when_paddle_runtime_is_unimportable(monkeypatch, capsys):
    monkeypatch.setattr(cli, "install_skills", lambda target, install_root=None: ["Claude skill"])
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cli.sys, "stdin", _FakeTTY())

    setup_calls = []
    monkeypatch.setattr(cli, "cmd_setup_paddle", lambda args: setup_calls.append(args) or 0)
    monkeypatch.setattr(
        "builtins.input",
        lambda _p: (_ for _ in ()).throw(AssertionError("unexpected prompt")),
    )

    for finder in (
        lambda _name: None,
        lambda _name: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'keyframe'")),
    ):
        monkeypatch.setattr(cli.importlib.util, "find_spec", finder)
        cli.cmd_install_skills(
            SimpleNamespace(target="all", plan=False, uninstall=False, json=False, install_root=None)
        )
        out = capsys.readouterr().out
        assert (
            "Tip: run `keyframe setup-paddle` now to prepare Linux Paddle OCR "
            "before your first video job."
            in out
        )
    assert setup_calls == []

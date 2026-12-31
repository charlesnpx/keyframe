import io
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from keyframe import cli
from keyframe.cli import delegated_result, install_skills


def _isolated_bin(tmp_path: Path) -> Path:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for tool in ("dirname", "cat"):
        resolved = shutil.which(tool)
        assert resolved is not None, f"expected {tool} on host PATH"
        (fake_bin / tool).symlink_to(resolved)
    return fake_bin


def test_delegated_result_accepts_tools_target_without_files(tmp_path):
    result = delegated_result("plan", "tools", install_root=str(tmp_path / "stage"))

    assert result["targets"] == {"tools": {"files": []}}
    assert install_skills("tools", install_root=str(tmp_path / "stage")) == [
        "Tools target is managed by mise-en-place"
    ]


def test_install_skill_script_accepts_python_314(tmp_path):
    fake_bin = _isolated_bin(tmp_path)
    for name in ("python3.11", "python3.12", "python3.13"):
        path = fake_bin / name
        path.write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
        path.chmod(0o755)

    real_python = shlex.quote(sys.executable)
    fake_py3 = fake_bin / "python3"
    fake_py3.write_text(
        "#!/bin/bash\n"
        'if [[ "${1:-}" == "-" ]]; then\n'
        f"  exec {real_python} -c 'import sys; sys.version_info = (3, 14, 0, \"final\", 0); exec(sys.stdin.read())'\n"
        "fi\n"
        f'exec {real_python} "$@"\n',
        encoding="utf-8",
    )
    fake_py3.chmod(0o755)

    install_root = tmp_path / "stage"
    env = {
        **os.environ,
        "PATH": str(fake_bin),
    }
    env.pop("PYTHON", None)

    result = subprocess.run(
        ["/bin/bash", "install-skill.sh", "--plan", "--target", "all", "--json", "--install-root", str(install_root)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["kind"] == "delegated"
    assert payload["operation"] == "plan"


def test_install_skill_script_falls_back_to_uv_when_python_unavailable(tmp_path):
    fake_bin = _isolated_bin(tmp_path)
    for name in ("python3", "python3.11", "python3.12", "python3.13"):
        path = fake_bin / name
        path.write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
        path.chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    fake_uv.chmod(0o755)

    repo_root = Path(__file__).resolve().parents[1]
    install_root = tmp_path / "stage"
    env = {
        **os.environ,
        "PATH": str(fake_bin),
        "PWD": str(repo_root),
    }
    env.pop("PYTHON", None)

    result = subprocess.run(
        ["/bin/bash", "install-skill.sh", "--plan", "--install-root", str(install_root)],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "run",
        "--no-project",
        "--python",
        "3.12",
        "--python-preference",
        "only-managed",
        str(repo_root / "keyframe" / "cli.py"),
        "install-skills",
        "--plan",
        "--install-root",
        str(install_root),
    ]


def test_install_skill_script_rejects_unsupported_python_without_writing_targets(tmp_path):
    fake_bin = _isolated_bin(tmp_path)
    for name in ("python3", "python3.11", "python3.12", "python3.13"):
        path = fake_bin / name
        path.write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
        path.chmod(0o755)

    install_root = tmp_path / "stage"
    env = {
        **os.environ,
        "PATH": str(fake_bin),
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
    assert "requires Python >=3.11 (or uv on PATH)" in result.stderr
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
        "Tip: run `keyframe setup-paddle` to prepare the isolated Linux Paddle OCR worker before your first video job."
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

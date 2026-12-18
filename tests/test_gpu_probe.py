from __future__ import annotations

import subprocess

import pytest

from keyframe.gpu_probe import (
    MINIMUM_COMPUTE_CAPABILITY,
    PADDLE_CUDA_FLAVORS,
    NvidiaDevice,
    NvidiaProbe,
    cuda_flavor_for_version,
    parse_nvidia_smi_devices,
    probe_nvidia,
)


@pytest.mark.parametrize(
    ("cuda", "expected"),
    [
        ("13.1", "cu130"),
        ("13.0", "cu130"),
        ("12.9", "cu129"),
        ("12.8", "cu126"),
        ("12.6", "cu126"),
        ("12.5", "cu118"),
        ("11.8", "cu118"),
        ("11.7", None),
        ((12, 6), "cu126"),
        ("invalid", None),
        (None, None),
    ],
)
def test_cuda_flavor_for_version(cuda, expected):
    assert MINIMUM_COMPUTE_CAPABILITY == (7, 5)
    assert PADDLE_CUDA_FLAVORS[0] == ((13, 0), "cu130")
    assert cuda_flavor_for_version(cuda) == expected


def test_parse_nvidia_smi_devices_remaps_cuda_visible_devices():
    output = "\n".join(
        (
            "0, GPU-aaa-111, Old Pascal, 6.1, 550.54.14",
            "1, GPU-bbb-222, RTX 4090, 8.9, 550.54.14",
            "2, GPU-ccc-333, RTX 2080 Ti, 7.5, 550.54.14",
            "bad-line",
        )
    )
    devices = parse_nvidia_smi_devices(
        output,
        environ={"CUDA_VISIBLE_DEVICES": "2,GPU-bbb"},
    )
    assert [(d.logical_index, d.physical_id, d.uuid, d.capability, d.driver_version) for d in devices] == [
        (0, "2", "GPU-ccc-333", (7, 5), "550.54.14"),
        (1, "1", "GPU-bbb-222", (8, 9), "550.54.14"),
    ]
    assert NvidiaProbe(devices=devices, cuda_version=(12, 8)).selected_device == devices[1]


def test_probe_nvidia_uses_nvidia_smi_only_with_zero_torch_subprocesses():
    commands: list[tuple[str, ...]] = []

    def runner(command, **_kwargs):
        cmd = tuple(command)
        commands.append(cmd)
        if cmd[0] == "nvidia-smi" and len(cmd) > 1 and cmd[1].startswith("--query-gpu="):
            return subprocess.CompletedProcess(
                cmd,
                0,
                "0, GPU-uuid-0, NVIDIA GeForce RTX 4090, 8.9, 570.124.06\n",
                "",
            )
        if cmd == ("nvidia-smi",):
            return subprocess.CompletedProcess(
                cmd,
                0,
                "| NVIDIA-SMI 570.124.06  Driver Version: 570.124.06  CUDA Version: 12.8 |\n",
                "",
            )
        pytest.fail(f"unexpected subprocess command: {cmd}")

    probe = probe_nvidia(runner=runner, environ={})

    assert probe.rocm is False
    assert probe.cuda_version == (12, 8)
    assert probe.selected_device == NvidiaDevice(
        logical_index=0,
        physical_id="0",
        name="NVIDIA GeForce RTX 4090",
        capability=(8, 9),
        uuid="GPU-uuid-0",
        driver_version="570.124.06",
    )
    assert all(cmd[0] == "nvidia-smi" for cmd in commands)
    assert not any("torch" in " ".join(cmd).lower() for cmd in commands)


def test_probe_nvidia_rejects_compute_capability_below_7_5():
    def runner(command, **_kwargs):
        cmd = tuple(command)
        if len(cmd) > 1 and cmd[1].startswith("--query-gpu="):
            return subprocess.CompletedProcess(
                cmd, 0, "0, GPU-old, GTX 1080 Ti, 6.1, 550.54.14\n", ""
            )
        return subprocess.CompletedProcess(cmd, 0, "CUDA Version: 12.6\n", "")

    probe = probe_nvidia(runner=runner, environ={})

    assert probe.selected_device is None
    assert len(probe.devices) == 1
    assert "7.5" in probe.reason


def test_probe_nvidia_hides_all_devices_and_handles_rocm_env_without_torch():
    def fail_runner(command, **_kwargs):
        pytest.fail(f"must not spawn subprocess when masked: {command}")

    masked = probe_nvidia(runner=fail_runner, environ={"CUDA_VISIBLE_DEVICES": "-1"})
    assert masked.selected_device is None
    assert "hides all" in masked.reason

    commands: list[tuple[str, ...]] = []

    def no_nvidia_runner(command, **_kwargs):
        cmd = tuple(command)
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 127, "", "nvidia-smi: not found")

    rocm = probe_nvidia(
        runner=no_nvidia_runner,
        environ={"ROCR_VISIBLE_DEVICES": "0"},
    )
    assert rocm.rocm is True
    assert rocm.selected_device is None
    assert "ROCm" in rocm.reason
    assert all(cmd[0] == "nvidia-smi" for cmd in commands)

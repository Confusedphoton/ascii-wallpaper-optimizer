from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from ascii_optimizer import runtime


def test_auto_device_uses_gpu_and_reports_rocm(monkeypatch, capsys):
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "get_device_name", lambda _: "Test AMD GPU")
    monkeypatch.setattr(runtime.torch.version, "hip", "7.2")
    assert runtime.select_device() == "cuda"
    assert "Test AMD GPU (ROCm" in capsys.readouterr().out


def test_explicit_gpu_request_does_not_silently_fall_back(monkeypatch):
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: False)
    assert runtime.select_device() == "cpu"
    with pytest.raises(ValueError, match="setup_environment.py"):
        runtime.select_device("cuda")


def test_mps_requires_explicit_opt_in_even_when_available(monkeypatch, capsys):
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runtime.torch.backends.mps, "is_available", lambda: True)
    assert runtime.select_device() == "cpu"
    assert runtime.select_device("mps") == "mps"
    assert "experimental" in capsys.readouterr().out


def test_unavailable_mps_reports_cpu_recovery_without_silent_fallback(monkeypatch):
    monkeypatch.setattr(runtime.torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="--device cpu"):
        runtime.select_device("mps")


@pytest.mark.parametrize("vendors,backend", [({"AMD"}, "rocm7.2"), (set(), "cpu"), ({"NVIDIA"}, "auto")])
def test_setup_selects_backend_without_recreating_existing_venv(tmp_path, monkeypatch, vendors, backend):
    path = Path(__file__).resolve().parents[1] / "scripts/setup_environment.py"
    spec = importlib.util.spec_from_file_location("setup_environment", path)
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    python = tmp_path / "bin/python"
    python.parent.mkdir()
    python.touch()
    monkeypatch.setattr(setup, "VENV", tmp_path)
    monkeypatch.setattr(setup.sys, "platform", "linux")
    monkeypatch.setattr(setup, "detect_gpu_vendors", lambda: vendors)
    monkeypatch.setattr(sys, "argv", [str(path)])
    commands = []
    monkeypatch.setattr(setup.subprocess, "run", lambda command, **_: commands.append(command))
    setup.main()
    assert len(commands) == 2
    assert commands[0][commands[0].index("--torch-backend") + 1] == backend
    assert commands[1][:5] == [str(python), "-m", "ascii_optimizer.launcher", "-m", "ascii_optimizer.runtime"]


@pytest.mark.parametrize("platform,relative_python,expected_backend,use_mps", [
    ("win32", "Scripts/python.exe", "auto", False), ("darwin", "bin/python", None, False),
    ("darwin", "bin/python", None, True),
])
def test_desktop_setup_uses_native_python_and_torch_wheels(tmp_path, monkeypatch, platform, relative_python, expected_backend, use_mps):
    path = Path(__file__).resolve().parents[1] / "scripts/setup_environment.py"
    spec = importlib.util.spec_from_file_location("setup_environment", path)
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    python = tmp_path / relative_python
    python.parent.mkdir()
    python.touch()
    monkeypatch.setattr(setup, "VENV", tmp_path)
    monkeypatch.setattr(setup.sys, "platform", platform)
    monkeypatch.setattr(sys, "argv", [str(path), "--desktop", *(["--use-mps"] if use_mps else [])])
    commands = []
    monkeypatch.setattr(setup.subprocess, "run", lambda command, **_: commands.append(command))
    setup.main()
    install, verify = commands
    assert install[install.index("--python") + 1] == str(python)
    assert install[-2:] == ["-e", ".[desktop]"]
    if expected_backend is None:
        assert "--torch-backend" not in install
        assert verify[-1] == ("mps" if use_mps else "cpu")
    else:
        assert install[install.index("--torch-backend") + 1] == expected_backend
        assert verify[-1] == "auto"

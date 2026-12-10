"""Stage the same QML and shaders used by Plasma for the standalone player."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess


PLAYBACK_FILES = ("AsciiFrame.qml", "AsciiShader.qml", "PlaybackController.qml",
                  "SlideshowPlayer.qml", "FlowLoopPlayer.qml")


def playback_source() -> Path:
    packaged = Path(__file__).parent / "desktop_ui/shared"
    if packaged.is_dir():
        return packaged
    checkout = Path(__file__).resolve().parents[1] / "contents/ui"
    if checkout.is_dir():
        return checkout
    raise RuntimeError("Shared playback resources are missing. Reinstall the desktop package.")


def find_desktop_qsb() -> str:
    # Compile with the installed PySide Qt rather than a potentially newer
    # system Qt: older runtimes cannot necessarily read newer shader bundles.
    import PySide6

    if os.environ.get("QSB"):
        return os.environ["QSB"]
    qt = Path(PySide6.__file__).parent
    for relative in ("qsb.exe", "Qt/libexec/qsb", "Qt/bin/qsb", "qsb"):
        candidate = qt / relative
        if candidate.is_file():
            return str(candidate)
    compiler = shutil.which("pyside6-qsb") or shutil.which("qsb") or shutil.which("qsb6")
    if compiler:
        return compiler
    raise RuntimeError("Qt Shader Tools are missing. Reinstall PySide6 or set QSB to the Qt 6 shader compiler.")


def stage_player(destination: Path) -> Path:
    source = playback_source()
    destination.mkdir(parents=True, exist_ok=True)
    for name in PLAYBACK_FILES:
        shutil.copy2(source / name, destination / name)
    shutil.copy2(Path(__file__).parent / "desktop_ui/Player.qml", destination / "Player.qml")
    shaders = destination / "shaders"
    shaders.mkdir(exist_ok=True)
    compiler = find_desktop_qsb()
    for source_shader in sorted((source / "shaders").iterdir()):
        if source_shader.suffix not in (".vert", ".frag"):
            continue
        shutil.copy2(source_shader, shaders / source_shader.name)
        subprocess.run([compiler, "--glsl", "100 es,120,150", "--hlsl", "50", "--msl", "12",
                        "-o", str(shaders / (source_shader.name + ".qsb")), str(source_shader)],
                       check=True, capture_output=True, text=True)
    return destination / "Player.qml"


def player_is_staged(player: Path) -> bool:
    directory = player.parent
    if not player.is_file() or not all((directory / name).is_file() for name in PLAYBACK_FILES):
        return False
    shaders = directory / "shaders"
    try:
        sources = [path for path in playback_source().joinpath("shaders").iterdir()
                   if path.suffix in (".vert", ".frag")]
    except OSError:
        return False
    return all((shaders / (source.name + ".qsb")).is_file() for source in sources)


def ensure_player(player: Path) -> Path:
    """Re-stage the player if something deleted it while the app was running.

    The player lives in a temporary directory for the life of the process, and
    macOS purges old files from its temp folder after a few days. Without this
    the next view rebuild (display change, wake) fails to load Player.qml.
    """
    if player_is_staged(player):
        return player
    return stage_player(player.parent)

"""Resolve fonts without requiring fontconfig on Windows or macOS."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from functools import lru_cache


def _font_directories() -> list[Path]:
    if sys.platform == "win32":
        return [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
                Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Microsoft/Windows/Fonts"]
    if sys.platform == "darwin":
        return [Path.home() / "Library/Fonts", Path("/Library/Fonts"), Path("/System/Library/Fonts")]
    return [Path.home() / ".local/share/fonts", Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]


def _key(name: str) -> str:
    return "".join(char for char in name.casefold() if char.isalnum())


@lru_cache(maxsize=1)
def _native_fonts() -> dict[str, Path]:
    from PIL import ImageFont

    result = {}
    for directory in _font_directories():
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                continue
            try:
                family, style = ImageFont.truetype(str(path), 12).getname()
            except OSError:
                continue
            result.setdefault(_key(path.stem), path)
            result.setdefault(_key(family + style), path)
            if style.lower() in ("regular", "normal", "book", "roman"):
                result[_key(family)] = path
            else:
                result.setdefault(_key(family), path)
    return result


def resolve_font(name: str) -> Path:
    candidate = Path(name).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if shutil.which("fc-match"):
        result = subprocess.run(["fc-match", "-f", "%{file}", name],
                                check=True, capture_output=True, text=True, timeout=5)
        candidate = Path(result.stdout.strip())
        if candidate.is_file():
            return candidate.resolve()
    fonts = _native_fonts()
    names = [name]
    if _key(name) in ("monospace", "monospaced", "dejavusansmono"):
        names += (["Menlo", "Monaco", "Courier New"] if sys.platform == "darwin"
                  else ["Consolas", "Cascadia Mono", "Courier New", "DejaVu Sans Mono"])
    for family in names:
        if _key(family) in fonts:
            return fonts[_key(family)].resolve()
    raise ValueError(f"Could not find font: {name}. Pass --font with a .ttf, .otf, or .ttc file.")

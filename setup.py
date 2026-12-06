"""Include canonical Plasma playback sources in wheels without source copies."""

from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithPlayback(build_py):
    def run(self):
        super().run()
        source = Path(__file__).parent / "contents/ui"
        destination = Path(self.build_lib) / "ascii_optimizer/desktop_ui/shared"
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("AsciiFrame.qml", "AsciiShader.qml", "PlaybackController.qml",
                     "SlideshowPlayer.qml", "FlowLoopPlayer.qml"):
            copy2(source / name, destination / name)
        shaders = destination / "shaders"
        shaders.mkdir(exist_ok=True)
        for path in (source / "shaders").iterdir():
            if path.suffix in (".vert", ".frag"):
                copy2(path, shaders / path.name)


setup(cmdclass={"build_py": BuildWithPlayback})

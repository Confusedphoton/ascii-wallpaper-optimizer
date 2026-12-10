"""Exercise the standalone path with real serialized assets and Qt playback."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFont
import pytest

from ascii_optimizer import fonts
from ascii_optimizer.desktop import load_manifest, renderer_command


def test_native_font_discovery_without_fontconfig(tmp_path, monkeypatch):
    source = fonts.resolve_font("Monospace")
    # copyfile, not copy2: macOS refuses to copy flags from SIP-protected system fonts.
    shutil.copyfile(source, tmp_path / ("arbitrary-name" + source.suffix))
    family = ImageFont.truetype(str(source), 12).getname()[0]
    monkeypatch.setattr(fonts.shutil, "which", lambda _: None)
    monkeypatch.setattr(fonts, "_font_directories", lambda: [tmp_path])
    fonts._native_fonts.cache_clear()
    try:
        assert ImageFont.truetype(str(fonts.resolve_font(family)), 12).getname()[0] == family
        with pytest.raises(ValueError, match="font file|--font"):
            fonts.resolve_font("A font that is not installed")
    finally:
        fonts._native_fonts.cache_clear()


def test_renderer_options_are_forwarded_without_shell_expansion(tmp_path):
    from ascii_optimizer.cli import make_parser

    arguments = ["--size", "320x240", "--style", "flow", "--flow-animated", "a source #1.png"]
    command = renderer_command(arguments, tmp_path / "output", (1920, 1080), tmp_path)
    parsed = make_parser().parse_args(command[5:])
    assert parsed.size == (320, 240)
    assert parsed.style == "flow" and parsed.flow_animated
    assert parsed.images == [Path("a source #1.png")]
    assert parsed.output == tmp_path / "output"
    with pytest.raises(ValueError, match="manages --output"):
        renderer_command(["--output=somewhere", "input.png"], tmp_path, (8, 8), tmp_path)


@pytest.mark.parametrize("arguments,expected", [(["source.png"], "mps"), (["--device", "cpu", "source.png"], "cpu")])
def test_desktop_mps_default_allows_explicit_cpu_override(tmp_path, arguments, expected):
    from ascii_optimizer.cli import make_parser

    command = renderer_command(arguments, tmp_path / "output", (8, 8), tmp_path, use_mps=True)
    assert make_parser().parse_args(command[5:]).device == expected


@pytest.fixture
def playback_assets(tmp_path):
    from ascii_optimizer.archive import manifest_asset_paths
    from ascii_optimizer.assets import save_atlas, save_metadata
    from ascii_optimizer.cli import _save_grid
    from ascii_optimizer.optimizer import Grid
    from ascii_optimizer.tone import srgb_to_oklab

    def create(kind):
        directory = tmp_path / (kind + " #é%")
        directory.mkdir()
        manifest = {"schema_version": 2, "signature": {}, "generation": kind,
                    "image_count": 2 if kind == "slideshow" else 1, "frame_count": 4,
                    "output_size": [16, 8], "cell_size": [4, 4], "atlas_count": 2, "loops": {}}
        if kind == "flow":
            manifest["loops"] = {"0000": {"path": "loops/0000", "frame_count": 4,
                                            "duration_ms": 240, "loop": True}}
        if kind == "video":
            manifest.update(schema_version=3, video={"path": "video", "frame_count": 4,
                            "duration_ms": 320, "frame_durations_ms": [80, 120, 40, 80]})
        mask = np.array([[0, 0.25, 0.5, 1], [1, 0.5, 0.25, 0],
                         [0.5, 0.25, 0, 0.25], [0, 0.5, 1, 0.5]], dtype=np.float32)
        masks = np.stack((mask, mask[:, ::-1]))
        glyphs = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.uint8)
        save_atlas(masks, directory / "atlas.png")
        save_metadata((16, 8), (4, 4), 2, directory / "metadata.png")
        paths = sorted({str(Path(name).parent) for name in manifest_asset_paths(manifest) if name.endswith("/glyph.png")})
        for index, name in enumerate(paths):
            color = np.full((2, 4, 3), (0.8, 0.1, 0.2) if index % 2 else (0.1, 0.3, 0.9), dtype=np.float32)
            grid = Grid(glyphs, srgb_to_oklab(color), srgb_to_oklab(np.array([0.02, 0.03, 0.05], dtype=np.float32)))
            _save_grid(grid, directory / name, True, masks, (16, 8))
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return directory

    return create


def test_incomplete_render_is_rejected_before_playback(playback_assets):
    directory = playback_assets("static")
    assert load_manifest(directory)["image_count"] == 1
    (directory / "stills/0000/color.png").unlink()
    with pytest.raises(ValueError, match="color.png"):
        load_manifest(directory)


def run_qt_script(tmp_path, code, *arguments, timeout=30):
    pytest.importorskip("PySide6")
    environment = dict(os.environ, XDG_CONFIG_HOME=str(tmp_path / "config"),
                       XDG_CACHE_HOME=str(tmp_path / "cache"), QT_SCALE_FACTOR="1")
    if sys.platform.startswith("linux"):
        environment.update(QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="rhi",
                           QSG_RHI_BACKEND="opengl", EGL_PLATFORM="surfaceless")
    # PySide reports exceptions in timer/signal callbacks through excepthook;
    # make them fail the subprocess instead of quietly continuing playback.
    code = '''
import sys, traceback
from PySide6.QtCore import QCoreApplication
if sys.platform == 'darwin':
    # Without this, Qt activates every test process when it shows a window,
    # pulling focus from whatever the developer is doing on each test.
    from PySide6.QtCore import Qt
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_PluginApplication)
    try:
        import AppKit
        AppKit.NSApplication.sharedApplication().setActivationPolicy_(
            AppKit.NSApplicationActivationPolicyAccessory)
    except ImportError:
        pass
def fail_callback(kind, value, trace):
    traceback.print_exception(kind, value, trace)
    application = QCoreApplication.instance()
    if application is not None:
        application.exit(3)
sys.excepthook = fail_callback
''' + code
    result = subprocess.run([sys.executable, "-c", code, *map(str, arguments)], env=environment,
                            capture_output=True, text=True, timeout=timeout)
    output = result.stdout + result.stderr
    if result.returncode == 77:
        pytest.skip(output.strip())
    # Qt 6.12 reports a missing GL driver as a failed graphics backend rather than a context.
    if any(message in output for message in ("Failed to create OpenGL context",
                                             "Failed to initialize graphics backend")):
        pytest.skip("Qt Quick RHI is unavailable")
    assert result.returncode == 0, output
    assert not any(message in output for message in ("Binding loop detected", "ReferenceError:", "TypeError:")), output


@pytest.mark.parametrize("kind", ["static", "slideshow", "flow", "video"])
def test_standalone_displays_prepared_frames_and_animates(tmp_path, playback_assets, kind):
    directory = playback_assets(kind)
    run_qt_script(tmp_path, r'''
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from ascii_optimizer.desktop import DesktopController, make_parser
from ascii_optimizer.desktop_resources import stage_player
app = QApplication([])
app.setOrganizationName('ASCII Wallpaper Tests')
app.setApplicationName('Playback')
app.setQuitOnLastWindowClosed(False)
args = make_parser().parse_args(['--windowed', '--slide-interval', '0.1', '--transition-duration', '120', sys.argv[1]])
c = DesktopController(app, args, stage_player(Path(sys.argv[2]) / 'player'))
app.aboutToQuit.connect(c.shutdown)
c.start()
if sys.platform == 'win32':
    # Windows enforces a minimum width on captioned windows; frameless ones can be 16x8.
    from PySide6.QtCore import Qt
    c.views[0].setFlags(c.views[0].flags() | Qt.WindowType.FramelessWindowHint)
c.views[0].resize(16, 8)
samples = set()
checks = 0
def sample():
    global checks
    view = c.views[0]
    root = view.rootObject()
    assert not root.property('error'), root.property('error')
    if root.property('ready') and view.isExposed():
        image = view.grabWindow()
        assert not image.isNull()
        samples.add(bytes(image.constBits()))
        if sys.argv[3] == 'static':
            expected = QImage(str(Path(sys.argv[1]) / 'stills/0000/preview.png'))
            # QT_SCALE_FACTOR does not override a native HiDPI ratio (e.g. Retina at 2x).
            scale = image.devicePixelRatio()
            assert (image.width(), image.height()) == (round(16 * scale), round(8 * scale)), \
                (image.width(), image.height(), scale, view.width(), view.height())
            for y in range(8):
                for x in range(16):
                    a, b = image.pixelColor(int(x * scale), int(y * scale)), expected.pixelColor(x, y)
                    assert max(abs(a.red()-b.red()), abs(a.green()-b.green()), abs(a.blue()-b.blue())) <= 3
    checks += 1
    if checks >= 30:
        assert samples, 'No complete frame was displayed'
        if sys.argv[3] != 'static':
            assert len(samples) > 1, 'Playback remained frozen'
        assert 'torch' not in sys.modules, 'The player imported the numerical runtime'
        app.quit()
timer = QTimer()
timer.timeout.connect(sample)
timer.start(40)
QTimer.singleShot(8000, lambda: app.exit(2))
raise SystemExit(app.exec())
''', directory, tmp_path, kind)


def test_desktop_renders_in_child_and_keeps_previous_render_on_failure(tmp_path):
    image = tmp_path / "source #é.png"
    Image.new("RGB", (16, 16), (180, 70, 40)).save(image)
    run_qt_script(tmp_path, r'''
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from ascii_optimizer.desktop import DesktopController, make_parser
from ascii_optimizer.desktop_resources import stage_player
app = QApplication([])
app.setOrganizationName('ASCII Wallpaper Tests')
app.setApplicationName('Renderer')
app.setQuitOnLastWindowClosed(False)
args = make_parser().parse_args(['--windowed', '--render', '--size', '16x16', '--cell', '8x8',
    '--chars', ' .#', '--steps', '1', '--device', 'cpu', sys.argv[1]])
c = DesktopController(app, args, stage_player(Path(sys.argv[2]) / 'player'))
# Starting a render deliberately shows and activates the controls window; the
# test only reads its widgets, and showing it would take focus on every run.
c.show_panel = lambda: None
app.aboutToQuit.connect(c.shutdown)
c.start()
previous = None
def check():
    global previous
    if c.process is not None:
        return
    if not c.views or not c.views[0].rootObject().property('ready'):
        assert not c.status.text().startswith('Render failed'), c.log.toPlainText()
        return
    if previous is None:
        previous = c.directory
        c.start_render(['--not-a-real-render-option', sys.argv[1]])
    else:
        assert c.directory == previous
        assert c.status.text().startswith('Render failed')
        assert 'torch' not in sys.modules
        app.quit()
timer = QTimer()
timer.timeout.connect(check)
timer.start(100)
QTimer.singleShot(20000, lambda: app.exit(2))
raise SystemExit(app.exec())
''', image, tmp_path, timeout=30)


@pytest.mark.skipif(sys.platform not in ("win32", "darwin"), reason="Requires a Windows or macOS desktop")
def test_native_host_places_window_at_desktop_level(tmp_path, playback_assets):
    directory = playback_assets("static")
    run_qt_script(tmp_path, r'''
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from ascii_optimizer.desktop import DesktopController, make_parser
from ascii_optimizer.desktop_resources import stage_player
if sys.platform == 'win32':
    from ascii_optimizer.desktop_hosts import WindowsDesktop
    probe = WindowsDesktop()
    if not probe.api.FindWindowW('Progman', None):
        print('Explorer is not running in this Windows session')
        raise SystemExit(77)
    try:
        probe._wallpaper_worker()
    except RuntimeError as error:
        # Headless sessions (such as CI runners) have Progman but no wallpaper WorkerW.
        print(f'No wallpaper WorkerW in this Windows session: {error}')
        raise SystemExit(77)
app = QApplication([])
app.setOrganizationName('ASCII Wallpaper Tests')
app.setApplicationName('Native Host')
app.setQuitOnLastWindowClosed(False)
args = make_parser().parse_args([sys.argv[1]])
c = DesktopController(app, args, stage_player(Path(sys.argv[2]) / 'player'))
app.aboutToQuit.connect(c.shutdown)
c.start()
view = c.views[0]
if sys.platform == 'win32':
    assert c.host.api.GetParent(int(view.winId())) == c.host.worker
    assert c.host.get_style(int(view.winId()), -16) & 0x40000000
else:
    native = c.host.objc.objc_object(c_void_p=int(view.winId())).window()
    expected = int(c.host.quartz.CGWindowLevelForKey(c.host.quartz.kCGDesktopWindowLevelKey)) + 1
    assert native.level() == expected
    assert native.ignoresMouseEvents()
c.host.refresh(view)
QTimer.singleShot(250, app.quit)
raise SystemExit(app.exec())
''', directory, tmp_path)


def test_player_is_restaged_after_temp_cleanup(tmp_path):
    # macOS purges old files from its temp folder while the app keeps running;
    # the next view rebuild must not fail to find Player.qml.
    pytest.importorskip("PySide6")
    from ascii_optimizer.desktop_resources import ensure_player, player_is_staged, stage_player

    try:
        player = stage_player(tmp_path / "player")
    except RuntimeError as error:
        pytest.skip(str(error))
    assert player_is_staged(player)
    for path in sorted(player.parent.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
    assert (player.parent / "shaders").is_dir() and not player_is_staged(player)

    assert ensure_player(player) == player
    assert player_is_staged(player)

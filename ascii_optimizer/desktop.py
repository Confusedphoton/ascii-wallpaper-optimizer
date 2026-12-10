"""Standalone wallpaper prototype for Windows/macOS, with a portable preview.

No numerical runtime is imported by the UI. Rendering uses the existing CLI
in a cancellable child process; playback uses the exact Plasma QML/shaders.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid

from .archive import manifest_asset_paths
from .desktop_resources import ensure_player, stage_player
from .process_control import process_group_options, terminate_process_tree


def load_manifest(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name in manifest_asset_paths(manifest):
        if not (directory / name).is_file():
            raise ValueError(f"Prepared render is missing {name}")
    return manifest


def renderer_command(arguments: list[str], output: Path, size: tuple[int, int], cache: Path,
                     *, use_mps: bool = False) -> list[str]:
    if not arguments:
        raise ValueError("Select a source or pass renderer arguments after --render.")
    if any(arg.split("=", 1)[0] in ("--output", "--output-format") for arg in arguments):
        raise ValueError("The desktop app manages --output and --output-format. Use the render CLI for exports.")
    # Defaults precede user arguments so all ordinary renderer controls remain
    # available, including explicit size/device/font and transition settings.
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    device = (["--use-mps"] if use_mps and not any(
        arg.split("=", 1)[0] in ("--device", "--use-mps") for arg in arguments) else [])
    return [str(python), "-m", "ascii_optimizer.launcher", "-m", "ascii_optimizer.cli",
            "--size", f"{size[0]}x{size[1]}", "--still-cache", str(cache / "stills"),
            "--output", str(output), "--output-format", "directory", "--progress-json", *device, *arguments]


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Prepared asset directory containing manifest.json")
    parser.add_argument("--windowed", action="store_true", help="Preview in a regular window instead of attaching to the desktop")
    parser.add_argument("--use-mps", action="store_true", help="Default new renders to experimental Apple Metal/MPS solving")
    screens = parser.add_mutually_exclusive_group()
    screens.add_argument("--screen", help="Display name or zero-based index (default: primary display)")
    screens.add_argument("--all-screens", action="store_true", help="Play the same render on every display")
    parser.add_argument("--slide-interval", type=float, default=10, help="Seconds per slideshow still (default: 10)")
    parser.add_argument("--transition-duration", type=int, default=1500, help="Slideshow transition milliseconds (default: 1500)")
    parser.add_argument("--render", nargs=argparse.REMAINDER,
                        help="Render and play; put all existing render CLI arguments after this option, omitting --output")
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    if not math.isfinite(args.slide_interval) or args.slide_interval <= 0 or args.transition_duration < 1:
        parser.error("Playback durations must be finite and positive.")
    if args.directory and args.render is not None:
        parser.error("Choose either a prepared directory or --render.")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        parser.exit(1, "Desktop support requires: python -m pip install -e '.[desktop]'\n")
    if sys.platform == "darwin" and not args.windowed:
        # Become a menu-bar app before Qt finishes launching; Qt activates any
        # regular app launched from a terminal, which would steal focus at login.
        try:
            import AppKit
            AppKit.NSApplication.sharedApplication().setActivationPolicy_(
                AppKit.NSApplicationActivationPolicyAccessory)
        except ImportError:
            pass  # MacDesktop reports the missing desktop extra clearly.
    # Keep Qt's switches separate from renderer switches.
    app = QApplication([sys.argv[0]])
    app.setApplicationName("ASCII Wallpaper")
    app.setOrganizationName("ASCII Wallpaper Optimizer")
    app.setQuitOnLastWindowClosed(False)
    with tempfile.TemporaryDirectory(prefix="ascii-wallpaper-player-") as temporary:
        try:
            player = stage_player(Path(temporary))
            controller = DesktopController(app, args, player)
            app.aboutToQuit.connect(controller.shutdown)
            controller.start()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            parser.exit(1, f"Could not start wallpaper: {error}\n")
        return app.exec()


# Keep --help, packaging, manifest validation, and CLI generation usable in a
# renderer-only environment. Qt is imported only when constructing the UI.
def DesktopController(app, args, player):
    from PySide6.QtCore import QObject, QSettings, QStandardPaths, QTimer, QUrl, Qt, Signal
    from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
    from PySide6.QtQuick import QQuickView
    from PySide6.QtWidgets import (
        QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
        QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMenu,
        QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
        QSystemTrayIcon, QVBoxLayout, QWidget,
    )

    class Controller(QObject):
        render_line = Signal(str)
        render_done = Signal(int)

        def __init__(self):
            super().__init__()
            self.settings = QSettings()
            self.cache = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)) / "desktop"
            self.cache.mkdir(parents=True, exist_ok=True)
            self.views = []
            self.directory = None
            self.manifest = None
            self.process = None
            self.pending_output = None
            self.cancelled = False
            self.closed = False
            self.rebuilding = False
            self.windowed = args.windowed or sys.platform not in ("win32", "darwin")
            self.host = None
            if not self.windowed:
                from .desktop_hosts import desktop_host
                self.host = desktop_host()
            self.render_line.connect(self.receive_line)
            self.render_done.connect(self.finish_render)

            class ControlPanel(QWidget):
                def closeEvent(panel, event):
                    if not QSystemTrayIcon.isSystemTrayAvailable():
                        app.quit()
                    event.accept()

            self.panel = ControlPanel()
            self.panel.setWindowTitle("ASCII Wallpaper")
            self.panel.resize(620, 420)
            layout = QVBoxLayout(self.panel)
            self.status = QLabel("Open a prepared render or render a source to begin.")
            self.status.setWordWrap(True)
            layout.addWidget(self.status)
            buttons = QHBoxLayout()
            self.open_button = QPushButton("Open prepared render…")
            self.open_button.clicked.connect(self.open_render)
            self.render_button = QPushButton("Render source…")
            self.render_button.clicked.connect(self.render_dialog)
            buttons.addWidget(self.open_button)
            buttons.addWidget(self.render_button)
            layout.addLayout(buttons)
            self.progress = QProgressBar()
            self.progress.setRange(0, 1000)
            self.progress.setVisible(False)
            layout.addWidget(self.progress)
            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.document().setMaximumBlockCount(300)
            layout.addWidget(self.log)
            bottom = QHBoxLayout()
            self.cancel_button = QPushButton("Cancel render")
            self.cancel_button.setEnabled(False)
            self.cancel_button.clicked.connect(self.cancel_render)
            bottom.addWidget(self.cancel_button)
            quit_button = QPushButton("Quit wallpaper")
            quit_button.clicked.connect(app.quit)
            bottom.addWidget(quit_button)
            layout.addLayout(bottom)

            pixmap = QPixmap(32, 32)
            pixmap.fill(QColor("#202028"))
            painter = QPainter(pixmap)
            painter.setPen(QColor("#f2d9a0"))
            font = painter.font()
            font.setPixelSize(24)
            painter.setFont(font)
            painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "#")
            painter.end()
            self.tray = QSystemTrayIcon(QIcon(pixmap), self)
            self.tray.setToolTip("ASCII Wallpaper")
            menu = QMenu()
            controls = menu.addAction("Wallpaper controls…")
            controls.triggered.connect(self.show_panel)
            menu.addAction("Open prepared render…", self.open_render)
            menu.addAction("Render source…", self.render_dialog)
            menu.addSeparator()
            self.preview_action = QAction("Preview in a window", menu)
            self.preview_action.setCheckable(True)
            self.preview_action.setChecked(self.windowed)
            self.preview_action.setEnabled(sys.platform in ("win32", "darwin"))
            self.preview_action.triggered.connect(self.set_windowed)
            menu.addAction(self.preview_action)
            self.animate_action = QAction("Animate (restart when enabled)", menu)
            self.animate_action.setCheckable(True)
            self.animate_action.setChecked(True)
            self.animate_action.toggled.connect(self.set_playing)
            menu.addAction(self.animate_action)
            menu.addSeparator()
            menu.addAction("Quit", app.quit)
            self.tray.setContextMenu(menu)
            self.menu = menu
            self.tray.activated.connect(lambda reason: self.show_panel()
                                       if reason == QSystemTrayIcon.ActivationReason.DoubleClick else None)
            if QSystemTrayIcon.isSystemTrayAvailable():
                self.tray.show()
            else:
                self.panel.show()

            self.host_timer = QTimer(self)
            self.host_timer.setInterval(2000)
            self.host_timer.timeout.connect(self.refresh_hosts)
            self.host_timer.start()
            app.screenAdded.connect(lambda _: QTimer.singleShot(0, self.displays_changed))
            app.screenRemoved.connect(lambda _: QTimer.singleShot(0, self.displays_changed))
            self.last_host_error = ""

        def screens(self):
            available = app.screens()
            if args.all_screens:
                return available
            if args.screen is None:
                return [app.primaryScreen()]
            if args.screen.isdecimal() and int(args.screen) < len(available):
                return [available[int(args.screen)]]
            for screen in available:
                if screen.name() == args.screen:
                    return [screen]
            raise ValueError(f"Display {args.screen!r} is unavailable. Displays: "
                             + ", ".join(f"{i}: {screen.name()}" for i, screen in enumerate(available)))

        def start(self):
            self.screens()  # Fail clearly on a mistyped display selection.
            if args.render is not None:
                self.start_render(args.render)
            elif args.directory:
                self.load_directory(args.directory)
            else:
                saved = self.settings.value("lastDirectory", "")
                if saved and Path(saved).is_dir():
                    try:
                        self.load_directory(Path(saved))
                    except (OSError, ValueError) as error:
                        self.status.setText(str(error))
                self.show_panel()

        def show_panel(self):
            if self.host:
                self.host.reveal()
            self.panel.show()
            self.panel.raise_()
            self.panel.activateWindow()

        def open_render(self):
            directory = QFileDialog.getExistingDirectory(self.panel, "Open prepared ASCII render")
            if not directory:
                return
            try:
                self.load_directory(Path(directory))
            except (OSError, ValueError, RuntimeError) as error:
                QMessageBox.warning(self.panel, "Could not open render", str(error))

        def load_directory(self, directory):
            directory = directory.expanduser().resolve()
            manifest = load_manifest(directory)
            self.directory, self.manifest = directory, manifest
            self.rebuild_views()
            self.settings.setValue("lastDirectory", str(directory))
            self.status.setText(f"Playing {directory.name}" + (" in preview mode" if self.windowed else " on the desktop"))

        def rebuild_views(self):
            if self.closed or not self.directory:
                return
            self.rebuilding = True
            for view in self.views:
                view.close()
                view.deleteLater()
            self.views.clear()
            for screen in self.screens():
                view = QQuickView()
                view.setTitle("ASCII Wallpaper Preview" if self.windowed else "ASCII Wallpaper")
                view.setScreen(screen)
                view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
                view.setColor(QColor("black"))
                if self.windowed:
                    size = self.manifest.get("output_size", [960, 540])
                    width = min(960, screen.availableGeometry().width())
                    height = min(round(width * size[1] / size[0]), screen.availableGeometry().height())
                    view.resize(width, height)
                else:
                    view.setFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
                                  | Qt.WindowType.WindowDoesNotAcceptFocus)
                    view.setGeometry(screen.geometry())
                view.setSource(QUrl.fromLocalFile(str(ensure_player(player))))
                if view.status() == QQuickView.Status.Error:
                    errors = "\n".join(error.toString() for error in view.errors())
                    view.deleteLater()
                    raise RuntimeError(errors)
                root = view.rootObject()
                root.setProperty("manifest", self.manifest)
                root.setProperty("generation", str(self.manifest.get("generation") or self.directory))
                root.setProperty("slideInterval", args.slide_interval * 1000)
                root.setProperty("transitionDuration", args.transition_duration)
                root.setProperty("playing", self.animate_action.isChecked())
                root.setProperty("renderDirectory", self.directory.as_posix())
                view.show()
                self.views.append(view)
                if self.host and not self.windowed:
                    self.host.attach(view)
                # A preview close returns to the controls instead of leaving an
                # invisible process with no way to quit when no tray exists.
                view.visibleChanged.connect(lambda visible: self.show_panel()
                    if not visible and not self.closed and not self.rebuilding else None)
            self.rebuilding = False
            if self.host and not self.windowed:
                # Showing a window activates the app; a wallpaper must not keep focus.
                QTimer.singleShot(0, self.yield_focus)

        def yield_focus(self):
            if self.host and not self.windowed and not self.panel.isVisible():
                self.host.yield_focus()

        def displays_changed(self):
            try:
                self.rebuild_views()
            except (ValueError, RuntimeError, OSError) as error:
                self.rebuilding = False
                self.status.setText(str(error))
                self.show_panel()

        def set_windowed(self, enabled):
            try:
                if not enabled and self.host is None:
                    from .desktop_hosts import desktop_host
                    self.host = desktop_host()
                self.windowed = enabled
                self.rebuild_views()
            except (RuntimeError, OSError, ValueError) as error:
                self.windowed = True
                self.preview_action.setChecked(True)
                self.rebuild_views()
                QMessageBox.warning(self.panel, "Desktop attachment failed", str(error))

        def set_playing(self, playing):
            for view in self.views:
                view.rootObject().setProperty("playing", playing)

        def refresh_hosts(self):
            if self.windowed or not self.host:
                return
            try:
                for view in self.views:
                    if view.geometry() != view.screen().geometry():
                        view.setGeometry(view.screen().geometry())
                        self.host.attach(view)
                    self.host.refresh(view)
                self.last_host_error = ""
            except (RuntimeError, OSError) as error:
                message = str(error)
                if message != self.last_host_error:
                    self.log.appendPlainText("Desktop recovery: " + message)
                    self.status.setText("Desktop attachment unavailable; retrying. Preview mode remains available from the tray.")
                    self.last_host_error = message

        def render_dialog(self):
            if self.process:
                self.show_panel()
                return
            sources, _ = QFileDialog.getOpenFileNames(self.panel, "Choose source images, video, or ASCII archive",
                filter="Media (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.mp4 *.mkv *.mov *.webm *.avi *.zip);;All files (*)")
            if not sources:
                return
            dialog = QDialog(self.panel)
            dialog.setWindowTitle("Render wallpaper")
            form = QFormLayout(dialog)
            summary = QLabel("\n".join(Path(path).name for path in sources))
            summary.setWordWrap(True)
            form.addRow("Source", summary)
            mode = QComboBox()
            mode.addItems(["Images / slideshow", "Video", "ASCII archive"])
            suffix = Path(sources[0]).suffix.lower()
            mode.setCurrentIndex(2 if suffix == ".zip" else 1 if suffix in (".mp4", ".mkv", ".mov", ".webm", ".avi") else 0)
            form.addRow("Source type", mode)
            screen = self.screens()[0]
            width, height = round(screen.size().width() * screen.devicePixelRatio()), round(screen.size().height() * screen.devicePixelRatio())
            size = QLineEdit(f"{width}x{height}")
            form.addRow("Render size", size)
            style = QComboBox()
            style.addItems(["Perceptual headroom", "Classic headroom", "Stroke graph", "Flow domains"])
            form.addRow("Render style", style)
            font = QLineEdit("Monospace")
            form.addRow("Font family or file", font)
            detail = QComboBox()
            for label, value in (("Low", 2), ("Medium", 1), ("High", 0), ("Very high", 3), ("Ultra high", 4)):
                detail.addItem(label, value)
            detail.setCurrentIndex(1)
            form.addRow("Detail", detail)
            device = QComboBox()
            for name in ("auto", "cpu", "cuda"):
                device.addItem(name, name)
            if sys.platform == "darwin":
                device.addItem("Apple MPS (experimental)", "mps")
                if args.use_mps:
                    device.setCurrentIndex(device.findData("mps"))
            form.addRow("Solver device", device)
            crop = QComboBox()
            crop.addItems(["fill", "fit"])
            form.addRow("Framing", crop)
            invert = QCheckBox("Dark ink on a light canvas")
            form.addRow(invert)
            flow = QCheckBox("Prepare a looping flow animation")
            flow.setEnabled(False)
            style.currentIndexChanged.connect(lambda index: flow.setEnabled(index == 3))
            form.addRow(flow)
            start = QDoubleSpinBox()
            end = QDoubleSpinBox()
            for control in (start, end):
                control.setRange(0, 86400)
                control.setSuffix(" s")
            end.setSpecialValueText("To end of video")
            form.addRow("Video start", start)
            form.addRow("Video end", end)
            stride = QSpinBox()
            stride.setRange(1, 1000)
            form.addRow("Video frame stride", stride)
            note = QLabel("Video requires ffmpeg and ffprobe on PATH. All renderer controls are also available through --render.")
            note.setWordWrap(True)
            form.addRow(note)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            form.addRow(buttons)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            arguments = ["--input-format", ("images", "video", "archive")[mode.currentIndex()],
                         "--size", size.text(), "--style", ("headroom", "headroom", "stroke", "flow")[style.currentIndex()],
                         "--font", font.text(), "--detail", str(detail.currentData()), "--device", device.currentData(),
                         "--crop", crop.currentText(), "--video-start-ms", str(round(start.value() * 1000)),
                         "--video-end-ms", str(round(end.value() * 1000)), "--frame-stride", str(stride.value())]
            if style.currentIndex() == 1:
                arguments.append("--no-perceptual-loss")
            if style.currentIndex() == 3 and flow.isChecked():
                arguments.append("--flow-animated")
            if invert.isChecked():
                arguments.append("--invert-ink")
            self.start_render([*arguments, *sources])

        def start_render(self, arguments):
            if self.process:
                raise ValueError("A render is already running. Cancel it before starting another.")
            screen = self.screens()[0]
            size = (round(screen.size().width() * screen.devicePixelRatio()),
                    round(screen.size().height() * screen.devicePixelRatio()))
            output = self.cache / "renders" / uuid.uuid4().hex
            command = renderer_command(arguments, output, size, self.cache, use_mps=args.use_mps)
            environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, encoding="utf-8", errors="replace", env=environment,
                                            **process_group_options())
            self.pending_output = output
            self.cancelled = False
            self.progress.setValue(0)
            self.progress.setVisible(True)
            self.cancel_button.setEnabled(True)
            self.render_button.setEnabled(False)
            self.status.setText("Preparing wallpaper…")
            self.show_panel()
            process = self.process

            def read_output():
                try:
                    for line in process.stdout:
                        if self.closed:
                            break
                        self.render_line.emit(line.rstrip())
                finally:
                    process.stdout.close()
                    code = process.wait()
                    if not self.closed:
                        self.render_done.emit(code)

            threading.Thread(target=read_output, name="wallpaper-render-output", daemon=True).start()

        def receive_line(self, line):
            if line.startswith("ASCII_PROGRESS "):
                try:
                    progress = json.loads(line[len("ASCII_PROGRESS "):])
                    self.progress.setValue(round(float(progress["progress"]) * 1000))
                    self.status.setText(str(progress["stage"]))
                    return
                except (ValueError, KeyError, TypeError):
                    pass
            self.log.appendPlainText(line)

        def finish_render(self, code):
            output = self.pending_output
            self.process = None
            self.pending_output = None
            self.progress.setVisible(False)
            self.cancel_button.setEnabled(False)
            self.render_button.setEnabled(True)
            if code == 0 and not self.cancelled:
                try:
                    self.load_directory(output)
                    return
                except (OSError, ValueError, RuntimeError) as error:
                    self.log.appendPlainText(str(error))
            shutil.rmtree(output, ignore_errors=True)
            self.status.setText("Render cancelled." if self.cancelled else "Render failed. See the log for details.")

        def cancel_render(self):
            if self.process:
                self.cancelled = True
                terminate_process_tree(self.process)
                self.cancel_button.setEnabled(False)

        def shutdown(self):
            self.closed = True
            self.host_timer.stop()
            if self.process:
                terminate_process_tree(self.process)
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                if self.pending_output:
                    shutil.rmtree(self.pending_output, ignore_errors=True)
            for view in self.views:
                view.close()
            self.tray.hide()
            self.settings.sync()

    return Controller()


if __name__ == "__main__":
    raise SystemExit(main())

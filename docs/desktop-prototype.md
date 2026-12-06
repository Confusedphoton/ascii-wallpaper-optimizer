# Windows and macOS desktop support (experimental)

Windows and macOS are technically supported, but both platforms remain
experimental and do not carry the same stability guarantees as KDE Plasma.
Native integration, OS updates, and feature parity need further validation.

The standalone app runs the existing renderer in a separate process and plays
its prepared assets with the same Qt Quick player and shaders as the Plasma
plugin. It supports still images, slideshows and their transitions, animated
flow loops, video timelines, and compressed archives. It does not require KDE,
fontconfig, or a separately installed render service.

## Install

Use a checkout of this repository, Python 3.10 or newer, and
[uv](https://docs.astral.sh/uv/getting-started/installation/).

Windows, in PowerShell:

```powershell
py scripts/setup_environment.py --desktop --backend cpu
.\.venv\Scripts\python.exe -m ascii_optimizer.desktop
```

macOS:

```sh
python3 scripts/setup_environment.py --desktop --backend cpu
.venv/bin/python -m ascii_optimizer.desktop
```

CPU solving is the baseline on both platforms. On supported NVIDIA Windows
machines, run setup with `--backend cuda` to install and verify CUDA instead.
macOS uses CPU solving by default, with an explicit experimental MPS opt-in.
Qt handles the GPU used for playback separately from the solver.

For video sources, install `ffmpeg` and `ffprobe` and put them on `PATH` before
launching the app. Prepared video archives can play without these tools.

The optional dependencies can also be installed with `python -m pip install
-e '.[desktop]'` after installing an appropriate PyTorch wheel. The installed
`ascii-wallpaper-desktop` command opens the same app. Wheels include the shared
QML and shader sources; no source checkout is needed when installing a wheel.

## Experimental Apple MPS solving

On a Mac with an available PyTorch Metal/MPS backend, opt in with `--use-mps`.
The setup flag installs the native macOS PyTorch wheel and verifies a small
computation and backpropagation on MPS:

```sh
python3 scripts/setup_environment.py --desktop --use-mps
.venv/bin/ascii-wallpaper-desktop --use-mps
```

Setup verification does not persist a solver preference. Pass `--use-mps` when
launching the desktop app to default new renders to MPS, or choose **Apple MPS
(experimental)** in the macOS render dialog. An explicit renderer `--device`
selection overrides the desktop default. Setup's `--use-mps` requires macOS
and the default `--backend auto`; do not combine it with `--backend cpu`.

For a terminal render:

```sh
.venv/bin/ascii-wallpaper-render --use-mps \
  --size 1280x720 --output "$HOME/Pictures/ascii-rendered" /path/to/image.jpg
```

`--device mps` is equivalent to the renderer's `--use-mps`; choose one of these
options. Neither `--device auto` nor a normal launch opts into MPS. An unavailable
MPS backend produces an error rather than silently changing devices. Existing
prepared assets can play without MPS, regardless of how they were generated.

MPS solving is experimental and has not been validated on this Linux
development host. The solver uses float32 scoring because MPS cannot represent
float64. Flow simulation's complex FFTs stay on CPU; glyph and color solving
use the selected GPU. Other unsupported operations may still fail, and
numerical results and speed may differ from CPU/CUDA/ROCm. The setup check
verifies basic computation, not every render style or animation. Tests exercise
real MPS renders when compatible hardware is available.

If MPS fails, restart the desktop app without `--use-mps`, choose **cpu** in
the render dialog, or rerun the renderer with `--device cpu`. Qt chooses the
GPU for wallpaper playback independently of this flag.

## Use

The initial controls offer **Render source…** and **Open prepared render…**.
The source dialog accepts images, a video, or an `.ascii.zip` archive. Choose
the source type, render size, font, style, detail, framing, and solver device.
Video controls include trimming and frame stride. Flow domains can prepare an
animated loop. Progress and renderer errors appear in the controls window.
Cancel stops the optimizer and its decoder subprocesses. A failed render
leaves the previous completed wallpaper playing.

The tray icon on Windows and menu-bar icon on macOS reopen the controls,
switch to a regular preview window, restart/stop animation, or quit. Quitting
closes the app's wallpaper windows and reveals the existing system wallpaper.
The app remembers the last successfully opened render for the next launch.

Open an existing asset directory directly:

```sh
ascii-wallpaper-desktop /path/to/prepared-render
```

Use `--windowed` to test without desktop attachment. It also works on Linux:

```sh
ascii-wallpaper-desktop --windowed /path/to/prepared-render
```

Choose a display with `--screen 0` or its Qt display name. `--all-screens`
plays the same render on all displays, scaled to each display. Slideshow still
holds and transition duration are controlled by `--slide-interval` (seconds)
and `--transition-duration` (milliseconds). Video timing stays in the manifest.

Every render CLI control is available after **the final option** `--render`.
The desktop app supplies the output directory and defaults to the selected
display's physical size. For example:

```sh
ascii-wallpaper-desktop --windowed --slide-interval 5 --render \
  --size 1280x720 --style flow --flow-animated --device cpu \
  /path/to/image.jpg

ascii-wallpaper-desktop --render \
  --transition-type earth-mover --frames 16 \
  /path/to/first.jpg /path/to/second.jpg

ascii-wallpaper-desktop --render --input-format archive /path/to/clip.ascii.zip
```

PowerShell uses a backtick rather than `\` for line continuation; these commands
can also be entered on one line. Put player options before `--render`, and omit
the renderer's `--output` and `--output-format`. A font file path works on every
platform; `Monospace` resolves to an installed native monospace font.

## Native integration and current limits

Windows reparents the Qt playback window to Explorer's wallpaper `WorkerW`,
below desktop icons. A timer attempts to recover attachment after Explorer
restarts. This is an undocumented Windows shell integration and may differ
between Windows builds; an unavailable WorkerW is reported explicitly.

macOS uses a click-through native window just above the desktop wallpaper
level, below icons, stationary across Spaces. The app uses an accessory
activation policy and provides controls through its menu-bar icon. Spaces,
Mission Control, and fullscreen behavior need validation on target machines.

This is a source-installable prototype. Native attachment cannot be verified
on a Linux host. The test suite exercises actual standalone shader playback,
slideshow/flow/video advancement, child-process rendering, and failure
recovery. Native attachment tests run only on the matching operating system;
Windows sessions without Explorer skip that check. The included GitHub
Actions matrix provides Windows, macOS, and Linux verification when run.

The desktop app does not yet include Plasma's named profiles, schedules,
per-profile source persistence, cache budget controls, login startup, or signed
native installers. App-generated renders and reusable stills live under Qt's
per-user cache location. These can be removed while the app is closed. The
prototype does not automatically prune its render cache.

Render styles, numerical controls, manifests, transitions, and playback remain
shared. Future desktop features should extend this shared path rather than
introduce separate platform implementations.

"""Small local render queue for the Plasma QML wallpaper.

Rendering runs in a separate process, so loading PyTorch and optimizing pixels
never blocks Plasma's UI.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from functools import lru_cache
from urllib.parse import parse_qs, urlparse

from . import __version__
from .defaults import BOOL_OPTIONS, PERCEPTUAL_WEIGHTS, SIGNATURE_OPTION_NAMES, ppd_for_width
from .revision import render_revision
from .settings import CLI_VALUE_OPTION_NAMES, VIDEO_PLAYBACK_OPTIONS, normalize_options, validate_size

PORT = 48741
ADDRESS = "127.0.0.1"
MAX_BODY = 65536
CONSUMER_TTL = 90.0
MAX_RETAINED_JOBS = 256
MAX_PENDING_JOBS = 64
DEFAULT_CACHE_GIB = 10
GIB = 1024 ** 3
OVERRIDE_PATH = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "ascii-wallpaper-optimizer" / "override.json"
PROFILES_PATH = OVERRIDE_PATH.with_name("profiles.json")
override_lock = threading.Lock()
hash_lock = threading.Lock()
file_hashes: dict[tuple, str] = {}


class PendingJobs(queue.Queue):
    """A queue that can remove a consumer's obsolete work before dispatch."""

    def discard(self, token: tuple[str, str]) -> None:
        with self.mutex:
            try:
                self.queue.remove(token)
            except ValueError:
                return  # The worker already took it and will finish its accounting.
            self.unfinished_tasks -= 1
            if self.unfinished_tasks == 0:
                self.all_tasks_done.notify_all()
            self.not_full.notify()


def get_override() -> str:
    with override_lock:
        try:
            value = json.loads(OVERRIDE_PATH.read_text())
            profile = value.get("profile", "auto") if isinstance(value, dict) else "auto"
            return profile if isinstance(profile, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", profile) else "auto"
        except (OSError, ValueError, TypeError):
            return "auto"


def set_override(profile: str) -> str:
    if not isinstance(profile, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", profile):
        raise ValueError("Override must be auto or a profile ID.")
    with override_lock:
        OVERRIDE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = OVERRIDE_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps({"profile": profile}) + "\n")
        temporary.replace(OVERRIDE_PATH)
    return profile


def get_profiles() -> list[dict]:
    with override_lock:
        try:
            return _profile_choices(json.loads(PROFILES_PATH.read_text()))
        except (OSError, ValueError, TypeError):
            return [{"id": "A", "name": "Profile A"}, {"id": "B", "name": "Profile B"}]


def _profile_choices(profiles) -> list[dict]:
    if not isinstance(profiles, list) or not 1 <= len(profiles) <= 1440:
        raise ValueError("Profiles must be a nonempty list of at most 1440 profiles.")
    result = []
    ids = set()
    for profile in profiles:
        if (not isinstance(profile, dict) or not isinstance(profile.get("id"), str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", profile["id"])
                or profile["id"] == "auto" or profile["id"] in ids
                or not isinstance(profile.get("name"), str) or not profile["name"].strip()):
            raise ValueError("Each profile needs a unique ID and a name.")
        ids.add(profile["id"])
        result.append({"id": profile["id"], "name": profile["name"].strip()})
    return result


def set_profiles(profiles) -> list[dict]:
    choices = _profile_choices(profiles)
    with override_lock:
        PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = PROFILES_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(choices) + "\n")
        temporary.replace(PROFILES_PATH)
    return choices


def _screen_size(name: str, fallback: list[int]) -> tuple[int, int]:
    """Get the active physical mode; Plasma's QML sizes are logical pixels."""
    # The user service can start before Plasma imports its display environment.
    # In that state kscreen-doctor's Qt initialization crashes and dumps core;
    # QML already sends physical dimensions as its validated size hint.
    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        return int(fallback[0]), int(fallback[1])
    try:
        result = subprocess.run(["kscreen-doctor", "-j"], capture_output=True,
                                text=True, check=True, timeout=3)
        outputs = json.loads(result.stdout)["outputs"]
        enabled = [output for output in outputs if output.get("enabled")]
        for output in enabled:
            if output.get("name") == name or (not name and len(enabled) == 1):
                mode = next(mode for mode in output["modes"]
                            if mode["id"] == output["currentModeId"])
                size = mode["size"]
                return int(size["width"]), int(size["height"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration, TypeError):
        pass
    return int(fallback[0]), int(fallback[1])


def _source_paths(raw: dict) -> tuple[str, list[str]]:
    input_format = raw.get("input_format", "images")
    if input_format not in ("images", "video", "archive"):
        raise ValueError("Unknown input format")
    selected = raw.get("images")
    if not isinstance(selected, list) or not 1 <= len(selected) <= 50 or any(not isinstance(path, str) for path in selected):
        raise ValueError("Select at least one readable source file (at most 50).")
    images = [str(Path(path).expanduser().resolve()) for path in selected]
    if any(not Path(path).is_file() for path in images):
        raise ValueError("Select readable source files.")
    if input_format in ("video", "archive") and len(images) != 1:
        raise ValueError(f"Select exactly one {input_format} file.")
    return input_format, images


@lru_cache(maxsize=32)
def _video_source_info(path: Path, fingerprint: tuple[int, ...]) -> dict:
    from .video import inspect_video

    return inspect_video(path)


def _inspect_sources(raw: dict) -> dict:
    input_format, images = _source_paths(raw)
    if input_format == "archive":
        from .archive import read_archive_manifest

        manifest = read_archive_manifest(Path(images[0]))
        return {"video": bool(manifest.get("video")), "image_count": manifest["image_count"]}
    if input_format == "video":
        path = Path(images[0])
        stat = path.stat()
        return _video_source_info(path, (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    from PIL import Image

    for source in images:
        try:
            with Image.open(source) as image:
                image.verify()
        except OSError as error:
            raise ValueError(f"Could not read image {Path(source).name}.") from error
    return {}


def _validated_request(raw: dict) -> dict:
    input_format, images = _source_paths(raw)
    if input_format == "archive":
        from .archive import read_archive_manifest
        read_archive_manifest(Path(images[0]))
        return {"input_format": "archive", "images": images,
                "image_hashes": [_file_hash(Path(images[0]))]}
    options = normalize_options(raw)
    hint = validate_size(raw.get("size", [1920, 1080]), 16384)
    size = validate_size(_screen_size(str(raw.get("screen", "")), list(hint)), 16384)
    font = Path(options["font"]).expanduser()
    if not font.is_file():
        result = subprocess.run(["fc-match", "-f", "%{file}", options["font"]],
                                check=True, capture_output=True, text=True, timeout=3)
        font = Path(result.stdout.strip())
    if not font.is_file():
        raise ValueError("Could not find the selected font")
    names = SIGNATURE_OPTION_NAMES + (("video_preview_ms",) if input_format == "video" else ())
    return dict({name: options[name] for name in names},
                atlas_type="sdf",
                glyph_search="stroke_graph" if options["style"] == "stroke" else "all",
                output_stage=("stroke_graph" if options["style"] == "stroke" else
                              "adam_terminal" if options["perceptual_loss"] else "postprocessed"),
                perceptual_weights=PERCEPTUAL_WEIGHTS if options["perceptual_loss"] else {},
                viewing_ppd=ppd_for_width(size[0]) if options["perceptual_loss"] else None,
                version=__version__, render_revision=render_revision(), images=images,
                image_hashes=[_file_hash(Path(path)) for path in images],
                font=str(font.resolve()), font_hash=_file_hash(font), size=list(size))


def _file_hash(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    with hash_lock:
        cached = file_hashes.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    with hash_lock:
        if len(file_hashes) >= 512:
            file_hashes.clear()
        file_hashes[key] = value
    return value


def _disk_bytes(path: Path) -> int:
    try:
        if path.is_dir():
            return sum(file.stat().st_blocks * 512 for file in path.rglob("*") if file.is_file())
        return path.stat().st_blocks * 512
    except FileNotFoundError:
        # A worker may rename an entry while the cache size is being sampled.
        return 0


class RenderQueue:
    def __init__(self, cache: Path | None = None, *, start_worker: bool = True) -> None:
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.pending: PendingJobs = PendingJobs(maxsize=MAX_PENDING_JOBS)
        self.consumers: dict[str, tuple[str, float]] = {}
        self.displayed: dict[str, str] = {}
        self.cache = cache or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ascii-wallpaper-optimizer"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.maximum_cached_renders = 20
        self.cache_gib = DEFAULT_CACHE_GIB
        self.generation_sizes: dict[Path, int] = {}
        self.clear_stills_pending = False
        self.active_video_sources: list[Path] = []
        self.worker_process: subprocess.Popen | None = None
        try:
            config = json.loads((self.cache / "settings.json").read_text())
            maximum = config["maximum"]
            gib = config.get("gib", DEFAULT_CACHE_GIB)
            if type(gib) is int and 1 <= gib <= 1000:
                self.cache_gib = gib
            if isinstance(maximum, int) and not isinstance(maximum, bool) and 1 <= maximum <= 1000:
                self.maximum_cached_renders = maximum
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self._prune_cache()
        if start_worker:
            threading.Thread(target=self._worker, name="ascii-render-queue", daemon=True).start()

    def _detach(self, client: str, *, release_display: bool = True) -> None:
        if release_display:
            self.displayed.pop(client, None)
        old = self.consumers.pop(client, None)
        job = self.jobs.get(old[0]) if old else None
        if not job:
            return
        job["clients"].discard(client)
        if not job["clients"] and not job.get("unmanaged") and job["state"] in ("queued", "running"):
            self.pending.discard((job["id"], job["generation"]))
            job.update(state="superseded", stage="Replaced by newer settings")
            process = job.get("process")
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    def _expire(self) -> None:
        now = time.monotonic()
        for client, (_, seen) in list(self.consumers.items()):
            if now - seen > CONSUMER_TTL:
                self._detach(client)
        if len(self.jobs) > MAX_RETAINED_JOBS:
            for key, job in list(self.jobs.items()):
                if not job["clients"] and job["state"] not in ("queued", "running"):
                    del self.jobs[key]
                    if len(self.jobs) <= MAX_RETAINED_JOBS:
                        break

    def _manifest(self, directory: Path, settings: dict) -> dict | None:
        try:
            manifest = json.loads((directory / "manifest.json").read_text())
            signature = manifest["signature"]
            if (not isinstance(signature, dict) or any(signature.get(name) != value for name, value in settings.items())):
                return None
            if settings.get("input_format") in ("video", "archive"):
                from .archive import manifest_asset_paths
                if settings["input_format"] == "video" and manifest.get("schema_version") != 3:
                    return None
                return manifest if all((directory / path).is_file()
                                       for path in manifest_asset_paths(manifest)) else None
            count, frames = len(settings["images"]), settings["frames"]
            expected = [directory / "atlas.png", directory / "metadata.png"]
            expected.extend(directory / "stills" / f"{index:04d}" / f"{kind}.png"
                            for index in range(count) for kind in ("glyph", "color", "background", "preview"))
            if count > 1:
                expected.extend(directory / "transitions" / f"{index:04d}-{(index + 1) % count:04d}" /
                                f"{frame:04d}" / f"{kind}.png" for index in range(count)
                                for frame in range(frames) for kind in ("glyph", "color", "background"))
            if settings.get("flow_animated"):
                if manifest.get("schema_version") != 2:
                    return None
                loop_count = settings["flow_loop_seconds"] * settings["flow_fps"]
                for index in range(count):
                    info = manifest["loops"][f"{index:04d}"]
                    if (info["frame_count"] != loop_count or info["path"] != f"loops/{index:04d}"
                            or info["duration_ms"] != settings["flow_loop_seconds"] * 1000):
                        return None
                    expected.extend(directory / info["path"] / f"{frame:04d}" / f"{kind}.png"
                                    for frame in range(loop_count) for kind in ("glyph", "color", "background"))
            return manifest if all(path.is_file() for path in expected) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _cached_job(self, key: str, settings: dict | None = None) -> dict | None:
        try:
            if not re.fullmatch(r"[a-f0-9]{24}", key):
                return None
            saved = json.loads((self.cache / "variants" / key / "current.json").read_text())
            directory = Path(saved["directory"])
            if settings is None:
                # Read-only reconnection to a saved generation uses its own
                # signature, even when renderer source or input files changed.
                settings = json.loads((directory / "manifest.json").read_text())["signature"]
            manifest = self._manifest(directory, settings)
            if manifest is None:
                return None
            return dict(id=key, state="ready", progress=1.0, stage="Ready", error="",
                        settings=settings, directory=str(directory), generation=str(manifest["generation"]),
                        manifest=manifest, force=False, clients=set())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def submit(self, raw: dict) -> dict:
        settings = _validated_request(raw)
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:24]
        client = raw.get("client_id", "")
        if not isinstance(client, str) or (client and not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", client)):
            raise ValueError("Invalid client ID")
        if "force" in raw and not isinstance(raw["force"], bool):
            raise ValueError("force must be a boolean")
        with self.lock:
            self._expire()
            if client and self.consumers.get(client, (None,))[0] != key:
                self._detach(client, release_display=False)
            old = self.jobs.get(key)
            if not old and not raw.get("force"):
                old = self._cached_job(key, settings)
            if old and (old["state"] in ("queued", "running") or (old["state"] == "ready" and not raw.get("force"))):
                if old["state"] != "ready" or self._manifest(Path(old["directory"]), settings):
                    self.jobs[key] = old
                    self._attach(old, client)
                    return self._public(old)
            generation = uuid.uuid4().hex
            if self.pending.full():
                raise queue.Full("Render queue is full; retry after an existing render finishes")
            job = {"id": key, "state": "queued", "progress": 0.0,
                   "stage": "Waiting for renderer", "error": "", "settings": settings,
                   "directory": str(self.cache / "variants" / key / generation),
                   "generation": generation, "force": bool(raw.get("force")),
                   "clients": set(old["clients"]) if old else set()}
            self.jobs[key] = job
            self._attach(job, client)
            self._prune_cache()
            self.pending.put((key, generation))
            return self._public(job)

    def cancel(self, key: str, client: str, generation: str) -> dict:
        with self.lock:
            job = self.jobs.get(key)
            if (not job or job["generation"] != generation or client not in job["clients"]
                    or job["state"] not in ("queued", "running")):
                return {"cancelled": False}
            displayed = self.displayed.get(client)
            self._detach(client)
            if displayed:
                old_key = Path(displayed).parent.name
                old = self.jobs.get(old_key)
                if old_key == key and job["state"] == "superseded":
                    old = self._cached_job(key)
                    if old:
                        self.jobs[key] = old
                if old and old["state"] == "ready":
                    self._attach(old, client)
                    self.displayed[client] = displayed
            return {"cancelled": True}

    def _attach(self, job: dict, client: str) -> None:
        if client:
            job["clients"].add(client)
            if job["state"] == "ready":
                self.displayed.setdefault(client, job["directory"])
            self.consumers[client] = (job["id"], time.monotonic())
        else:
            job["unmanaged"] = True

    def status(self, key: str, client: str = "", generation: str = "") -> dict | None:
        with self.lock:
            if client and self.consumers.get(client, (None,))[0] == key:
                self.consumers[client] = (key, time.monotonic())
            self._expire()
            job = self.jobs.get(key)
            if job is None:
                job = self._cached_job(key)
                if job is not None:
                    self.jobs[key] = job
            if job is not None and client and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", client):
                if self.consumers.get(client, (None,))[0] != key:
                    self._detach(client, release_display=False)
                self._attach(job, client)
                if re.fullmatch(r"[a-f0-9]{32}", generation):
                    displayed = Path(job["directory"]).parent / generation
                    if displayed.is_dir():
                        previous = self.displayed.get(client)
                        self.displayed[client] = str(displayed)
                        if previous != str(displayed):
                            self._prune_cache()
            return self._public(job, generation) if job else None

    @staticmethod
    def _public(job: dict, generation: str = "") -> dict:
        result = {name: job[name] for name in ("id", "state", "progress", "stage", "error", "directory", "generation", "settings")}
        manifest = job.get("manifest", {})
        result.update(image_count=manifest.get("image_count", len(job["settings"]["images"])),
                      frame_count=manifest.get("frame_count", job["settings"].get("frames", 16)))
        if job["state"] == "ready" and generation != job["generation"]:
            result["manifest"] = job["manifest"]
        return result

    def _publish(self, job: dict) -> None:
        directory = Path(job["directory"])
        manifest = self._manifest(directory, job["settings"])
        if manifest is None or manifest.get("generation") != job["generation"]:
            raise RuntimeError("Renderer did not publish a complete matching asset generation")
        reference = directory.parent / "current.json"
        temporary = reference.with_name(f"current-{job['generation']}.tmp")
        temporary.write_text(json.dumps({"directory": str(directory), "generation": job["generation"]}) + "\n")
        temporary.replace(reference)
        job.update(state="ready", progress=1.0, stage="Ready", manifest=manifest)
        self._prune_cache()

    def _cache_entries(self):
        generations = self._generations()
        reusable = [entry for name in ("stills", "loops", "timelines")
                    for entry in (self.cache / name).glob("*")]
        return generations, reusable

    def _generation_bytes(self, path: Path) -> int:
        if path in self.generation_sizes:
            return self.generation_sizes[path]
        size = _disk_bytes(path)
        if (path / "manifest.json").is_file():
            self.generation_sizes[path] = size
        return size

    def cache_status(self) -> dict:
        generations, reusable = self._cache_entries()
        return {"maximum": self.maximum_cached_renders, "count": len(generations),
                "gib": self.cache_gib,
                "bytes": sum(map(self._generation_bytes, generations)) + sum(map(_disk_bytes, reusable))}

    def configure_cache(self, maximum, gib=None) -> dict:
        if not isinstance(maximum, int) or isinstance(maximum, bool) or not 1 <= maximum <= 1000:
            raise ValueError("Maximum cached renders must be an integer from 1 to 1000.")
        if gib is not None and (type(gib) is not int or not 1 <= gib <= 1000):
            raise ValueError("Cache disk limit must be an integer from 1 to 1000 GiB.")
        with self.lock:
            self.maximum_cached_renders = maximum
            if gib is not None:
                self.cache_gib = gib
            temporary = self.cache / "settings.tmp"
            temporary.write_text(json.dumps({"maximum": maximum, "gib": self.cache_gib}) + "\n")
            temporary.replace(self.cache / "settings.json")
            self._expire()
            self._prune_cache()
            return self.cache_status()

    def clear_cache(self) -> dict:
        with self.lock:
            self._expire()
            self.clear_stills_pending = True
            self._prune_cache(clear=True)
            return self.cache_status()

    def _generations(self) -> list[Path]:
        return [directory for directory in (self.cache / "variants").glob("*/*")
                if directory.is_dir() and re.fullmatch(r"[a-f0-9]{24}", directory.parent.name)
                and re.fullmatch(r"[a-f0-9]{32}", directory.name)]

    def _remove_generation(self, directory: Path) -> None:
        self.generation_sizes.pop(directory, None)
        reference = directory.parent / "current.json"
        try:
            if json.loads(reference.read_text()).get("directory") == str(directory):
                reference.unlink()
        except (OSError, ValueError, AttributeError):
            pass
        shutil.rmtree(directory)
        for key, job in list(self.jobs.items()):
            if job["directory"] == str(directory):
                del self.jobs[key]
        if not any(directory.parent.iterdir()):
            directory.parent.rmdir()

    def _prune_cache(self, *, clear: bool = False) -> None:
        # Consumers report the generation actually on screen, which can differ
        # from the replacement currently being rendered under the same job ID.
        protected = {Path(job["directory"]) for job in self.jobs.values()
                     if job["clients"] or job["state"] in ("queued", "running")}
        protected.update(Path(directory) for directory in self.displayed.values())
        protected.update(self.active_video_sources)
        generations, _ = self._cache_entries()
        generations.sort(key=lambda directory: directory.stat().st_mtime)
        excess = len(generations) if clear else max(0, len(generations) - self.maximum_cached_renders)
        for directory in generations:
            if excess <= 0:
                break
            if directory in protected:
                continue
            self._remove_generation(directory)
            excess -= 1
        # The CLI writes reusable stills while it runs. Defer their cleanup
        # until no worker is using them, rather than deleting an open cache.
        if ((self.worker_process is not None and self.worker_process.poll() is None)
                or any(job["state"] == "running" for job in self.jobs.values())):
            return
        for stills in (self.cache / "stills", self.cache / "loops"):
            if self.clear_stills_pending:
                shutil.rmtree(stills, ignore_errors=True)
            elif stills.exists():
                entries = sorted((entry for entry in stills.iterdir() if entry.is_dir()),
                                 key=lambda entry: entry.stat().st_mtime, reverse=True)
                for entry in entries[self.maximum_cached_renders:]:
                    shutil.rmtree(entry)
                for entry in entries[:self.maximum_cached_renders]:
                    try:
                        current = json.loads((entry / "cache.json").read_text())["generation"]
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
                    for generation in entry.iterdir():
                        if generation.is_dir() and re.fullmatch(r"[a-f0-9]{32}", generation.name) and generation.name != current:
                            shutil.rmtree(generation)
        timeline_dir = self.cache / "timelines"
        if self.clear_stills_pending:
            shutil.rmtree(timeline_dir, ignore_errors=True)
        elif timeline_dir.exists():
            entries = sorted(timeline_dir.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
            for entry in entries[self.maximum_cached_renders:]:
                entry.unlink()
        self.clear_stills_pending = False

        generations, reusable = self._cache_entries()
        sizes = {path: self._generation_bytes(path) for path in generations}
        sizes.update({path: _disk_bytes(path) for path in reusable})
        excess_bytes = sum(sizes.values()) - self.cache_gib * GIB
        if excess_bytes <= 0:
            return
        for path in sorted(sizes, key=lambda entry: entry.stat().st_mtime):
            if path in protected:
                continue
            if path in generations:
                self._remove_generation(path)
            elif path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            excess_bytes -= sizes[path]
            if excess_bytes <= 0:
                break

    def _reusable_videos(self, settings: dict) -> list[Path]:
        expected = {name: value for name, value in settings.items()
                    if name not in VIDEO_PLAYBACK_OPTIONS and name != "images"}
        directories = []
        for reference in (self.cache / "variants").glob("*/current.json"):
            try:
                directory = Path(json.loads(reference.read_text())["directory"])
                if directory.parent != reference.parent:
                    continue
                with (directory / "manifest.json").open() as stream:
                    manifest = json.load(stream)
                if manifest.get("schema_version") == 3 and all(
                        manifest["signature"].get(name) == value for name, value in expected.items()):
                    directories.append(((directory / "manifest.json").stat().st_mtime_ns, directory))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        return [directory for _, directory in sorted(directories, reverse=True)]

    def _worker(self) -> None:
        while True:
            key, generation = self.pending.get()
            job = None
            try:
                with self.lock:
                    self._expire()
                    candidate = self.jobs.get(key)
                    if not candidate or candidate["generation"] != generation or candidate["state"] == "superseded":
                        continue
                    job = candidate
                    job.update(state="running", stage="Starting optimizer")
                    if job["settings"].get("input_format") == "video" and not job["force"]:
                        self.active_video_sources = self._reusable_videos(job["settings"])
                        job["reuse_video_from"] = self.active_video_sources
                command = self._command(job)
                recent_lines: list[str] = []
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, bufsize=1, start_new_session=True) as process:
                    with self.lock:
                        self.worker_process = job["process"] = process
                        if job["state"] == "superseded":
                            try:
                                os.killpg(process.pid, signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                    assert process.stdout is not None
                    for line in process.stdout:
                        line = line.strip()
                        if line.startswith("ASCII_PROGRESS "):
                            update = json.loads(line[len("ASCII_PROGRESS "):])
                            with self.lock:
                                if job["state"] != "superseded":
                                    job["progress"] = float(update["progress"])
                                    job["stage"] = str(update["stage"])
                        elif line:
                            print(line, flush=True)
                            recent_lines.append(line)
                            recent_lines = recent_lines[-12:]
                    code = process.wait()
                if code:
                    raise RuntimeError("\n".join(recent_lines[-6:]) or f"Renderer exited with code {code}.")
                with self.lock:
                    if job["state"] != "superseded":
                        self._publish(job)
            except Exception as error:
                with self.lock:
                    if job is not None and job["state"] != "superseded":
                        job.update(state="error", stage="Render failed", error=str(error))
                        traceback.print_exc()
            finally:
                with self.lock:
                    if job is not None:
                        job.pop("process", None)
                        job.pop("reuse_video_from", None)
                        if job["state"] in ("error", "superseded"):
                            directory = Path(job["directory"])
                            shutil.rmtree(directory, ignore_errors=True)
                            for stage in directory.parent.glob(f".ascii-video-{generation}-*"):
                                shutil.rmtree(stage, ignore_errors=True)
                    self.worker_process = None
                    self.active_video_sources = []
                    self._prune_cache()
                self.pending.task_done()

    def _command(self, job: dict) -> list[str]:
        settings = job["settings"]
        if settings.get("input_format") == "archive":
            return [sys.executable, "-m", "ascii_optimizer.launcher", "-m", "ascii_optimizer.cli",
                    "--input-format", "archive", "--output", job["directory"],
                    "--generation", job["generation"], "--progress-json", *settings["images"]]
        command = [sys.executable, "-m", "ascii_optimizer.launcher", "-m", "ascii_optimizer.cli", "--output", job["directory"],
                   "--generation", job["generation"], "--still-cache", str(self.cache / "stills"),
                   "--size", f"{settings['size'][0]}x{settings['size'][1]}", "--progress-json"]
        for name in ("font", *CLI_VALUE_OPTION_NAMES):
            command.extend(("--" + name.replace("_", "-"), str(settings[name])))
        if not settings["perceptual_loss"]:
            command.append("--no-perceptual-loss")
        for name in BOOL_OPTIONS:
            if settings[name]:
                command.append("--" + name.replace("_", "-"))
        if job["force"]:
            command.append("--force")
        if settings.get("input_format") == "video":
            command.extend(("--video-timeline-cache", str(self.cache / "timelines")))
        if settings.get("video_preview_ms"):
            command.extend(("--video-preview-ms", str(settings["video_preview_ms"])))
        for directory in job.get("reuse_video_from", ()):
            command.extend(("--reuse-video-from", str(directory)))
        command.extend(settings["images"])
        return command


class Handler(BaseHTTPRequestHandler):
    queue: RenderQueue

    def log_message(self, format: str, *args: object) -> None:
        if not self.path.startswith("/v1/status/"):
            super().log_message(format, *args)

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/v1/health":
            self._json(200, {"service": "ascii-wallpaper-optimizer", "version": 1})
        elif path == "/v1/override":
            self._json(200, {"profile": get_override(), "profiles": get_profiles()})
        elif path == "/v1/cache":
            with self.queue.lock:
                self._json(200, self.queue.cache_status())
        elif path.startswith("/v1/status/"):
            query = parse_qs(parsed.query)
            job = self.queue.status(path.removeprefix("/v1/status/"),
                                    query.get("client_id", [""])[0], query.get("generation", [""])[0])
            self._json(200 if job else 404, job or {"error": "Unknown render job"})
        else:
            self._json(404, {"error": "Unknown endpoint"})

    def do_POST(self) -> None:
        if self.path not in ("/v1/render", "/v1/override", "/v1/profiles", "/v1/cache", "/v1/cache/clear", "/v1/source-info", "/v1/cancel"):
            self._json(404, {"error": "Unknown endpoint"})
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
            self._json(415, {"error": "JSON content type required"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("Render request is too large or empty.")
            request = json.loads(self.rfile.read(length))
            if self.path == "/v1/override":
                self._json(200, {"profile": set_override(request["profile"]), "profiles": get_profiles()})
            elif self.path == "/v1/profiles":
                self._json(200, {"profiles": set_profiles(request)})
            elif self.path == "/v1/cache":
                self._json(200, self.queue.configure_cache(request["maximum"], request.get("gib")))
            elif self.path == "/v1/cancel":
                self._json(200, self.queue.cancel(request["id"], request["client_id"], request["generation"]))
            elif self.path == "/v1/cache/clear":
                self._json(200, self.queue.clear_cache())
            elif self.path == "/v1/source-info":
                self._json(200, _inspect_sources(request))
            else:
                self._json(200, self.queue.submit(request))
        except queue.Full as error:
            self._json(503, {"error": str(error)})
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
            self._json(400, {"error": str(error)})


def main() -> None:
    Handler.queue = RenderQueue()
    server = ThreadingHTTPServer((ADDRESS, PORT), Handler)
    print(f"ASCII wallpaper render service listening on {ADDRESS}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

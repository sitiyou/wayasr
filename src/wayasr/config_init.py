"""Interactive configuration editor with separate local backend settings."""

from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from urllib.parse import urlsplit

import click
from rich.console import Console

from . import cli, config_ui as ui
from .config import config_path, save_config, server_config


CONNECTIONS = {"local": "Managed local service", "remote": "Existing server"}
BACKENDS = ["llama.cpp", "audio.cpp"]
ALIGNMENT = ["Enabled", "Disabled"]
AUTO = "Auto (matching pair in model directory)"
CUSTOM = "Custom model and projector"


def service_url(value):
    url = urlsplit(value)
    if (url.scheme not in ("http", "https") or not url.hostname or url.port == 0
            or url.username is not None or url.path not in ("", "/") or url.query or url.fragment
            or any(c.isspace() for c in value) or "\\" in value):
        raise ValueError("Enter an HTTP(S) root URL, e.g. http://localhost:8087")
    return value.rstrip("/")


def prompt_text(label, current):
    value = ui.prompt(label, current).strip()
    if not value:
        raise ValueError(f"{label} cannot be blank.")
    return value


def locate(name):
    binary = shutil.which(os.path.expanduser(name))
    return str(Path(binary).absolute()) if binary else None


def executable(name):
    binary = locate(name)
    if not binary:
        raise ValueError(f"Cannot run {name}. Choose Server executable.")
    return binary


def thread_count(value):
    if value.lower() == "default":
        return None
    if not value.isdecimal() or not 1 <= int(value) <= 2147483647:
        raise ValueError("Enter a positive thread count or default.")
    return int(value)


def gpu_layers(value):
    if value.lower() in ("auto", "all"):
        return value.lower()
    if not value.isdecimal() or int(value) > 2147483647:
        raise ValueError("Enter auto, all, or a nonnegative layer count.")
    return value


def check_audio_model(model, *, aligner=False):
    path = Path(model)
    if path.is_absolute():
        if not path.is_file():
            raise ValueError(f"Model file not found: {model}")
    else:
        cli.audio_filename(model, aligner=aligner)


class Draft:
    def __init__(self, connection, backend, defaults, saved):
        self.connection = connection
        self.backend = backend
        self.local = connection == "local"
        self.audio = backend == "audio.cpp"
        self.saved = saved
        self.url = saved.get("url", "http://127.0.0.1:8087")
        self.client = {"asr_model": "qwen3-asr", "aligner_model": "qwen3-align",
                       **saved.get("client", {})}
        self.fa = saved.get("live", {}).get("fa", self.local)
        self.server = {**defaults, "idle_seconds": 180, **saved.get("server", {})}
        if self.audio:
            if "server_bin" not in saved.get("server", {}):
                self.server["server_bin"] = "audiocpp_server"
            self.server.setdefault("asr_path", cli.AUDIO_ASR_MODEL)
            self.server.setdefault("aligner_path", cli.AUDIO_ALIGNER_MODEL)

    def llama_model(self):
        server = self.server
        pair = server["model"], server["mmproj"]
        if not any(pair):
            return AUTO
        for label in cli.LLAMA_PAIRS:
            if self.pair_paths(label) == pair:
                return label
        return CUSTOM

    def device(self):
        if self.audio:
            if "audio_backend" in self.server:
                return self.server["audio_backend"], self.server.get("audio_device", 0)
            return None
        return self.server["device"]

    def rows(self, advanced):
        server = self.server
        if advanced:
            rows = {"Port": server["port"], "Idle unload (s)": server["idle_seconds"],
                    "CPU threads": server.get("threads") or "default"}
            if self.audio:
                rows["Load models"] = "On first use" if server.get("lazy_load", True) else "At startup"
                if self.fa:
                    rows["Alignment model"] = server["aligner_path"]
            else:
                rows["Model directory"] = server["model_dir"]
                if self.device() != "none":
                    rows["GPU layers"] = server["gpu_layers"]
                rows["Flash Attention"] = server["flash_attn"]
            return rows

        rows = {"Connection": CONNECTIONS[self.connection], "Backend": self.backend}
        if self.local:
            binary = locate(server["server_bin"])
            if binary:
                short = binary
                if len(binary) > 48:
                    short = "…/" + binary[-47:].split("/", 1)[-1]
                rows["Server executable"] = f"✓ {short}"
            else:
                rows["Server executable"] = f"✗ Missing or not executable · {server['server_bin']}"
            model = server["asr_path"] if self.audio else self.llama_model()
            if model == CUSTOM:
                model = f"{server['model']} + {server['mmproj']}"
            rows["ASR model"] = model
            device = self.device()
            if self.audio and device:
                device = f"{device[0].upper()}:{device[1]}"
            rows["Device"] = "CPU" if device == "none" else device or "Choose on save"
        else:
            rows["Service URL"] = self.url
            if self.audio:
                rows["ASR model ID"] = self.client["asr_model"]
        if self.audio:
            rows["Forced alignment"] = ALIGNMENT[0 if self.fa else 1]
            if self.fa and not self.local:
                rows["Alignment model ID"] = self.client["aligner_model"]
        if self.local:
            idle = f"{server['idle_seconds']}s" if server["idle_seconds"] else "off"
            rows["Advanced settings"] = f"Port {server['port']} · idle unload {idle} · tuning"
        return rows

    def select_device(self, *, saving=False):
        server = self.server
        if ui.interactive() and not locate(server["server_bin"]):
            self.edit("Server executable")
        binary = executable(server["server_bin"])
        devices = cli.available_devices(binary, self.backend)
        selected = self.device()
        current = next((label for label, value in devices.items() if value == selected), None)
        if current and saving:
            return binary
        if selected is not None and not current:
            click.echo(f"Configured device {selected} is unavailable. Choose a device explicitly.")
        choice = cli.select_option("Device", list(devices), current)
        if self.audio:
            server["audio_backend"], server["audio_device"] = devices[choice]
        else:
            server["device"] = devices[choice]
        return binary

    def edit_llama_model(self):
        server = self.server
        choice = cli.select_option("ASR model", [AUTO, *cli.LLAMA_PAIRS, CUSTOM], self.llama_model())
        if choice == AUTO:
            server["model"] = server["mmproj"] = None
        elif choice == CUSTOM:
            file_type = click.Path(exists=True, dir_okay=False, resolve_path=True)
            model = ui.prompt("Model file", server["model"], param=file_type)
            projector = ui.prompt("Projector file", server["mmproj"], param=file_type)
            server.update(model=model, mmproj=projector)
        else:
            server["model"], server["mmproj"] = self.pair_paths(choice)

    def pair_paths(self, choice):
        return tuple(str(Path(self.server["model_dir"]) / name) for name in cli.LLAMA_PAIRS[choice])

    def edit(self, label):
        server = self.server
        if label == "Service URL":
            self.url = ui.prompt(label, self.url, convert=service_url)
        elif label in ("ASR model ID", "Alignment model ID"):
            key = "asr_model" if label == "ASR model ID" else "aligner_model"
            self.client[key] = prompt_text(label, self.client[key])
        elif label == "Device":
            self.select_device()
        elif label == "Forced alignment":
            click.echo("Use an alignment model to time live captions and split longer phrases.")
            self.fa = cli.select_option(label, ALIGNMENT, ALIGNMENT[0 if self.fa else 1]) == ALIGNMENT[0]
        elif label == "ASR model" and not self.audio:
            self.edit_llama_model()
        elif label in ("ASR model", "Alignment model"):
            key, presets = (("asr_path", cli.AUDIO_ASR_MODELS) if label == "ASR model"
                            else ("aligner_path", cli.AUDIO_ALIGNER_MODEL))
            server[key] = cli.select_audio_model(label, server[key], presets)
        elif label == "Server executable":
            current = server["server_bin"]
            server["server_bin"] = ui.edit_executable(current, locate(current), executable)
        elif label == "CPU threads":
            server["threads"] = ui.prompt("CPU threads (or default)", str(server.get("threads") or "default"),
                                          convert=thread_count)
        elif label == "Load models":
            options = ["On first use", "At startup"]
            current = options[0] if server.get("lazy_load", True) else options[1]
            server["lazy_load"] = cli.select_option(label, options, current) == options[0]
        elif label == "GPU layers":
            server["gpu_layers"] = ui.prompt("GPU layers (auto, all or count)", str(server["gpu_layers"]),
                                             convert=gpu_layers)
        elif label == "Flash Attention":
            server["flash_attn"] = cli.select_option(label, ["auto", "on", "off"], server["flash_attn"])
        elif label == "Port":
            server["port"] = ui.prompt(label, server["port"], param=click.IntRange(1, 65535))
        elif label == "Idle unload (s)":
            server["idle_seconds"] = ui.prompt("Seconds (0 disables unloading)", server["idle_seconds"],
                                               param=click.IntRange(0, 2147483 if self.audio else 2147483647))
        elif label == "Model directory":
            model = self.llama_model()
            path = Path(prompt_text(label, str(server["model_dir"]))).expanduser().resolve()
            if path.exists() and not path.is_dir():
                raise ValueError(f"Not a directory: {path}")
            server["model_dir"] = str(path)
            if model in cli.LLAMA_PAIRS:
                server["model"], server["mmproj"] = self.pair_paths(model)
            elif model == CUSTOM:
                click.echo("Custom model paths are independent of the directory. Edit ASR model to change them.")
        else:
            raise ValueError(f"Unknown setting: {label}")

    def build(self):
        config = deepcopy(self.saved)
        config.update(connection=self.connection, backend=self.backend)
        if self.local:
            if type(self.server["port"]) is not int or not 1 <= self.server["port"] <= 65535:
                raise ValueError("Set Port in Advanced settings to an integer from 1 to 65535.")
            if self.audio:
                check_audio_model(self.server["asr_path"])
                if self.fa:
                    check_audio_model(self.server["aligner_path"], aligner=True)
            binary = self.select_device(saving=True)
            config.update(server_config(SimpleNamespace(**self.server), binary))
            if self.audio and not self.fa:
                config["server"].pop("aligner_path", None)
        else:
            config.pop("server", None)
            config["url"] = service_url(self.url)
        if self.audio:
            config.setdefault("live", {})["fa"] = self.fa
            config["client"] = self.client.copy()
            if not self.fa:
                config["client"].pop("aligner_model", None)
        return config


def switch_draft(draft, label, drafts, defaults, profiles):
    connection, backend = draft.connection, draft.backend
    if label == "Connection":
        choice = cli.select_option(label, list(CONNECTIONS.values()), CONNECTIONS[connection])
        connection = next(key for key, value in CONNECTIONS.items() if value == choice)
    else:
        backend = cli.select_option(label, BACKENDS, backend)
    route = connection, backend
    if route not in drafts:
        saved = profiles.get(backend, {}) if connection == "local" else {}
        drafts[route] = Draft(*route, defaults, saved)
        if not draft.local and connection == "remote":
            drafts[route].url = draft.url
    return drafts[route]


def configure(previous, defaults):
    console = Console(markup=False, highlight=False)
    original = (previous.get("connection", "local"), previous.get("backend", BACKENDS[0]))
    previous = previous.copy()
    profiles = previous.pop("local_backends", {}).copy()
    if original[0] == "local" and "server" in previous:
        profiles[original[1]] = {k: previous[k] for k in ("server", "client", "live") if k in previous}
    draft = Draft(*original, defaults, previous)
    drafts = {original: draft}
    advanced = False
    baseline = deepcopy(vars(draft))
    focus = None
    if not ui.interactive():
        console.print("WayASR configuration", style="bold cyan")
    click.echo(str(config_path()))
    ui.show(console, draft.rows(advanced))
    while True:
        rows = draft.rows(advanced)
        label = ui.menu(rows, advanced, focus)
        if label == "Quit":
            if (len(drafts) == 1 and vars(draft) == baseline) or ui.discard():
                click.echo("Cancelled. No changes saved.")
                return
            continue
        if label in ("Back", "Advanced settings"):
            advanced = label == "Advanced settings"
            focus = None if advanced else "Advanced settings"
            ui.show(console, draft.rows(advanced))
            continue
        focus = label
        try:
            if label == "Save":
                config = draft.build()
                break
            if label in ("Connection", "Backend"):
                was = draft
                draft = switch_draft(draft, label, drafts, defaults, profiles)
                if draft is not was and draft.local and ui.interactive() and not locate(draft.server["server_bin"]):
                    focus = "Server executable"
                    draft.edit(focus)
            else:
                draft.edit(label)
            updated = draft.rows(advanced)
            if updated != rows and not ui.interactive():
                if label in ("Connection", "Backend") or updated.keys() != rows.keys():
                    ui.show(console, updated)
                else:
                    console.print(f"{label}  {rows[label]} → {updated[label]}", style="green")
        except ui.Back:
            continue
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            console.print(f"Error: {error}", style="red")

    # The active server remains authoritative, including changes from service install.
    if draft.local:
        profiles.pop(draft.backend, None)
    if profiles:
        config["local_backends"] = profiles
    save_config(config)
    click.echo(f"Saved. Service: {config['url']}")
    if draft.local:
        click.echo("Run 'wayasr serve' or 'wayasr service install' to apply local settings.")

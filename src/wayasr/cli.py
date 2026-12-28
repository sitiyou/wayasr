from functools import wraps
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import wave

import click
import requests

from .client import create_client
from .config import config_path, default_model_dir, load_config


MODEL_NAME = "Qwen3-ASR-1.7B-Q8_0.gguf"
MMPROJ_NAME = "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"
MODEL_NAME_0_6B = "Qwen3-ASR-0.6B-Q8_0.gguf"
MMPROJ_NAME_0_6B = "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"


def server_options(command):
    options = [
        click.option("--server-bin", default="llama-server", show_default=True),
        click.option("--model-dir", type=click.Path(path_type=Path), default=default_model_dir, envvar="WAYASR_MODEL_DIR", show_default="user data directory/models"),
        click.option("--model", type=click.Path(path_type=Path), help="Override the ASR GGUF path."),
        click.option("--mmproj", type=click.Path(path_type=Path), help="Override the matching projector path."),
        click.option("--device", help="llama.cpp device: ROCm0, CUDA0, Vulkan0, or none for CPU."),
        click.option("--threads", type=click.IntRange(1, 2147483647), help="CPU threads (backend default if unset)."),
        click.option("--gpu-layers", default="99", show_default=True),
        click.option("--flash-attn", type=click.Choice(["on", "off", "auto"]), default="auto", show_default=True),
        click.option("--host", default="127.0.0.1", show_default=True),
        click.option("--port", type=click.IntRange(1, 65535), default=8087, show_default=True),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def client_options(command):
    for option in reversed([
        click.option("--url", default="http://127.0.0.1:8087", envvar="WAYASR_URL", show_default=True),
        click.option("--backend", type=click.Choice(["llama.cpp", "audio.cpp"]), default="llama.cpp", show_default=True),
        click.option("--asr-model", help="Server-side ASR model ID."),
        click.option("--language", help="Omit to detect the language automatically."),
        click.option("--timeout", type=click.FloatRange(min=0, min_open=True), default=120, show_default=True),
    ]):
        command = option(command)
    return command


def command_errors(command):
    @wraps(command)
    def wrapped(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except ModuleNotFoundError as error:
            raise click.ClickException(f"Missing dependency: {error.name}. Reinstall with the live extra.") from error
        except (OSError, ValueError, wave.Error, requests.RequestException, subprocess.CalledProcessError) as error:
            raise click.ClickException(str(error)) from error
    return wrapped


AUDIO_ASR_MODEL = "Qwen3-ASR-1.7B Q8_0"
AUDIO_ALIGNER_MODEL = "Qwen3-ForcedAligner-0.6B Q8_0"
AUDIO_ASR_MODEL_0_6B = "Qwen3-ASR-0.6B Q8_0"

AUDIO_ASR_PRESETS = {
    AUDIO_ASR_MODEL: "Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-q8_0.gguf",
    AUDIO_ASR_MODEL_0_6B: "Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf",
    "Qwen3-ASR-0.7B Q8_0": "Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf",
}
AUDIO_ALIGNER_PRESETS = {
    AUDIO_ALIGNER_MODEL: "Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-q8_0.gguf",
}
AUDIO_ASR_MODELS = [AUDIO_ASR_MODEL, AUDIO_ASR_MODEL_0_6B]


def audio_filename(model, *, aligner=False):
    presets = AUDIO_ALIGNER_PRESETS if aligner else AUDIO_ASR_PRESETS
    filename = presets.get(model)
    if not filename and not aligner:
        normalized = model.strip().lower()
        if normalized in ("qwen3-asr-0.6b", "qwen3-asr-0.7b", "0.6b", "0.7b", "qwen3asr-0.6b", "qwen3asr-0.7b", "qwen3_asr_0_6b", "qwen3_asr_0_7b"):
            filename = AUDIO_ASR_PRESETS[AUDIO_ASR_MODEL_0_6B]
        elif normalized in ("qwen3-asr-1.7b", "1.7b", "qwen3asr-1.7b", "qwen3_asr_1_7b"):
            filename = AUDIO_ASR_PRESETS[AUDIO_ASR_MODEL]
    if not filename:
        raise ValueError(f"Unknown model: {model}. Select a preset or a local model with 'wayasr config init'.")

    return filename


def resolve_audio_model(model, *, aligner=False):
    if Path(model).is_absolute():
        return model
    filename = audio_filename(model, aligner=aligner)
    from huggingface_hub import hf_hub_download

    model_dir = default_model_dir() / "audio.cpp"
    model_path = model_dir / filename
    if model_path.is_file():
        return str(model_path)
    return hf_hub_download(repo_id="audio-cpp/audio.cpp-gguf", filename=filename,
                           local_dir=model_dir)


LLAMA_PAIRS = {
    AUDIO_ASR_MODEL: (MODEL_NAME, MMPROJ_NAME),
    AUDIO_ASR_MODEL_0_6B: (MODEL_NAME_0_6B, MMPROJ_NAME_0_6B),
}


def llama_files(directory, model=None, mmproj=None):
    """Resolve a complete preset pair, respecting explicit file overrides."""
    directory = Path(directory).expanduser()
    if model and mmproj:
        return Path(model).expanduser().resolve(), Path(mmproj).expanduser().resolve()
    pairs = list(LLAMA_PAIRS.values())
    if model or mmproj:
        # A named preset fixes the size of the missing half of the pair.
        index = 0 if model else 1
        filename = Path(model or mmproj).name
        matching = [pair for pair in pairs if pair[index] == filename]
        if matching:
            pairs = matching
    for name, projector in pairs:
        pair = (Path(model) if model else directory / name, Path(mmproj) if mmproj else directory / projector)
        if all(path.expanduser().is_file() for path in pair):
            return tuple(path.expanduser().resolve() for path in pair)
    raise ValueError(f"model file not found: expected a matching ASR model and projector in {directory}")


def server_command(args):
    config = load_config()
    if config.get("connection") == "remote":
        raise ValueError("Remote connection configured; select a local service with 'wayasr config init' first")
    settings = {**config.get("server", {}), **config.get("client", {})}
    threads = getattr(args, "threads", settings.get("threads"))
    if config.get("backend", "llama.cpp") == "audio.cpp":
        import json
        from .config import write_text_atomic

        binary = shutil.which(args.server_bin)
        if not binary:
            raise ValueError(f"audiocpp_server not found: {args.server_bin}")
        required = ["asr_path"]
        if config.get("live", {}).get("fa", True):
            required.append("aligner_path")
        settings = settings.copy()
        for name in required:
            default = AUDIO_ASR_MODEL if name == "asr_path" else AUDIO_ALIGNER_MODEL
            settings[name] = resolve_audio_model(settings.get(name) or default, aligner=name == "aligner_path")
        models = [{"id": settings.get("asr_model", "qwen3-asr"), "family": "qwen3_asr",
                   "path": str(Path(settings["asr_path"]).expanduser().absolute()), "task": "asr", "mode": "offline"}]
        if config.get("live", {}).get("fa", True):
            models.append({"id": settings.get("aligner_model", "qwen3-align"), "family": "qwen3_forced_aligner",
                           "path": str(Path(settings["aligner_path"]).expanduser().absolute()), "task": "align", "mode": "offline"})
        for model in models:
            if not Path(model["path"]).exists():
                raise ValueError(f"model file not found: {model['path']}")
        path = config_path().with_name("audio-server.json")
        runtime = {"host": args.host, "port": args.port, "backend": settings.get("audio_backend", "cpu"),
                   "lazy_load": settings.get("lazy_load", True), "device": settings.get("audio_device", 0),
                   "idle_unload_ms": settings.get("idle_seconds", 180) * 1000, "models": models}
        if threads is not None:
            runtime["threads"] = threads
        write_text_atomic(path, json.dumps(runtime, indent=2) + "\n")
        return [binary, "--config", str(path)]
    binary = shutil.which(args.server_bin)
    if not binary:
        raise ValueError(f"llama-server not found: {args.server_bin}; install llama.cpp or use --server-bin")
    model, mmproj = llama_files(args.model_dir, args.model, args.mmproj)
    for path in (model, mmproj):
        if not path.is_file():
            raise ValueError(f"model file not found: {path}")
    command = [binary, "--model", str(model), "--mmproj", str(mmproj),
               "--n-gpu-layers", "0" if args.device == "none" else args.gpu_layers,
               "--flash-attn", args.flash_attn, "--ctx-size", "4096", "--parallel", "1",
               "--host", args.host, "--port", str(args.port)]
    if threads is not None:
        command.extend(["--threads", str(threads)])
    if args.device:
        command.extend(["--device", args.device, "--mmproj-device", args.device])
    idle = settings.get("idle_seconds", 180)
    if idle:
        command.extend(["--sleep-idle-seconds", str(idle)])
    return command


def serve(args):
    command = server_command(args)
    env = os.environ.copy()
    proc = subprocess.Popen(command, env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return 130


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.pass_context
@command_errors
def main(ctx):
    """Caption Linux audio and transcribe files with Qwen3-ASR via audio.cpp or llama.cpp."""
    config = load_config()
    client = {key: value for key, value in config.get("client", {}).items() if key != "language"}
    server = {key: value for key, value in config.get("server", {}).items() if key != "clear_device_visibility"}
    live_defaults = {key: value for key, value in config.get("live", {}).items()
                     if key not in ("language", "source", "overlay", "aligner_url", "aligner_model")}
    client["backend"] = config.get("backend", "llama.cpp")
    if "url" in config:
        client["url"] = config["url"]
    ctx.default_map = {
        "serve": server,
        "service": {"install": server},
        "transcribe": client,
        "live": {**client, **live_defaults},
    }


@main.command("serve")
@server_options
@command_errors
def serve_command(**options):
    """Run the configured local server in the foreground."""
    raise click.exceptions.Exit(serve(SimpleNamespace(**options)))


@main.command()
@click.argument("audio", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@client_options
@click.option("--max-segment", type=click.FloatRange(1, 25), default=25.0, show_default=True)
@command_errors
def transcribe(audio, url, language, timeout, backend, asr_model, max_segment):
    """Transcribe an audio file and print each completed segment."""
    from .audio import read_audio
    from .transcription import transcribe_file

    pcm = read_audio(audio)
    client = create_client(backend, url, language, timeout, asr_model)
    try:
        for text in transcribe_file(client, pcm, max_segment):
            click.echo(text, color=False)
            sys.stdout.flush()
    finally:
        client.close()


@main.command()
@client_options
@click.option("--source", default="@DEFAULT_MONITOR@", show_default=True)
@click.option("--plain", is_flag=True, help="Disable the Rich live display.")
@click.option("--overlay/--no-overlay", default=False, help="Show Wayland desktop captions with asslayer (Python 3.14+).")
@click.option("--overlay-font-size", type=click.IntRange(12, 120), default=42, show_default=True)
@click.option("--overlay-duration", type=click.IntRange(1, 60), default=8, show_default=True, help="Seconds before an unchanged desktop caption expires.")
@click.option("--partial-interval", type=click.FloatRange(min=0), default=1.0, show_default=True)
@click.option("--max-segment", type=click.FloatRange(1, 25), default=10.0, show_default=True)
@command_errors
def live(**options):
    """Caption Linux system audio or a microphone in the terminal or on Wayland."""
    from .live import run

    config = load_config()
    settings = config.get("client", {})
    if options["backend"] == "audio.cpp":
        options["asr_model"] = options["asr_model"] or "qwen3-asr"
        if config.get("live", {}).get("fa", config.get("connection") == "local"):
            options["aligner_url"] = options["url"]
            options["aligner_model"] = settings.get("aligner_model", "qwen3-align")
    run(SimpleNamespace(**options))


def select_option(title, options, default):
    from .config_ui import select_option as choose

    return choose(title, options, default)


def select_audio_model(title, saved, presets):
    preset_list = [presets] if isinstance(presets, str) else list(presets)
    local = "Local file"
    options = preset_list + [local]
    if saved and Path(saved).is_absolute():
        default = local
    elif not saved:
        default = preset_list[0]
    elif saved in preset_list:
        default = saved
    elif saved in AUDIO_ASR_PRESETS and AUDIO_ASR_MODEL_0_6B in preset_list:
        default = AUDIO_ASR_MODEL_0_6B
    else:
        default = None
        click.echo(f"Saved model {saved} is not listed. Choose a model explicitly.")
    choice = select_option(title, options, default)
    if choice != local:
        return choice
    from .config_ui import prompt

    while True:
        value = prompt("Model file", saved if saved and Path(saved).is_absolute() else "")
        path = Path(value).expanduser()
        if path.is_absolute() and path.is_file():
            return str(path)
        click.echo("Enter an absolute path to an existing model file.")


def available_devices(server_bin, backend):
    try:
        result = subprocess.run([server_bin, "--list-devices"], capture_output=True, text=True, check=True, timeout=10)
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"Timed out querying {server_bin} --list-devices") from error
    devices = {}
    for line in (result.stdout + result.stderr).splitlines():
        if backend == "audio.cpp":
            match = re.match(r'\s*(CPU|CUDA|HIP|ROCM|VULKAN|METAL):(\d+)\s+(.*)', line, re.I)
            if match:
                kind, index, description = match.groups()
                kind = "hip" if kind.lower() == "rocm" else kind.lower()
                devices[f"{kind}:{index} — {description}"] = (kind, int(index))
        else:
            match = re.match(r'\s*(\w+\d+):\s+(.+)', line)
            if match:
                name, description = match.groups()
                devices[f"{name} — {description}"] = name
    if backend == "llama.cpp":
        devices["CPU"] = "none"
    if not devices:
        raise ValueError(f"No devices found. Check '{server_bin} --list-devices'.")
    return devices


@main.group("config")
def config_group():
    """Initialize or inspect persistent user defaults."""


@config_group.command("init")
@click.pass_context
@command_errors
def init_config(ctx):
    """Edit settings in an inline menu. Save without deploying or starting a server."""
    from .config_init import configure

    with serve_command.make_context("serve", [], parent=ctx.find_root(), default_map={}) as server_ctx:
        configure(load_config(), server_ctx.params)


@config_group.command("show")
@command_errors
def show_config():
    """Show the configuration file path and saved values."""
    import json

    click.echo(str(config_path()))
    click.echo(json.dumps(load_config(), ensure_ascii=False, indent=2))


@main.group()
def service():
    """Manage the systemd user service without sudo."""


@service.command("install")
@server_options
@command_errors
def install_service(**options):
    """Install, enable, and start (or restart) the user service."""
    from .service import manage

    if load_config().get("connection") == "remote":
        raise ValueError("Remote connection configured; select a local service with 'wayasr config init' first")
    manage(SimpleNamespace(action="install", **options))


@service.command("uninstall")
@command_errors
def uninstall_service():
    """Stop, disable, and remove the user service; keep model files."""
    from .service import manage

    manage(SimpleNamespace(action="uninstall"))

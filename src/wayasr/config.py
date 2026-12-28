import json
import os
from pathlib import Path
import tempfile

from platformdirs import user_config_path, user_data_path


def config_home():
    path = user_config_path().expanduser()
    if not path.is_absolute():
        raise ValueError("XDG_CONFIG_HOME must be an absolute path")
    return path


def config_path():
    config_home()
    return user_config_path("wayasr", appauthor=False).expanduser() / "config.json"


def default_model_dir():
    return user_data_path("wayasr", appauthor=False).expanduser() / "models"


def validate_settings(config, path):
    for name in ("server", "client", "live"):
        if name in config and not isinstance(config[name], dict):
            raise ValueError(f"Expected a {name} object at {path}")
    server = config.get("server", {})
    if "server_bin" in server and (not isinstance(server["server_bin"], str) or not server["server_bin"].strip()):
        raise ValueError(f"Expected nonempty server_bin at {path}")
    if "lazy_load" in server and not isinstance(server["lazy_load"], bool):
        raise ValueError(f"Expected boolean lazy_load at {path}")
    threads = server.get("threads")
    if threads is not None and (type(threads) is not int or not 1 <= threads <= 2147483647):
        raise ValueError(f"Expected positive integer threads at {path}")
    for name in ("asr_model", "aligner_model"):
        value = config.get("client", {}).get(name)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Expected nonempty {name} at {path}")
    idle = config.get("server", {}).get("idle_seconds", 0)
    if not isinstance(idle, int) or isinstance(idle, bool) or idle < 0:
        raise ValueError(f"Expected nonnegative idle_seconds at {path}")


def load_config():
    path = config_path()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid configuration at {path}: {error.msg}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    if "url" in config and (not isinstance(config["url"], str) or not config["url"].strip()):
        raise ValueError(f"Expected a nonempty url string at {path}")
    profiles = config.get("local_backends", {})
    if not isinstance(profiles, dict):
        raise ValueError(f"Expected a local_backends object at {path}")
    for backend, profile in profiles.items():
        if (backend not in ("llama.cpp", "audio.cpp") or not isinstance(profile, dict)
                or "server" not in profile or profile.keys() - {"server", "client", "live"}):
            raise ValueError(f"Invalid local_backends entry for {backend} at {path}")
        validate_settings(profile, f"{path} (local_backends.{backend})")
    validate_settings(config, path)
    if config.get("backend", "llama.cpp") not in ("llama.cpp", "audio.cpp"):
        raise ValueError(f"Expected backend llama.cpp or audio.cpp at {path}")
    if config.get("connection", "local") not in ("local", "remote"):
        raise ValueError(f"Expected connection local or remote at {path}")
    config.setdefault("connection", "local" if "server" in config or "url" not in config else "remote")
    for name in ("asr_model", "aligner_model"):
        if name not in config.get("client", {}) and name in config.get("server", {}):
            config.setdefault("client", {})[name] = config["server"][name]
    return config


def write_text_atomic(path, content, mode=0o600):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(content)
        temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_config(config):
    write_text_atomic(config_path(), json.dumps(config, ensure_ascii=False, indent=2) + "\n")


def server_config(args, binary=None):
    server = vars(args).copy()
    server.pop("action", None)
    if server.get("threads") is None:
        server.pop("threads", None)
    if binary:
        server["server_bin"] = str(Path(binary).absolute())
    for name in ("model_dir", "model", "mmproj"):
        value = server[name]
        if value is not None:
            server[name] = str(Path(value).expanduser().resolve())
    host = args.host
    if host in ("0.0.0.0", "*"):
        host = "127.0.0.1"
    elif host in ("::", "[::]"):
        host = "::1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return {"server": server, "url": f"http://{host}:{args.port}"}


def save_server_config(args, binary):
    config = load_config()
    updated = server_config(args, binary)
    updated["server"] = {**config.get("server", {}), **updated["server"]}
    config.update(updated)
    save_config(config)

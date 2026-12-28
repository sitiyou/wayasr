import json
from types import SimpleNamespace
from unittest.mock import Mock

from click.testing import CliRunner

from wayasr import cli
from wayasr.client import AudioCppASR
from wayasr.config import config_path, load_config, save_config, save_server_config


def test_audio_client_sends_model():
    client = AudioCppASR(model="qwen3-asr")
    client.session = Mock()
    client.session.post.return_value.json.return_value = {"text": "hello"}
    assert client.transcribe(b"aa") == "hello"
    assert client.session.post.call_args.kwargs["data"]["model"] == "qwen3-asr"


def test_audio_server_and_idle_unload(monkeypatch, tmp_path):
    blob = tmp_path / "blob"
    blob.touch()
    model = tmp_path / "model.gguf"
    model.symlink_to(blob)
    settings = {"asr_path": str(model), "aligner_path": str(model), "idle_seconds": 60}
    save_config({"backend": "audio.cpp", "server": settings, "live": {"fa": True}})
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/audiocpp_server")
    args = SimpleNamespace(server_bin="audiocpp_server", host="127.0.0.1", port=8087)
    command = cli.server_command(args)
    assert command == ["/usr/bin/audiocpp_server", "--config", str(config_path().with_name("audio-server.json"))]
    generated = json.loads(config_path().with_name("audio-server.json").read_text())
    assert [entry["path"] for entry in generated["models"]] == [str(model), str(model)]
    assert generated["idle_unload_ms"] == 60000
    assert [model["task"] for model in generated["models"]] == ["asr", "align"]
    save_config({"backend": "audio.cpp", "server": settings, "live": {"fa": False}})
    cli.server_command(args)
    generated = json.loads(config_path().with_name("audio-server.json").read_text())
    assert len(generated["models"]) == 1


def test_llama_idle_unload(monkeypatch, tmp_path):
    (tmp_path / cli.MODEL_NAME).touch()
    (tmp_path / cli.MMPROJ_NAME).touch()
    save_config({"server": {"idle_seconds": 45}})
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/llama-server")
    args = SimpleNamespace(server_bin="llama-server", model=None, mmproj=None,
                           model_dir=tmp_path, device=None, gpu_layers="99",
                           flash_attn="auto", host="localhost", port=8087)
    assert cli.server_command(args)[-2:] == ["--sleep-idle-seconds", "45"]


def test_llama_detects_0_6b_models(monkeypatch, tmp_path):
    (tmp_path / cli.MODEL_NAME_0_6B).touch()
    (tmp_path / cli.MMPROJ_NAME_0_6B).touch()
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/llama-server")
    args = SimpleNamespace(server_bin="llama-server", model=None, mmproj=None,
                           model_dir=tmp_path, device=None, gpu_layers="99",
                           flash_attn="auto", host="localhost", port=8087)
    command = cli.server_command(args)
    assert command[command.index("--model") + 1] == str(tmp_path / cli.MODEL_NAME_0_6B)
    assert command[command.index("--mmproj") + 1] == str(tmp_path / cli.MMPROJ_NAME_0_6B)



def test_local_audio_initialization(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "available_devices", lambda *args: {"CPU": ("cpu", 0)})
    monkeypatch.setattr(cli.shutil, "which", lambda binary: "/bin/audiocpp_server")
    model = tmp_path / "model.gguf"
    model.touch()
    answers = ["2", "2", "4", "3", str(model), "7", "5", "2", str(model), "", "s", "1"]
    result = CliRunner().invoke(cli.main, ["config", "init"], input="\n".join(answers) + "\n")
    assert result.exit_code == 0, result.output
    settings = load_config()["server"]
    assert settings["server_bin"] == "/bin/audiocpp_server"
    assert settings["idle_seconds"] == 180
    assert settings["asr_path"] == str(model)
    assert "Device (auto lets llama.cpp choose)" not in result.output


def test_external_audio_initialization():
    answers = ["1", "2", "2", "2", "3", "http://audio:8080", "4", "custom-asr", "s"]
    result = CliRunner().invoke(cli.main, ["config", "init"], input="\n".join(answers) + "\n")
    assert result.exit_code == 0, result.output
    config = load_config()
    assert config == {"connection": "remote", "backend": "audio.cpp", "url": "http://audio:8080",
                      "client": {"asr_model": "custom-asr"}, "live": {"fa": False}}


def test_live_audio_uses_shared_url(monkeypatch):
    import wayasr.live

    run = Mock()
    monkeypatch.setattr(wayasr.live, "run", run)
    save_config({"backend": "audio.cpp", "url": "http://audio", "live": {"fa": True}})
    result = CliRunner().invoke(cli.main, ["live", "--url", "http://override", "--language", "Chinese"])
    assert result.exit_code == 0, result.output
    args = run.call_args.args[0]
    assert args.aligner_url == args.url == "http://override"
    assert args.asr_model == "qwen3-asr"


def test_service_save_preserves_audio_settings(tmp_path):
    save_config({"backend": "audio.cpp", "server": {"asr_path": "model.gguf", "idle_seconds": 30}})
    args = SimpleNamespace(host="localhost", port=8087, model_dir=tmp_path, model=None, mmproj=None)
    save_server_config(args, "/usr/bin/audiocpp_server")
    assert load_config()["server"]["asr_path"] == "model.gguf"
    assert load_config()["server"]["idle_seconds"] == 30


def test_audio_startup_options_reach_server_config(monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    model.touch()
    save_config({"backend": "audio.cpp", "server": {"server_bin": "/bin/audio", "audio_backend": "hip",
                                                      "asr_path": str(model)}, "live": {"fa": False}})
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    monkeypatch.setattr(cli, "available_devices", lambda *args: {"GPU": ("hip", 0)})
    runner = CliRunner()
    result = runner.invoke(cli.main, ["config", "init"], input="7\n2\n0\n3\n6\n4\n2\n\ns\n")
    assert result.exit_code == 0, result.output
    commands = []
    monkeypatch.setattr(cli, "serve", lambda args: commands.append(cli.server_command(args)) or 0)
    for flags, threads in (([], 6), (["--threads", "2"], 2)):
        result = runner.invoke(cli.main, ["serve", *flags])
        assert result.exit_code == 0, result.output
        runtime = json.loads(config_path().with_name("audio-server.json").read_text())
        assert runtime["threads"] == threads
        assert runtime["lazy_load"] is False and runtime["idle_unload_ms"] == 0
    assert load_config()["server"]["threads"] == 6
    result = runner.invoke(cli.main, ["config", "init"], input="7\n3\ndefault\n4\n1\n\ns\n")
    assert result.exit_code == 0, result.output
    assert runner.invoke(cli.main, ["serve"]).exit_code == 0
    runtime = json.loads(config_path().with_name("audio-server.json").read_text())
    assert "threads" not in runtime and runtime["lazy_load"] is True


def test_llama_startup_options_reach_command_and_service(monkeypatch, tmp_path):
    from wayasr.service import render_unit

    (tmp_path / cli.MODEL_NAME).touch()
    (tmp_path / cli.MMPROJ_NAME).touch()
    save_config({"server": {"server_bin": "/bin/llama", "device": "ROCm0", "model_dir": str(tmp_path)}})
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    monkeypatch.setattr(cli, "available_devices", lambda *args: {"GPU": "ROCm0", "CPU": "none"})
    runner = CliRunner()
    result = runner.invoke(cli.main, ["config", "init"], input="6\n3\n8\n5\nall\n6\n3\n\ns\n")
    assert result.exit_code == 0, result.output
    captured = []
    monkeypatch.setattr(cli, "serve", lambda args: captured.append(args) or 0)
    assert runner.invoke(cli.main, ["serve"]).exit_code == 0
    command = cli.server_command(captured[0])
    unit = render_unit(captured[0])
    for key, value in [("--threads", "8"), ("--n-gpu-layers", "all"), ("--flash-attn", "off")]:
        assert command[command.index(key) + 1] == value
        assert f'"{key}" "{value}"' in unit
    result = runner.invoke(cli.main, ["config", "init"], input="5\n2\n6\n\ns\n")
    assert result.exit_code == 0 and "GPU layers" not in result.output
    assert runner.invoke(cli.main, ["serve"]).exit_code == 0
    command = cli.server_command(captured[-1])
    assert command[command.index("--n-gpu-layers") + 1] == "0"

import subprocess
import sys
from unittest.mock import Mock
from types import SimpleNamespace

from click.testing import CliRunner
import pytest

from wayasr import cli, config


def run_editor(*answers):
    return CliRunner().invoke(cli.main, ["config", "init"], input="\n".join(answers) + "\n")


@pytest.mark.parametrize("backend", ["llama.cpp", "audio.cpp"])
def test_redirected_output_uses_line_prompts(monkeypatch, backend):
    config.save_config({"backend": backend, "url": "http://localhost:9000"})
    runner = CliRunner()
    with runner.isolation(input="2\n\ns\n") as streams:
        monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
        cli.main.main(args=["config", "init"], standalone_mode=False)
        output = streams[0].getvalue()
    assert b"Existing server" in output
    assert f"{backend} (current)".encode() in output
    assert b"\x1b[" not in output
    assert config.load_config()["backend"] == backend


def test_single_model_edit_preserves_unrelated_settings(monkeypatch):
    previous = {"backend": "audio.cpp", "connection": "local",
                "server": {"audio_backend": "hip", "audio_device": 1, "idle_seconds": 120,
                           "server_bin": "/custom/server", "port": 29487,
                           "asr_path": cli.AUDIO_ASR_MODEL, "aligner_path": cli.AUDIO_ALIGNER_MODEL},
                "client": {"asr_model": "speech", "aligner_model": "align", "timeout": 90},
                "live": {"fa": True, "max_segment": 8}}
    config.save_config(previous)
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    devices = Mock(return_value={"CPU": ("cpu", 0), "GPU": ("hip", 1)})
    monkeypatch.setattr(cli, "available_devices", devices)
    result = run_editor("4", "2", "s")
    assert result.exit_code == 0, result.output
    devices.assert_called_once_with("/custom/server", "audio.cpp")
    assert "HIP:1" in result.output and "Device [" not in result.output
    saved = config.load_config()
    assert saved["client"] == previous["client"]
    assert saved["live"] == previous["live"]
    for key, value in previous["server"].items():
        assert saved["server"][key] == (cli.AUDIO_ASR_MODEL_0_6B if key == "asr_path" else value)


def test_switch_routes_and_return_to_unsaved_edits():
    config.save_config({"backend": "audio.cpp", "connection": "remote", "url": "http://old",
                        "client": {"aligner_model": "align"}, "live": {"fa": True}})
    result = run_editor("4", "speech", "1", "1", "2", "1", "1", "2", "2", "2", "s")
    assert result.exit_code == 0, result.output
    saved = config.load_config()
    assert saved["url"] == "http://old"
    assert saved["client"] == {"asr_model": "speech", "aligner_model": "align"}
    assert saved["live"] == {"fa": True}
    assert "server" not in saved


def test_invalid_fields_and_failed_save_keep_draft(monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    result = run_editor("s", "1", "2", "3", "file:///bad", "3", "http://host:99999",
                        "3", "https://asr.test/", "2", "2", "4", "   ", "4", "custom", "s")
    assert result.exit_code == 0, result.output
    assert "Server executable" in result.output and "root URL" in result.output
    assert "cannot be blank" in result.output
    saved = config.load_config()
    assert saved["url"] == "https://asr.test"
    assert saved["client"] == {"asr_model": "custom"}


def test_missing_device_requires_explicit_choice(monkeypatch):
    config.save_config({"server": {"device": "ROCm1"}})
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/llama-server")
    monkeypatch.setattr(cli, "available_devices", lambda *args: {"CPU": "none", "GPU": "ROCm0"})
    result = run_editor("s", "", "2")
    assert result.exit_code == 0, result.output
    assert "unavailable" in result.output
    assert config.load_config()["server"]["device"] == "ROCm0"


def test_advanced_edit_and_llama_pair(monkeypatch, tmp_path):
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    monkeypatch.setattr(cli, "available_devices", lambda *args: {"CPU": "none"})
    result = run_editor("4", "3", "3", "/bin/server", "6", "1", "0", "9100", "2", "0",
                        "4", str(tmp_path), "", "s", "1")
    assert result.exit_code == 0, result.output
    saved = config.load_config()["server"]
    assert saved["model"] == str(tmp_path / cli.MODEL_NAME_0_6B)
    assert saved["mmproj"] == str(tmp_path / cli.MMPROJ_NAME_0_6B)
    assert saved["port"] == 9100 and saved["idle_seconds"] == 0
    assert saved["server_bin"] == "/bin/server"


def test_audio_backend_discovery(monkeypatch):
    run = Mock(return_value=SimpleNamespace(stdout='available_devices=3\nCPU:0 "CPU" [CPU]\nCUDA:0 "GPU" [GPU]\nCUDA:1 "GPU" [GPU]\n', stderr=""))
    monkeypatch.setattr(cli.subprocess, "run", run)
    assert list(cli.available_devices("/custom/audiocpp_server", "audio.cpp").values()) == [("cpu", 0), ("cuda", 0), ("cuda", 1)]
    run.assert_called_once_with(
        ["/custom/audiocpp_server", "--list-devices"],
        capture_output=True, text=True, check=True, timeout=10,
    )


def test_audio_backend_discovery_empty(monkeypatch):
    monkeypatch.setattr(cli.subprocess, "run", Mock(return_value=SimpleNamespace(stdout="", stderr="")))
    with pytest.raises(ValueError, match="No devices found"):
        cli.available_devices("audiocpp_server", "audio.cpp")


def test_terminal_backend_cancel_does_not_save():
    result = subprocess.run([sys.executable, "-m", "wayasr", "config", "init"],
                            input="2\n", capture_output=True, text=True, timeout=5)
    assert result.returncode != 0 and "Aborted" in result.stderr
    assert not config.config_path().exists()


def test_llama_auto_requires_a_matching_pair(tmp_path):
    (tmp_path / cli.MODEL_NAME).touch()
    (tmp_path / cli.MMPROJ_NAME_0_6B).touch()
    with pytest.raises(ValueError, match="matching"):
        cli.llama_files(tmp_path)
    (tmp_path / cli.MODEL_NAME_0_6B).touch()
    assert cli.llama_files(tmp_path) == (tmp_path / cli.MODEL_NAME_0_6B, tmp_path / cli.MMPROJ_NAME_0_6B)
    (tmp_path / cli.MMPROJ_NAME).touch()
    assert cli.llama_files(tmp_path) == (tmp_path / cli.MODEL_NAME, tmp_path / cli.MMPROJ_NAME)
    assert cli.llama_files(tmp_path, tmp_path / cli.MODEL_NAME_0_6B)[1] == tmp_path / cli.MMPROJ_NAME_0_6B


def test_cancel_declined_keeps_draft_and_review_does_not_save():
    config.save_config({"url": "http://initial"})
    result = run_editor("3", "http://changed", "q", "n", "", "s")
    assert result.exit_code == 0, result.output
    assert result.output.count("http://changed") >= 3
    assert config.load_config()["url"] == "http://changed"


def run_menu(monkeypatch, *keys):
    from contextlib import nullcontext

    from get_rich import base_control
    from wayasr import config_ui

    pending = list(keys)
    reader = SimpleNamespace(read_key=lambda: pending.pop(0))
    monkeypatch.setattr(config_ui, "interactive", lambda: True)
    monkeypatch.setattr(base_control, "get_key_reader", lambda: nullcontext(reader))
    result = CliRunner().invoke(cli.main, ["config", "init"], catch_exceptions=False)
    assert not pending, result.output
    return result


def test_menu_model_change_and_focus_after_escape(monkeypatch):
    config.save_config({"backend": "audio.cpp", "server": {"audio_backend": "hip", "audio_device": 0}})
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/audiocpp_server")
    monkeypatch.setattr(cli, "available_devices", lambda *args: {"GPU [HIP]": ("hip", 0)})
    result = run_menu(monkeypatch, "DOWN_ARROW", "DOWN_ARROW", "DOWN_ARROW", "ENTER", "DOWN_ARROW", "ESC",
                      "ENTER", "DOWN_ARROW", "ENTER", "END", "UP_ARROW", "ENTER")
    assert result.exit_code == 0, result.output
    assert config.load_config()["server"]["asr_path"] == cli.AUDIO_ASR_MODEL_0_6B


def test_menu_advanced_validation_and_back(monkeypatch):
    config.save_config({"server": {"device": "none"}})
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/llama-server")
    monkeypatch.setattr(cli, "available_devices", lambda *args: {"CPU": "none"})
    result = run_menu(monkeypatch, "END", "UP_ARROW", "UP_ARROW", "ENTER", "ENTER",
                      "CTRL_U", "0", "ENTER", "CTRL_U", *"9050", "ENTER", "ESC", "DOWN_ARROW", "ENTER")
    assert result.exit_code == 0, result.output
    assert config.load_config()["server"]["port"] == 9050


def test_menu_remote_url_and_discard_confirmation(monkeypatch):
    config.save_config({"url": "https://old.test"})
    before = config.config_path().read_bytes()
    result = run_menu(monkeypatch, "DOWN_ARROW", "DOWN_ARROW", "ENTER", "CTRL_U", *"https://new.test",
                      "ENTER", "ESC", "ENTER", "ESC", "RIGHT_ARROW", "ENTER")
    assert result.exit_code == 0, result.output
    assert "Cancelled" in result.output
    assert config.config_path().read_bytes() == before


def test_menu_interrupt_during_edit(monkeypatch):
    result = run_menu(monkeypatch, "ENTER", "DOWN_ARROW", "ENTER", "CTRL_C")
    assert result.exit_code != 0
    assert not config.config_path().exists()


def test_missing_executable_offers_picker_on_switch(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    binary = tmp_path / "custom audio server"
    binary.touch(mode=0o755)
    devices = Mock(return_value={"CPU": ("cpu", 0)})
    monkeypatch.setattr(cli, "available_devices", devices)
    result = run_menu(monkeypatch, "DOWN_ARROW", "ENTER", "DOWN_ARROW", "ENTER",
                      "DOWN_ARROW", "ENTER", "ENTER", "END", "UP_ARROW", "ENTER", "ENTER")
    assert result.exit_code == 0, result.output
    assert config.load_config()["server"]["server_bin"] == str(binary)
    devices.assert_called_once_with(str(binary), "audio.cpp")


def test_missing_executable_can_be_typed_or_cancelled(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    binary = tmp_path / "custom"
    binary.touch(mode=0o755)
    monkeypatch.setattr(cli, "available_devices", lambda *args: {"CPU": ("cpu", 0)})
    result = run_menu(monkeypatch, "DOWN_ARROW", "ENTER", "DOWN_ARROW", "ENTER", "ESC",
                      "ENTER", "ENTER", "CTRL_U", *"custom", "ENTER", "END", "UP_ARROW", "ENTER", "ENTER")
    assert result.exit_code == 0, result.output
    assert config.load_config()["server"]["server_bin"] == str(binary)


def test_local_backend_settings_survive_switches_and_restarts(monkeypatch):
    audio = {"server_bin": "/custom/audio", "audio_backend": "hip", "audio_device": 1,
             "port": 29487, "idle_seconds": 120, "threads": 6, "lazy_load": False,
             "asr_path": cli.AUDIO_ASR_MODEL_0_6B}
    config.save_config({"server": audio, "backend": "audio.cpp", "live": {"fa": False},
                        "client": {"asr_model": "speech"}})
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    monkeypatch.setattr(cli, "available_devices", lambda _, backend: (
        {"GPU": ("hip", 1)} if backend == "audio.cpp" else {"GPU": "ROCm0"}))
    result = run_editor("2", "1", "3", "/custom/llama", "6", "3", "4", "5", "all", "6", "2", "", "s", "1")
    assert result.exit_code == 0, result.output
    llama = config.load_config()
    assert llama["server"]["gpu_layers"] == "all"
    assert llama["server"]["flash_attn"] == "on"
    assert llama["server"]["threads"] == 4
    assert llama["local_backends"]["audio.cpp"]["server"] == audio
    assert "client" not in llama and "live" not in llama
    result = run_editor("1", "2", "s")
    assert result.exit_code == 0, result.output
    assert set(config.load_config()["local_backends"]) == {"llama.cpp", "audio.cpp"}
    result = run_editor("2", "2", "1", "1", "s")
    assert result.exit_code == 0, result.output
    restored = config.load_config()
    assert restored["server"].items() >= audio.items()
    assert restored["client"] == {"asr_model": "speech"}
    assert restored["live"] == {"fa": False}
    assert restored["local_backends"] == {"llama.cpp": {"server": llama["server"]}}
    result = run_editor("2", "1", "s")
    assert result.exit_code == 0, result.output
    assert config.load_config()["server"] == llama["server"]


def test_missing_saved_program_does_not_use_path_replacement(monkeypatch, tmp_path):
    (tmp_path / "llama-server").touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    config.save_config({"server": {"server_bin": "/missing/llama-server"}})
    before = config.config_path().read_bytes()
    result = run_editor("s", "q")
    assert "Cannot run /missing/llama-server" in result.output
    assert config.config_path().read_bytes() == before


@pytest.mark.parametrize("settings", [
    {"local_backends": []}, {"local_backends": {"audio.cpp": {"server": []}}},
    {"local_backends": {"unknown": {"server": {}}}}, {"server": {"threads": 0}},
    {"server": {"lazy_load": "off"}}, {"server": {"server_bin": None}},
])
def test_invalid_startup_settings_are_reported(settings):
    config.save_config(settings)
    result = run_editor("q")
    assert result.exit_code == 1 and str(config.config_path()) in result.output

import threading
from unittest.mock import Mock

from click.testing import CliRunner
import pytest

from wayasr import cli, diagnostics, live


def test_info_logs_late_preview_on_stdout(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("WAYASR_LOG", "INFO")
    entered, release = threading.Event(), threading.Event()

    def transcribe(audio):
        if len(audio) == 1024:
            entered.set()
            assert release.wait(5)
            return "过期的预览"
        return "最终字幕。"

    client, desktop = Mock(), Mock()
    client.transcribe.side_effect = transcribe
    with diagnostics.live_logging():
        worker = live.TranscriptionWorker(client, overlay=desktop)
        try:
            worker.submit(bytes(1024), 0)
            assert entered.wait(5)
            worker.submit(bytes(2048), 0, final=True)
        finally:
            release.set()
            worker.close()
    content, err = capsys.readouterr()
    assert not err
    assert not (tmp_path / "user-state").exists()
    assert "submit segment=0 frames=1" in content
    assert "asr-inference" in content and "wait_ms=" in content and "elapsed_ms=" in content
    assert "drop preview segment=0 reason=stale" in content
    assert "result segment=0 frames=2 final=True source=asr" in content
    assert "commit lines=1" in content
    assert "过期的预览" not in content
    assert content.count("最终字幕。") == 1
    desktop.sentence.assert_called_once_with("最终字幕。")


def test_live_log_text_opt_in_is_session_local(tmp_path, monkeypatch):
    def capture(args):
        live.SubtitleOutput(view=Mock()).update("隐私测试")

    monkeypatch.setattr(live.shutil, "which", lambda _: "/usr/bin/parec")
    monkeypatch.setattr(live, "capture", capture)
    for level in ("debug", "INFO", None):
        result = CliRunner().invoke(cli.main, ["live"], env={"WAYASR_LOG": level})
        assert result.exit_code == 0, result.output
        if level is None:
            assert not result.output
        else:
            assert result.stdout.count("session started") == 1
            assert result.stdout.count("session stopped") == 1
            assert result.stdout.count("preview stable=0") == 1
            assert ("隐私测试" in result.stdout) == (level == "debug")
    assert not (tmp_path / "user-state").exists()


def test_invalid_log_mode_stops_before_capture(monkeypatch):
    capture = Mock()
    monkeypatch.setattr(live, "capture", capture)
    result = CliRunner().invoke(cli.main, ["live"], env={"WAYASR_LOG": "typo"})
    assert result.exit_code == 1
    assert "WAYASR_LOG must be DEBUG" in result.output
    capture.assert_not_called()


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
def test_alignment_failure_respects_stdout_level(level, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WAYASR_LOG", level)
    aligner = Mock()
    aligner.cut.side_effect = ValueError("invalid timestamps for private word")
    with diagnostics.live_logging():
        worker = live.TranscriptionWorker(Mock(), view=Mock(), aligner=aligner)
        try:
            worker.request_cut(bytes(1024 * 170), "第一句。后文", 0, (0, "第一句。其他"))
        finally:
            worker.close()
    out, err = capsys.readouterr()
    assert not err
    assert ("WARNING wayasr.live" in out) == (level in ("DEBUG", "INFO", "WARNING"))
    assert ("private word" in out) == (level == "DEBUG")
    assert ("Traceback" in out) == (level == "DEBUG")
    assert not (tmp_path / "user-state").exists()


def test_plain_previews_leave_diagnostics_on_separate_lines(monkeypatch, capsys):
    monkeypatch.setenv("WAYASR_LOG", "INFO")
    with diagnostics.live_logging():
        output = live.SubtitleOutput()
        output.update("预览")
        output.update("完成。", final=True)
    out, err = capsys.readouterr()
    assert not err
    assert "\r" not in out
    assert "预览" in out.splitlines()
    assert "完成。" in out.splitlines()

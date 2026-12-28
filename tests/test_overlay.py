import sys
from types import SimpleNamespace
from unittest.mock import Mock

from click.testing import CliRunner
import pytest

from wayasr import cli, config, live, overlay


@pytest.fixture
def controller(monkeypatch):
    controller = Mock()
    factory = Mock(return_value=controller)
    monkeypatch.setitem(sys.modules, "asslayer", SimpleNamespace(ApplicationController=factory))
    monkeypatch.setattr(overlay, "sys", SimpleNamespace(platform="linux", version_info=(3, 14)))
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-test")
    monkeypatch.setattr(overlay, "time", SimpleNamespace(monotonic=lambda: 12.345))
    return controller, factory


def test_overlay_controller_lifecycle(controller):
    ctrl, factory = controller
    with overlay.WaylandOverlay(font_size=48, duration=60):
        factory.assert_called_once_with(namespace="wayasr")
        ctrl.start.assert_called_once()
        assert "Style: Default,sans-serif,48," in ctrl.set_ass_input.call_args.args[0]
        ctrl.set_status.assert_called_once_with(paused=False, hidden=False, locked=True,
                                               target_fps=30, start_time_ms=12345)
    ctrl.stop.assert_called_once()
    ctrl.join.assert_called_once()


def test_overlay_wraps_within_half_the_reference_width():
    header = overlay.ASS_HEADER.format(font_size=42)
    assert "PlayResX: 1920" in header
    assert "WrapStyle: 2" in header
    assert ",2,480,480,64,1\n" in header


@pytest.mark.parametrize("character", ["中", "W"])
def test_ass_text_inserts_hard_breaks_without_whitespace(character):
    assert overlay.ass_text(character * 45) == character * 22 + r"\N" + character * 22 + r"\N" + character


def test_ass_text_counts_stable_and_pending_as_one_line():
    text = overlay.ass_text("中" * 20, "文" * 5)
    assert text == "中" * 20 + r"{\c&HAAAAAA&}" + "文" * 2 + r"\N" + "文" * 3


def test_ass_text_keeps_combining_marks_and_existing_line_breaks():
    assert overlay.ass_text("e\u0301" * 23) == "e\u0301" * 22 + r"\N" + "e\u0301"
    assert overlay.ass_text("中" * 22 + "\r\n" + "文" * 22) == "中" * 22 + r"\N" + "文" * 22


def test_font_size_controls_hard_breaks_in_all_caption_paths(controller):
    ctrl, _ = controller
    view = overlay.WaylandOverlay(font_size=48)
    view.partial("中" * 21)
    assert "中" * 20 + r"\N中" in ctrl.set_ass_input.call_args.args[0]
    view.sentence("文" * 21)
    assert "文" * 20 + r"\N文" in ctrl.set_ass_input.call_args.args[0]
    view.partial("")
    assert "文" * 20 + r"\N文" in ctrl.set_ass_input.call_args.args[0]


def test_overlay_stable_pending_final_and_expiry(controller):
    ctrl, _ = controller
    view = overlay.WaylandOverlay(duration=8)
    view.partial("稳定", "待确认")
    content = ctrl.set_ass_input.call_args.args[0]
    assert r"稳定{\c&HAAAAAA&}待确认" in content
    assert "0:00:08.00" in content
    ctrl.set_status.assert_not_called()
    view.sentence("最终结果。")
    view.partial("")
    assert ctrl.set_ass_input.call_count == 2
    content = ctrl.set_ass_input.call_args.args[0]
    assert "最终结果。" in content
    assert "待确认" not in content
    assert r"{\c&HAAAAAA&}" not in content


def test_overlay_uses_a_single_clock_across_expiry(controller, monkeypatch):
    ctrl, _ = controller
    with overlay.WaylandOverlay(duration=8) as view:
        view.sentence("旧字幕。")
        monkeypatch.setattr(overlay.time, "monotonic", lambda: 12.345 + 3599.5)
        view.partial("")
        assert ctrl.set_ass_input.call_count == 2  # header and first caption
        view.partial("新字幕")
        assert "0:00:00.00,1:00:07.50," in ctrl.set_ass_input.call_args.args[0]
        view.partial("新字幕")
        assert ctrl.set_ass_input.call_count == 3
        ctrl.set_status.assert_called_once()


def test_overlay_submits_only_the_retained_tail_on_alignment(controller, capsys):
    ctrl, _ = controller
    output = live.SubtitleOutput(overlay=overlay.WaylandOverlay())
    output.update("第一句。第二句。后文还在说")
    ctrl.reset_mock()
    output.update("第一句。第二句。", final=True, end=False, preserve_tail=True)
    ctrl.set_ass_input.assert_called_once()
    content = ctrl.set_ass_input.call_args.args[0]
    assert "后文还在说" in content
    assert "第一句" not in content and "第二句" not in content
    assert capsys.readouterr().out == "第一句。\n第二句。\n"


def test_empty_preview_and_flush_never_restore_an_older_sentence(controller):
    ctrl, _ = controller
    desktop = overlay.WaylandOverlay()
    output = live.SubtitleOutput(overlay=desktop)
    output.update("旧字幕。上一句。", final=True)
    ctrl.set_ass_input.assert_called_once()
    assert "上一句。" in ctrl.set_ass_input.call_args.args[0]
    output.update("新的预览")
    ctrl.reset_mock()
    output.update("")
    output.flush()
    ctrl.set_ass_input.assert_called_once_with(desktop.header)


def test_overlap_only_preview_does_not_restart_last_caption(controller):
    ctrl, _ = controller
    output = live.SubtitleOutput(overlay=overlay.WaylandOverlay())
    output.update("今天天气晴朗。", final=True)
    output.update("天气晴朗", overlap=16)
    output.update("天气晴朗", overlap=16, final=True)
    output.flush()
    ctrl.set_ass_input.assert_called_once()


def test_overlay_text_cannot_inject_ass_events_or_tags(controller):
    ctrl, _ = controller
    view = overlay.WaylandOverlay()
    view.sentence("{\\pos(0,0)}\\N\r\nDialogue: fake\x00")
    content = ctrl.set_ass_input.call_args.args[0]
    assert "｛＼pos(0,0)｝＼N" in content
    assert r"\NDialogue: fake" in content
    assert "\x00" not in content
    assert len([line for line in content.splitlines() if line.startswith("Dialogue:")]) == 1


def test_overlay_start_failure_closes_controller(controller):
    ctrl, _ = controller
    ctrl.start.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        with overlay.WaylandOverlay():
            pytest.fail("Controller must not start")
    ctrl.stop.assert_called_once()
    ctrl.join.assert_called_once()


@pytest.mark.parametrize("platform,version", [("linux", (3, 12)), ("darwin", (3, 14))])
def test_overlay_rejects_unsupported_runtime(controller, monkeypatch, platform, version):
    _, factory = controller
    monkeypatch.setattr(overlay, "sys", SimpleNamespace(platform=platform, version_info=version))
    with pytest.raises(ValueError, match="Linux and Python 3.14"):
        overlay.WaylandOverlay()
    factory.assert_not_called()


def test_overlay_requires_wayland_session(controller, monkeypatch):
    _, factory = controller
    monkeypatch.delenv("WAYLAND_DISPLAY")
    with pytest.raises(ValueError, match="WAYLAND_DISPLAY"):
        overlay.WaylandOverlay()
    factory.assert_not_called()


def test_missing_asslayer_is_actionable(controller, monkeypatch):
    monkeypatch.setitem(sys.modules, "asslayer", None)
    with pytest.raises(ValueError, match="live,wayland"):
        overlay.WaylandOverlay()


def test_subtitles_are_sent_to_both_views():
    tui, desktop = Mock(), Mock()
    output = live.SubtitleOutput(tui, desktop)
    output.update("你好世界")
    output.update("你好朋友")
    output.update("最终结果。", final=True)
    for sink in (tui, desktop):
        sink.partial.assert_any_call("你好", "朋友")
        sink.sentence.assert_called_once_with("最终结果。")
    tui.partial.assert_called_with("")
    assert desktop.partial.call_count == 2


def test_worker_sends_final_to_overlay_and_keeps_terminal_output(capsys):
    client, desktop = Mock(), Mock()
    client.transcribe.return_value = "最终结果。"
    worker = live.TranscriptionWorker(client, overlay=desktop)
    worker.submit(b"\x00\x00" * 512, 0, final=True)
    worker.close()
    desktop.sentence.assert_called_once_with("最终结果。")
    assert capsys.readouterr().out == "最终结果。\n"
    client.close.assert_called_once()


def test_overlay_prints_only_completed_lines(capsys):
    desktop = Mock()
    output = live.SubtitleOutput(overlay=desktop)
    output.update("第一句。后文")
    output.update("第一句。后文还在说")
    assert capsys.readouterr().out == ""
    desktop.partial.assert_called_with("第一句。后文", "还在说")
    output.update("第一句。", final=True, end=False, preserve_tail=True)
    assert capsys.readouterr().out == "第一句。\n"
    desktop.partial.assert_called_with("后文还在说")
    output.update("后文还在说话")
    assert capsys.readouterr().out == ""
    output.update("后文说完了。尚未结束", final=True, end=False)
    assert capsys.readouterr().out == "后文说完了。\n"
    output.flush()
    assert capsys.readouterr().out == "尚未结束\n"


def test_overlay_capture_skips_tui_even_on_a_terminal(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", Mock())
    monkeypatch.setitem(sys.modules, "wayasr.vad", SimpleNamespace(SileroVAD=Mock()))
    monkeypatch.setattr(live.sys.stdout, "isatty", lambda: True)
    factory = Mock(side_effect=AssertionError("Overlay must not start the TUI"))
    monkeypatch.setitem(sys.modules, "wayasr.tui", SimpleNamespace(ASRView=factory))
    client, proc, worker = Mock(url="http://localhost:8087"), Mock(), Mock()
    proc.stdout.read.return_value = b""
    monkeypatch.setattr(live, "create_client", lambda *args: client)
    monkeypatch.setattr(live.subprocess, "Popen", lambda *args, **kwargs: proc)
    worker_factory = Mock(return_value=worker)
    monkeypatch.setattr(live, "TranscriptionWorker", worker_factory)
    desktop = Mock()
    args = SimpleNamespace(plain=False, url="http://localhost:8087", language=None,
                           timeout=120, source="test-source", max_segment=10, partial_interval=1)
    live.capture(args, desktop)
    factory.assert_not_called()
    worker_factory.assert_called_once_with(client, view=None, overlay=desktop, aligner=None)
    worker.close.assert_called_once()


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_capture_failure_closes_overlay(controller, monkeypatch, error):
    ctrl, _ = controller
    monkeypatch.setattr(live.shutil, "which", lambda name: "/usr/bin/parec")
    capture = Mock(side_effect=error("capture failed"))
    monkeypatch.setattr(live, "capture", capture)
    args = SimpleNamespace(partial_interval=1, max_segment=15, overlay=True,
                           overlay_font_size=42, overlay_duration=8)
    with pytest.raises(error, match="capture failed"):
        live.run(args)
    capture.assert_called_once()
    ctrl.stop.assert_called_once()
    ctrl.join.assert_called_once()


def test_terminal_capture_does_not_construct_overlay(monkeypatch):
    monkeypatch.setattr(live.shutil, "which", lambda name: "/usr/bin/parec")
    factory = Mock(side_effect=AssertionError("Overlay must remain optional"))
    monkeypatch.setattr(overlay, "WaylandOverlay", factory)
    capture = Mock()
    monkeypatch.setattr(live, "capture", capture)
    args = SimpleNamespace(partial_interval=1, max_segment=15, overlay=False)
    live.run(args)
    capture.assert_called_once_with(args)
    factory.assert_not_called()


def test_overlay_cli_defaults_and_overrides(monkeypatch):
    config.save_config({"live": {"overlay": True, "overlay_font_size": 48, "overlay_duration": 10}})
    run = Mock()
    monkeypatch.setattr(live, "run", run)
    runner = CliRunner()
    result = runner.invoke(cli.main, ["live"])
    assert result.exit_code == 0, result.output
    args = run.call_args.args[0]
    assert (args.overlay, args.overlay_font_size, args.overlay_duration) == (False, 48, 10)
    result = runner.invoke(cli.main, ["live", "--no-overlay"])
    assert result.exit_code == 0, result.output
    assert run.call_args.args[0].overlay is False
    result = runner.invoke(cli.main, ["live", "--overlay-font-size", "0"])
    assert result.exit_code == 2

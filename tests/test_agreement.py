from unittest.mock import Mock
import threading

import pytest

from wayasr.agreement import agreed_words, cut_prefix, keep_confirmed
from wayasr.live import AlignedCut, AudioSegmenter, SubtitleOutput, TranscriptionWorker


@pytest.mark.parametrize("previous,current,expected", [
    ("今天安装了 Qwen3", "今天安装了 Qwen3-ASR", "今天安装了"),
    ("打开 GitHub", "打开 Git", "打开"),
    ("试试 C++", "试试 C#", "试试"),
    ("版本 3.14", "版本 3.15", "版本"),
    ("我想试试 VS Code。", "我想试试 VS Code，看看", "我想试试 VS Code"),
    ("说完了吗", "说完了么", "说完了"),
    ("hello world", "hello world again", "hello world"),
])
def test_agreement_does_not_split_a_word(previous, current, expected):
    assert agreed_words(previous, current) == expected


def test_confirmed_prefix_survives_an_insertion_and_shorter_preview():
    view = Mock()
    output = SubtitleOutput(view)
    output.update("我用 GitHub 下载")
    output.update("我用 GitHub 安装")
    view.partial.assert_called_with("我用 GitHub", " 安装")
    output.update("我在用 github 安装软件")
    view.partial.assert_called_with("我用 GitHub 安装", "软件")
    output.update("我用")
    view.partial.assert_called_with("我用 GitHub 安装", "")
    output.update("我在用 GitHub 安装插件。", final=True)
    view.sentence.assert_called_once_with("我用 GitHub 安装插件。")


def test_confirmed_prefix_is_not_attached_to_unrelated_final():
    assert keep_confirmed("试试", "新的内容", final=True) == "新的内容"


def test_cut_policy_prefers_sentences_and_keeps_clauses_until_near_limit():
    previous = "昨天开始。今天，正在"
    current = "昨天开始。今天，准备"
    assert cut_prefix(previous, current, True) == "昨天开始。"
    assert cut_prefix("今天，正在", "今天，准备", False) == ""
    assert cut_prefix("今天，正在", "今天，准备", True) == "今天，"
    assert cut_prefix("今天正在安装", "今天正在检查", True) == "今天正在"
    assert cut_prefix("3.14 is", "3.14 was", False) == ""


def test_no_punctuation_uses_alignment_only_under_pressure():
    aligner = Mock()
    aligner.cut.return_value = 120
    worker = TranscriptionWorker(Mock(), view=Mock(), aligner=aligner)
    audio = b"aa" * 512 * 260
    try:
        args = audio, "正在打开 VS Code 准备", 0, (0, "正在打开 VS Code 测试")
        worker.request_cut(*args)
        assert worker.take_cut(0) is None
        aligner.cut.assert_not_called()
        worker.request_cut(*args, near_limit=True)
        assert worker.take_cut(0) == AlignedCut(120, "正在打开 VS Code")
    finally:
        worker.close()


def test_alignment_must_leave_audio_for_unconfirmed_tail(monkeypatch):
    failure = Mock()
    monkeypatch.setattr("wayasr.live.log_alignment_failure", failure)
    aligner = Mock()
    aligner.cut.return_value = 160
    worker = TranscriptionWorker(Mock(), view=Mock(), aligner=aligner)
    try:
        worker.request_cut(b"aa" * 512 * 160, "第一句。后文", 0, (0, "第一句。其他"))
        assert worker.take_cut(0) is None
        failure.assert_called_once()
    finally:
        worker.close()


def test_revised_preview_invalidates_queued_alignment():
    worker = TranscriptionWorker(Mock(), view=Mock())
    try:
        worker.cuts.put((0, AlignedCut(60, "原来。")))
        worker.previous_partial = (0, "原来的文字。")
        assert worker.take_cut(0) is None
    finally:
        worker.close()


def test_unpunctuated_hard_cuts_publish_before_shutdown():
    ready = threading.Event()
    view, client = Mock(), Mock()
    client.transcribe.return_value = "没有停顿也没有句号"
    view.sentence.side_effect = lambda text: ready.set()
    worker = TranscriptionWorker(client, view=view)
    try:
        worker.submit(b"aa" * 512 * 312, 0, final=True, end=False)
        assert ready.wait(3)
    finally:
        worker.close()
    view.sentence.assert_called_once_with("没有停顿也没有句号")


def test_long_continuous_speech_is_bounded_without_losing_frames():
    segmenter = AudioSegmenter(312)
    frames = [i.to_bytes(2, "little") for i in range(3000)]
    consumed = []
    for frame in frames:
        result = segmenter.push(frame, True)
        assert len(segmenter.frames) < 312
        if result:
            audio, overlap, _ = result
            consumed.append(audio[2 * overlap:])
    audio, overlap, _ = segmenter.finish()
    consumed.append(audio[2 * overlap:])
    assert b"".join(consumed) == b"".join(frames)


def test_case_changes_do_not_repeat_overlapped_words_or_hide_real_repetition():
    view = Mock()
    output = SubtitleOutput(view)
    output.update("The report for the day.", final=True)
    output.update("For the day, next.", final=True, overlap=16)
    output.update("Next.", final=True)
    assert [c.args[0] for c in view.sentence.call_args_list] == ["The report for the day.", "next.", "Next."]


@pytest.mark.parametrize("same_audio", [True, False])
def test_stable_preview_reused_only_for_identical_audio(same_audio):
    client, view = Mock(), Mock()
    client.transcribe.return_value = "已完成。"
    ready = threading.Event()
    view.partial.side_effect = lambda *args: ready.set()
    worker = TranscriptionWorker(client, view=view)
    try:
        for n in [156, 180]:
            ready.clear()
            worker.submit(b"aa" * 512 * n, 0)
            assert ready.wait(3)
        worker.submit((b"aa" if same_audio else b"bb") * 512 * 180, 0, final=True)
    finally:
        worker.close()
    assert client.transcribe.call_count == (2 if same_audio else 3)
    view.sentence.assert_called_once_with("已完成。")


def test_spacing_revision_consumes_the_entire_technical_name():
    assert keep_confirmed("安装 GitHub", "安装 Git Hub 后重启") == "安装 GitHub 后重启"
    assert keep_confirmed("打开 VS Code", "打开 VSCode 继续") == "打开 VS Code 继续"


def test_decimal_point_must_be_a_boundary_in_both_previews():
    assert cut_prefix("version 3.14", "version 3.", False) == ""


def test_aligned_clause_is_published_without_waiting_for_a_period():
    view = Mock()
    output = SubtitleOutput(view)
    output.update("打开编辑器，输入命令")
    output.update("打开编辑器，输入命令然后", final=False)
    output.update("打开编辑器，", final=True, end=False, preserve_tail=True)
    view.sentence.assert_called_once_with("打开编辑器，")
    view.partial.assert_called_with("输入命令然后")
    output.update("输入命令继续")
    view.partial.assert_called_with("输入命令", "继续")


def test_failed_final_does_not_freeze_text_into_the_next_segment():
    client, view = Mock(), Mock()
    client.transcribe.side_effect = ["安装插件", "安装软件", RuntimeError("offline"), "安静下来。"]
    ready = threading.Event()
    view.partial.side_effect = lambda *args: ready.set()
    worker = TranscriptionWorker(client, view=view)
    try:
        for n in [32, 64]:
            ready.clear()
            worker.submit(b"aa" * 512 * n, 0)
            assert ready.wait(3)
        worker.submit(b"aa" * 512 * 100, 0, final=True)
        worker.submit(b"bb" * 512 * 100, 1, final=True)
    finally:
        worker.close()
    view.show_error.assert_called_once()
    view.sentence.assert_called_once_with("安静下来。")

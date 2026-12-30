import logging
import os
import sys
import time
import unicodedata


logger = logging.getLogger(__name__)


PENDING_COLOR = r"{\c&HAAAAAA&}"
PREVIEW_MS = 250
FINAL_HOLD_MS = 750

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,sans-serif,{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,7,480,480,{top},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ass_text(text, pending="", max_chars=22):
    output = []
    column = 0
    for part, color in ((text, ""), (pending, PENDING_COLOR)):
        if not part:
            continue
        if color:
            output.append(color)
        part = (part.replace("\\", "＼").replace("{", "｛").replace("}", "｝")
                .replace("\r\n", "\n").replace("\r", "\n")
                .replace("\t", " ").replace("\x00", ""))
        for character in part:
            if character == "\n":
                output.append(r"\N")
                column = 0
                continue
            if unicodedata.category(character) not in ("Mn", "Me", "Cf"):
                if column >= max_chars:
                    output.append(r"\N")
                    column = 0
                column += 1
            output.append(character)
    return "".join(output)


class CaptionWindow:
    """Keep the last two rows anchored across revisions and audio cuts."""

    def __init__(self, max_chars):
        self.max_chars = max_chars
        self.context = ""
        self.previous = []
        self.first = 0

    def commit_prefix(self, prefix):
        # An aligned cut moves the ASR window, not the reader's position.
        # Keep at most two rows of context even during continuous speech.
        rows = ass_text(self.context + prefix, max_chars=self.max_chars).split(r"\N")
        self.context = "\n".join(rows[-2:])
        dropped = max(0, len(rows) - 2)
        self.previous = self.previous[dropped:]
        self.first = max(0, self.first - dropped)

    def layout(self, stable, pending="", *, final=False):
        rows = ass_text(self.context + stable, pending, self.max_chars).split(r"\N")
        plain = [row.replace(PENDING_COLOR, "") for row in rows]
        common = 0
        for old, new in zip(self.previous, plain):
            if old != new:
                break
            common += 1

        # Scroll only on overflow. A shorter revision must not push the
        # current row back down unless the scrolled text itself changed.
        first = max(0, len(rows) - 2)
        if final:
            # A final can arrive without previews. Page through unseen rows
            # instead of throwing away everything except the last two.
            first = min(first, common)
        if self.first <= common and self.first < len(rows):
            first = max(first, self.first)
        self.previous = plain
        self.first = first
        visible = r"\N".join(rows[first:])
        if any(PENDING_COLOR in row for row in rows[:first]):
            visible = PENDING_COLOR + visible
        return visible


def ass_time(centiseconds):
    seconds, cs = divmod(centiseconds, 100)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{seconds:02d}.{cs:02d}"


class WaylandOverlay:
    def __init__(self, font_size=42, duration=8):
        if sys.platform != "linux" or sys.version_info < (3, 14):
            raise ValueError("Wayland overlay requires Linux and Python 3.14+")
        if not os.environ.get("WAYLAND_DISPLAY"):
            raise ValueError("Wayland overlay requires a running Wayland session (WAYLAND_DISPLAY)")
        if not 12 <= font_size <= 120 or not 1 <= duration <= 60:
            raise ValueError("Overlay font size must be 12–120; duration must be 1–60 seconds")
        try:
            from asslayer import ApplicationController
        except ImportError as error:
            raise ValueError(f"Cannot load asslayer; install '.[live,wayland]' and its native libraries: {error}") from error

        self.controller = ApplicationController(namespace="wayasr")
        self.header = ASS_HEADER.format(font_size=font_size, top=1080 - 64 - 2 * font_size)
        self.max_chars = max(1, 960 // font_size)
        self.duration = duration
        self.start_ms = int(time.monotonic() * 1000)
        self.window = CaptionWindow(self.max_chars)
        self.preview = ""
        self.queued = None
        self.next_ms = 0

    def __enter__(self):
        try:
            self.controller.set_ass_input(self.header)
            self.controller.set_status(paused=False, hidden=False, locked=True, target_fps=30,
                                       start_time_ms=self.start_ms)
            self.controller.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            self.controller.stop()
        finally:
            self.controller.join()

    def partial(self, stable, pending="", *, committed=""):
        if committed:
            self.window.commit_prefix(committed)
        if not stable and not pending:
            self.queued = None
            self.window = CaptionWindow(self.max_chars)
            if self.preview:
                self.render("")
                self.preview = ""
            return
        self.queued = stable, pending
        self.tick()

    def tick(self):
        # Capture also ticks during silence, so the last preview in a burst
        # gets displayed even if recognition produces no further results.
        if not self.preview and self.queued is None:
            return
        now = int(time.monotonic() * 1000)
        if now < self.next_ms:
            return
        # Stay on the original cadence despite 32 ms capture frames. Skip
        # missed ticks instead of rapidly replaying obsolete hypotheses.
        if self.preview:
            self.next_ms += ((now - self.next_ms) // PREVIEW_MS + 1) * PREVIEW_MS
        else:
            self.next_ms = now + PREVIEW_MS
        if self.queued is None:
            return
        text = self.window.layout(*self.queued)
        self.queued = None
        if text == self.preview:
            logger.info("overlay skip reason=unchanged")
            return
        self.render(text)
        self.preview = text

    def sentence(self, text):
        self.queued = None
        self.render(self.window.layout(text, final=True))
        self.window = CaptionWindow(self.max_chars)
        self.preview = ""
        self.next_ms = int(time.monotonic() * 1000) + FINAL_HOLD_MS

    def render(self, text):
        content = self.header
        end = None
        if text:
            # Keep one playback clock. Sending a separate clock reset can
            # leave the renderer with new content and the previous expiry.
            elapsed_ms = int(time.monotonic() * 1000) - self.start_ms
            rows = text.split(r"\N")
            pages = (len(rows) + 1) // 2
            start = "0:00:00.00"
            for page in range(1, pages + 1):
                end = ass_time(elapsed_ms // 10 + self.duration * 100 * page // pages)
                caption = r"\N".join(rows[2 * page - 2:2 * page])
                content += f"Dialogue: 0,{start},{end},Default,,0,0,0,,{caption}\n"
                start = end
        self.controller.set_ass_input(content)
        logger.info("overlay submit expires=%s", end)
        logger.debug("overlay ass=%r", text)

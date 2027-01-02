"""
A flet control which is a terminal pane.

The terminal pane runs a shell (``bash`` by default) on a pseudo-terminal
(PTY master/slave pair) and renders the shell output using a VT100 emulator
(``pyte``). Everything the user types is forwarded to the PTY master, so
interactive child processes of the shell (e.g. ``ssh``, ``less``, ``vim``)
inherit the same terminal and work as expected.

Input design
------------
Keyboard input is *focus scoped*: the terminal only receives keys while
keyboard focus is inside it. Clicking the terminal gives it focus; clicking
anywhere else (e.g. the chat pane) takes focus away.

- Printable text arrives through a hidden ``TextField``. The OS text input
  pipeline resolves Caps Lock, Shift, AltGr, dead keys and IME, and repeats
  characters while a key is held down. Each change is diffed against the
  previous field value, and only the newly inserted text is sent to the PTY.
- Non-printable keys (Enter, Backspace, arrows, Ctrl+letter, ...) come from
  a ``KeyboardListener`` that wraps the terminal. It reports key-down *and*
  key-repeat events, so holding Backspace or an arrow key repeats.

Selection
---------
Selection is implemented by the terminal itself, on the character grid (as
real terminal emulators do): drag with the mouse to select, double-click to
select a word. Ctrl+Shift+C / Ctrl+Shift+X copy the selection, and
Ctrl+Shift+V pastes the clipboard into the shell.

Installations:
pip install "ptyprocess; sys_platform != 'win32'" "pywinpty; sys_platform == 'win32'"
pip install pyte
pip install 'flet[all]'


Author: Asher Stern
Date: December 01, 2026
"""

import asyncio
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import flet as ft
import pyte
from wcwidth import wcwidth

try:
    from pyte import HistoryScreen
except ImportError:  # pragma: no cover - older pyte versions
    HistoryScreen = pyte.Screen

if sys.platform == "win32":
    from winpty import PtyProcess  # type: ignore
else:
    from ptyprocess import PtyProcess


_IS_WINDOWS = sys.platform == "win32"

# Mapping of pyte colour names to flet colours.
_PYTE_COLORS = {
    "black": ft.Colors.BLACK,
    "red": ft.Colors.RED_400,
    "green": ft.Colors.GREEN_400,
    "brown": ft.Colors.ORANGE_400,
    "blue": ft.Colors.BLUE_400,
    "magenta": ft.Colors.PURPLE_400,
    "cyan": ft.Colors.CYAN_400,
    "white": ft.Colors.WHITE70,
}
_DEFAULT_FG = ft.Colors.GREY_300
_DEFAULT_BG = ft.Colors.BLACK
_CURSOR_INACTIVE = ft.Colors.GREY_700
_SELECTION_FG = ft.Colors.WHITE
_SELECTION_BG = "#264f78"

# Key labels (as reported by flet's KeyboardListener) -> PTY byte sequences.
_SPECIAL_KEYS = {
    "Enter": b"\r",
    "Numpad Enter": b"\r",
    "Backspace": b"\x7f",
    "Tab": b"\t",
    "Escape": b"\x1b",
    "Delete": b"\x1b[3~",
    "Insert": b"\x1b[2~",
    "Home": b"\x1b[H",
    "End": b"\x1b[F",
    "Page Up": b"\x1b[5~",
    "Page Down": b"\x1b[6~",
    "Arrow Up": b"\x1b[A",
    "Arrow Down": b"\x1b[B",
    "Arrow Right": b"\x1b[C",
    "Arrow Left": b"\x1b[D",
    "F1": b"\x1bOP",
    "F2": b"\x1bOQ",
    "F3": b"\x1bOR",
    "F4": b"\x1bOS",
    "F5": b"\x1b[15~",
    "F6": b"\x1b[17~",
    "F7": b"\x1b[18~",
    "F8": b"\x1b[19~",
    "F9": b"\x1b[20~",
    "F10": b"\x1b[21~",
    "F11": b"\x1b[23~",
    "F12": b"\x1b[24~",
}

# Ctrl + arrow keys (word-wise movement in readline).
_CTRL_SPECIAL_KEYS = {
    "Arrow Up": b"\x1b[1;5A",
    "Arrow Down": b"\x1b[1;5B",
    "Arrow Right": b"\x1b[1;5C",
    "Arrow Left": b"\x1b[1;5D",
}

# Ctrl + punctuation -> control codes.
_CTRL_PUNCTUATION = {
    " ": b"\x00",
    "Space": b"\x00",
    "[": b"\x1b",
    "\\": b"\x1c",
    "]": b"\x1d",
    "/": b"\x1f",
}

_FONT_SIZE = 24
_LINE_HEIGHT_FACTOR = 1.25
_PANE_PADDING = 4
# Short enough to never be clipped by the pane's width (a clipped probe
# would report the pane's width instead of its natural width).
_PROBE_LENGTH = 10
# Initial estimates; replaced by real measurements once the probe text has
# been laid out (see _on_probe_size).
_EST_CHAR_WIDTH = _FONT_SIZE * 0.6
_EST_LINE_HEIGHT = _FONT_SIZE * _LINE_HEIGHT_FACTOR

# The hidden input field's text is cleared once it is longer than this and
# the user has been idle for _FIELD_RESET_IDLE seconds.
_FIELD_RESET_LENGTH = 256
_FIELD_RESET_IDLE = 1.5
# Tab moves keyboard focus to the next control (standard Flutter focus
# traversal). A blur this soon after Tab is undone by refocusing.
_TAB_REFOCUS_WINDOW = 0.6


def _pick_mono_font():
    """
    Returns a concrete monospaced font family for this platform. The
    generic "monospace" alias is not reliably resolved to a monospaced
    font, and the character grid (selection, rows/columns) requires one.
    """
    if sys.platform == "darwin":
        return "Menlo"
    if _IS_WINDOWS:
        return "Consolas"
    candidates = [
        "DejaVu Sans Mono", "Noto Sans Mono", "Liberation Mono",
        "Ubuntu Mono", "Noto Mono",
    ]
    try:
        installed = subprocess.run(
            ["fc-list", ":", "family"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        families = {
            name.strip()
            for line in installed.splitlines()
            for name in line.split(",")
        }
        for candidate in candidates:
            if candidate in families:
                return candidate
    except Exception:
        pass
    return "monospace"


_MONO_FONT = _pick_mono_font()

# capture_content_since() never returns more than this many characters;
# longer output is truncated keeping the head and the tail (see below).
_CAPTURE_MAX_CHARS = 50_000

# OSC 133;D = "shell prompt shown" (terminal shell-integration marker).
# Injected into bash via PROMPT_COMMAND (see _spawn_env); the reader
# strips it before feeding pyte and fires on_prompt instead.
_OSC133D_RE = re.compile(rb"\x1b\]133;D(?:\x07|\x1b\\)")
# Matches a possibly-incomplete OSC/escape prefix at a chunk's tail.
_PARTIAL_OSC_RE = re.compile(rb"\x1b\]?[0-9;]*[A-Za-z]?$")


class _TrackedScreen(HistoryScreen):
    """
    A HistoryScreen that counts how many lines have ever been committed
    to the scrollback (``history.top``). pyte's deque silently evicts the
    oldest lines once it is full, so ``len(history.top)`` alone cannot
    identify a position; this absolute counter can.
    """

    def __init__(self, *args, **kwargs):
        self.total_committed = 0
        super().__init__(*args, **kwargs)

    def index(self):
        # A line enters the scrollback only when the cursor sits on the
        # bottom margin (mirrors HistoryScreen.index's own condition).
        margins = self.margins
        bottom = margins.bottom if margins else self.lines - 1
        will_commit = self.cursor.y == bottom
        super().index()
        if will_commit:
            self.total_committed += 1

    def resize(self, lines=None, columns=None):
        # pyte shrinks a screen by dropping its top lines without moving
        # the cursor along with the text, so the shell then redraws its
        # prompt below the real one. Instead, drop the rows below the
        # cursor first, and scroll the rest into the scrollback.
        new_lines = lines or self.lines
        if new_lines < self.lines:
            excess = max(0, self.cursor.y - new_lines + 1)
            for y in range(excess):
                self.history.top.append(self.buffer[y])
            self.total_committed += excess
            kept = [self.buffer[y + excess] for y in range(new_lines)]
            self.buffer.clear()
            self.buffer.update(enumerate(kept))
            self.cursor.y -= excess
            self.lines = new_lines
            self.set_margins()
            self.dirty.update(range(new_lines))
        super().resize(new_lines, columns)


class TerminalMarker:
    """
    An opaque bookmark into the terminal's output, created by
    ``TerminalPane.set_marker()`` and consumed by
    ``TerminalPane.capture_content_since()``.
    """

    __slots__ = ("committed", "display")

    def __init__(self, committed, display):
        self.committed = committed  # absolute # of scrolled-off lines
        self.display = display      # snapshot of the visible screen text


def _render_line(line, columns):
    """Renders one pyte line (a char dict) to a plain string."""
    out = []
    is_wide_char = False
    for x in range(columns):
        if is_wide_char:  # second cell of a wide (CJK) char: a stub
            is_wide_char = False
            continue
        char = line[x].data
        is_wide_char = wcwidth(char[0]) == 2
        out.append(char)
    return "".join(out)


def _modifier_of(key: str):
    """Returns 'ctrl' / 'shift' / 'alt' / 'meta' for modifier keys."""
    k = key.lower()
    if k.startswith("control"):
        return "ctrl"
    if k.startswith("shift"):
        return "shift"
    if k in ("alt", "alt left", "alt right"):
        return "alt"
    if k.startswith("meta"):
        return "meta"
    return None


def _inserted_text(old: str, new: str) -> str:
    """The text inserted by a single edit turning ``old`` into ``new``."""
    limit = min(len(old), len(new))
    prefix = 0
    while prefix < limit and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < limit - prefix
        and old[len(old) - 1 - suffix] == new[len(new) - 1 - suffix]
    ):
        suffix += 1
    return new[prefix:len(new) - suffix]


class TerminalPane(ft.Container):
    """
    A terminal pane: a shell running on a PTY, rendered via a VT100 emulator.

    :param shell: command line of the shell to run (default: $SHELL or bash).
    :param lines: initial number of terminal rows.
    :param cols: initial number of terminal columns.
    """

    def __init__(self, shell=None, lines=24, cols=80, **kwargs):
        super().__init__(**kwargs)
        if shell is None:
            shell = self._default_shell()
        if isinstance(shell, str):
            shell = [shell]
        self._shell = shell
        self._lines = lines
        self._cols = cols

        # Session state.
        self._screen = None
        self._stream = None
        self._proc = None
        self._reader_thread = None
        self._dead = False
        self._lock = threading.Lock()
        self._render_scheduled = False
        # Called (from the reader thread) whenever the shell prints a
        # new prompt, detected via the OSC 133;D marker injected into
        # bash's PROMPT_COMMAND. Set by the app after construction.
        self.on_prompt = None
        # Tail of the previous pty chunk that may be a cut OSC sequence.
        self._osc_pending = b""

        # Geometry.
        self._font_size = _FONT_SIZE
        self._char_w = _EST_CHAR_WIDTH
        self._line_h = _EST_LINE_HEIGHT
        self._pane_size = None

        # Keyboard state.
        self._focused = False
        self._mods = set()
        self._last_tab_time = 0.0
        self._field_value = ""
        self._field_pre_reset = None
        self._field_change_counter = 0

        # Selection state: (row, col) cells, rows index into _row_texts.
        self._sel_anchor = None
        self._sel_head = None
        self._press_cell = None
        self._row_texts = []

        self._build_controls()

    @staticmethod
    def _default_shell():
        if _IS_WINDOWS:
            return shutil.which("pwsh") or shutil.which("powershell") or "cmd.exe"
        return os.environ.get("SHELL") or shutil.which("bash") or "/bin/sh"

    def _spawn_env(self):
        """
        Environment for the spawned shell. For bash, injects a
        PROMPT_COMMAND that prints the OSC 133;D "prompt shown" marker,
        which the reader loop uses to detect a finished command.
        (If the user's rc files overwrite PROMPT_COMMAND, detection
        silently degrades to the manual "click when done" button.)
        """
        env = dict(os.environ)
        if os.path.basename(self._shell[0]) == "bash":
            env["PROMPT_COMMAND"] = 'printf "\\033]133;D\\007"'
        return env

    def _strip_prompt_markers(self, data):
        """
        Removes OSC 133;D prompt markers from a raw pty chunk.
        Returns (clean_bytes, marker_count). Handles markers split
        across reads by stashing an incomplete tail in _osc_pending.
        """
        buf = self._osc_pending + data
        count = len(_OSC133D_RE.findall(buf))
        clean = _OSC133D_RE.sub(b"", buf)
        # Keep a trailing partial escape sequence for the next chunk.
        self._osc_pending = b""
        m = _PARTIAL_OSC_RE.search(clean)
        if m and not clean[m.start():].endswith((b"\x07", b"\x1b\\")):
            tail = clean[m.start():]
            # A short unterminated escape tail might be a cut marker.
            if tail.startswith(b"\x1b]") or tail in (b"\x1b",):
                self._osc_pending = tail
                clean = clean[: m.start()]
        return clean, count

    def _notify_prompt(self, count):
        """Fires the on_prompt callback for each detected prompt."""
        if self.on_prompt is None:
            return
        for _ in range(count):
            try:
                self.on_prompt()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def _build_controls(self):
        text_style = ft.TextStyle(height=_LINE_HEIGHT_FACTOR)

        # The terminal text. Not selectable: selection is implemented by
        # this class on the character grid.
        self._text = ft.Text(
            spans=[],
            size=self._font_size,
            font_family=_MONO_FONT,
            style=text_style,
            no_wrap=True,
            selectable=False,
        )
        # Inner gesture detector: wraps the text itself, so pointer
        # positions are relative to the text's top-left corner regardless
        # of scrolling. Handles selection.
        text_gestures = ft.GestureDetector(
            content=self._text,
            mouse_cursor=ft.MouseCursor.TEXT,
            drag_interval=30,
            on_pan_down=self._on_pan_down,
            on_pan_start=self._on_pan_start,
            on_pan_update=self._on_pan_update,
            on_tap=self._on_text_tap,
            on_double_tap_down=self._on_double_tap_down,
        )
        self._view = ft.ListView(
            controls=[text_gestures],
            expand=True,
            auto_scroll=True,
            spacing=0,
            padding=0,
        )
        # Outer gesture detector: covers the whole pane, including the
        # empty area below the text, so any click focuses the terminal.
        view_gestures = ft.GestureDetector(
            # The opaque black container hides the hidden input field
            # underneath (Flutter may paint a fill/hover colour on it).
            content=ft.Container(content=self._view, bgcolor=_DEFAULT_BG),
            mouse_cursor=ft.MouseCursor.TEXT,
            on_tap_down=self._on_any_tap,
            left=0,
            top=0,
            right=0,
            bottom=0,
        )

        # Text with a known number of characters, used to measure the real
        # rendered character width and line height (these depend on the
        # font, the DPI and the text scaling of the desktop). It must not
        # be a positioned Stack child - those do not report size changes -
        # so it sits in a Row, hidden underneath the opaque view.
        self._probe_text = ft.Text(
            "M" * _PROBE_LENGTH,
            size=self._font_size,
            font_family=_MONO_FONT,
            style=text_style,
            no_wrap=True,
            on_size_change=self._on_probe_size,
        )
        probe = ft.Row(
            controls=[self._probe_text],
        )

        # The hidden input field. It sits UNDER the view (so it never
        # intercepts the mouse) and is focused programmatically. It is
        # fully opaque - an opacity-0 control would not be focusable -
        # but all of its colours are transparent. It is multiline so that
        # Enter does not "submit" it (which would drop the focus).
        self._input = ft.TextField(
            value="",
            autofocus=True,
            multiline=True,
            on_change=self._on_input_change,
            on_focus=self._on_input_focus,
            on_blur=self._on_input_blur,
            color=ft.Colors.TRANSPARENT,
            cursor_color=ft.Colors.TRANSPARENT,
            selection_color=ft.Colors.TRANSPARENT,
            bgcolor=ft.Colors.TRANSPARENT,
            border=ft.InputBorder.NONE,
            content_padding=0,
            text_size=1,
            left=0,
            top=0,
            right=0,
            bottom=0,
        )

        stack = ft.Stack(
            controls=[self._input, probe, view_gestures],
            expand=True,
        )
        # Key events of the focused hidden field bubble up to this
        # listener. It only fires while focus is inside the terminal.
        self.content = ft.KeyboardListener(
            content=stack,
            on_key_down=self._on_key_down,
            on_key_repeat=self._on_key_repeat,
            on_key_up=self._on_key_up,
            expand=True,
        )
        self.bgcolor = _DEFAULT_BG
        self.expand = True
        self.padding = _PANE_PADDING
        self.on_size_change = self._on_size_change

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def did_mount(self):
        self._start_session()

    def will_unmount(self):
        self._dead = True
        if self._proc is not None:
            try:
                self._proc.terminate(force=True)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # PTY session
    # ------------------------------------------------------------------

    def _start_session(self):
        self._screen = _TrackedScreen(
            self._cols, self._lines, history=1000, ratio=0.5
        )
        self._stream = pyte.Stream(self._screen)
        self._proc = PtyProcess.spawn(
            self._shell,
            dimensions=(self._lines, self._cols),
            env=self._spawn_env(),
            # Start in the user's home directory, not the app's cwd.
            cwd=os.path.expanduser("~"),
        )
        # Marker at session start, used as the baseline for the first
        # capture_content_since call (e.g. user-activity tracking).
        self.birth_marker = self.set_marker()
        self._reader_thread = threading.Thread(
            target=self._reader_loop, daemon=True, name="terminal-pty-reader"
        )
        self._reader_thread.start()

    def _reader_loop(self):
        while not self._dead:
            try:
                data = self._proc.read(4096)
            except (EOFError, OSError):
                break
            if not data:
                break
            if isinstance(data, str):
                data = data.encode("utf-8")
            data, prompts = self._strip_prompt_markers(data)
            if prompts:
                self._notify_prompt(prompts)
            if not data:
                continue
            data = data.decode("utf-8", errors="replace")
            with self._lock:
                self._stream.feed(data)
            self._schedule_render()
        self._dead = True
        self._schedule_render()

    def _write(self, data: bytes):
        if self._dead or self._proc is None or not data:
            return
        try:
            if _IS_WINDOWS:
                self._proc.write(data.decode("utf-8", errors="replace"))
            else:
                self._proc.write(data)
        except (EOFError, OSError):
            self._dead = True

    # ------------------------------------------------------------------
    # Public API (used later by the AI agent to inject commands)
    # ------------------------------------------------------------------

    def send_input(self, text: str):
        """Sends text to the shell, as if the user typed it."""
        self._write(text.encode("utf-8"))

    def send_line(self, command: str):
        """Sends a command line followed by Enter."""
        self.send_input(command + "\r")

    # ------------------------------------------------------------------
    # Output capture API (used by the AI agent to read command results)
    # ------------------------------------------------------------------

    def set_marker(self):
        """
        Returns a TerminalMarker pointing at the current end of the
        terminal's output. Pass it to ``capture_content_since`` to read
        everything written after this point.
        """
        with self._lock:
            return TerminalMarker(
                self._screen.total_committed,
                ["".join(s) for s in self._screen.display],
            )

    def capture_content_since(self, marker):
        """
        Returns, as plain text, everything written to the terminal since
        ``marker`` was created by ``set_marker``.

        The result concatenates:
        - lines that have scrolled into the scrollback since the marker,
        - visible-screen lines that are new or were modified in place
          since the marker (so a command echoed onto the prompt line is
          captured too).

        Handling of very long output:
        - Scrollback is finite (1000 lines). Lines evicted between the
          marker and now are reported as ``[... N earlier lines lost ...]``
          instead of silently disappearing.
        - If the remaining text still exceeds ``_CAPTURE_MAX_CHARS``, the
          middle is dropped and the head + tail are kept, with a
          ``[... N characters omitted ...]`` note.
        """
        with self._lock:
            screen = self._screen
            top = screen.history.top
            evicted = screen.total_committed - len(top)

            # Committed (scrolled-off) lines since the marker. Lines with
            # absolute index < evicted are gone from the deque.
            first_available = max(marker.committed, evicted)
            # Committed-since-marker lines that already fell off the
            # deque = committed lines whose index is below `evicted`.
            lost = max(0, evicted - marker.committed)
            committed_lines = [
                _render_line(top[i], self._cols).rstrip()
                for i in range(first_available - evicted, len(top))
            ]
            # The first committed lines may be rows that were already
            # visible at marker time (they scrolled off afterwards), so
            # they are not "new" - drop them unless they were edited in
            # place before scrolling off (then they postdate the marker).
            committed_lines = [
                text
                for i, text in enumerate(committed_lines)
                if first_available + i - marker.committed
                >= len(marker.display)
                or marker.display[
                    first_available + i - marker.committed
                ].rstrip() != text
            ]

            # Visible-screen lines: rows that existed at marker time have
            # shifted up by `k` (the # of commits since then); compare the
            # survivor rows against the marker's snapshot to catch in-place
            # edits, and treat the bottom `k` rows (or all of them, if the
            # screen scrolled a full page) as new.
            k = min(screen.total_committed - marker.committed, self._lines)
            display = screen.display
            new_display_lines = []
            for y in range(self._lines):
                text = display[y].rstrip()
                if not text:
                    continue
                old_y = y + k
                if old_y >= self._lines or (
                    old_y < len(marker.display)
                    and marker.display[old_y].rstrip() != text
                ) or old_y >= len(marker.display):
                    new_display_lines.append(text)

        lines = []
        if lost:
            lines.append(f"[... {lost} earlier lines lost ...]")
        lines.extend(committed_lines)
        lines.extend(new_display_lines)
        text = "\n".join(lines).strip("\n")

        if len(text) > _CAPTURE_MAX_CHARS:
            half = _CAPTURE_MAX_CHARS // 2
            omitted = len(text) - _CAPTURE_MAX_CHARS
            text = (
                text[:half]
                + f"\n[... {omitted} characters omitted ...]\n"
                + text[-half:]
            )
        return text

    @property
    def alive(self):
        return not self._dead

    # ------------------------------------------------------------------
    # Rendering (VT100 screen -> flet spans)
    # ------------------------------------------------------------------

    def _schedule_render(self):
        if self._render_scheduled or self.page is None:
            return
        self._render_scheduled = True
        self.page.run_task(self._render)

    async def _render(self):
        self._render_scheduled = False
        try:
            with self._lock:
                if self._screen is None:
                    return
                self._text.spans = self._build_spans()
            self._text.update()
        except Exception:
            pass

    def _build_spans(self):
        rows, viewport_start = self._screen_rows()
        cursor_row = (
            viewport_start + self._screen.cursor.y if not self._dead else -1
        )
        columns = self._screen.columns
        self._row_texts = [
            "".join(
                cells[x].data if x in cells else " " for x in range(columns)
            ).rstrip()
            for cells in rows
        ]

        spans = []
        for index, cells in enumerate(rows):
            spans.extend(
                self._row_to_spans(
                    cells,
                    is_cursor_row=index == cursor_row,
                    selection=self._row_selection(index),
                )
            )
            if index < len(rows) - 1:
                spans.append(ft.TextSpan(text="\n"))
        if self._dead:
            spans.append(ft.TextSpan(
                text="\n[process exited]",
                style=ft.TextStyle(color=ft.Colors.RED_400, italic=True),
            ))
        return spans

    def _screen_rows(self):
        """
        Returns (rows, viewport_start): rows of {col: Char} mappings
        (scrollback, then viewport, then "below" history) and the index
        at which the viewport rows begin.
        """
        rows = []
        history = getattr(self._screen, "history", None)
        if history is not None:
            rows.extend(history.top)
        viewport_start = len(rows)
        for y in range(self._screen.lines):
            rows.append(self._screen.buffer[y])
        if history is not None:
            rows.extend(history.bottom)
        return rows, viewport_start

    def _row_to_spans(self, cells, is_cursor_row, selection):
        cursor_x = self._screen.cursor.x if is_cursor_row else -1
        # Draw up to the last non-blank cell or the cursor, whichever is
        # further right. Trailing blanks are not drawn.
        written = [x for x in cells if cells[x].data.strip()]
        last_x = max((written or [0]) + [cursor_x])

        spans = []
        run_text = ""
        run_style = None
        for x in range(last_x + 1):
            char = cells.get(x)
            text = char.data if char is not None else " "
            if x == cursor_x:
                style, text = self._cursor_style(char)
            elif selection is not None and selection[0] <= x <= selection[1]:
                style = ft.TextStyle(color=_SELECTION_FG, bgcolor=_SELECTION_BG)
            elif char is None:
                style = None
            else:
                style = self._char_style(char)
            if style != run_style and run_text:
                spans.append(ft.TextSpan(text=run_text, style=run_style))
                run_text = ""
            run_style = style
            run_text += text
        if run_text:
            spans.append(ft.TextSpan(text=run_text, style=run_style))
        return spans

    def _cursor_style(self, char):
        """Returns (style, text) for the cell under the cursor."""
        color = _DEFAULT_FG if self._focused else _CURSOR_INACTIVE
        if char is None or char.data == " ":
            # A styled trailing space's background is not painted, so a
            # real block glyph is used for the cursor instead.
            return ft.TextStyle(color=color), "\u2588"
        return ft.TextStyle(color=_DEFAULT_BG, bgcolor=color), char.data

    @staticmethod
    def _char_style(char):
        fg = _PYTE_COLORS.get(char.fg, _DEFAULT_FG)
        # Only paint a background when the cell really has one.
        bg = _PYTE_COLORS.get(char.bg) if char.bg != "default" else None
        if char.reverse:
            fg, bg = (bg or _DEFAULT_BG), fg
        return ft.TextStyle(
            color=fg,
            bgcolor=bg,
            weight=ft.FontWeight.BOLD if char.bold else None,
            italic=char.italics or None,
            decoration=(
                ft.TextDecoration.UNDERLINE if char.underscore else None
            ),
        )

    # ------------------------------------------------------------------
    # Focus
    # ------------------------------------------------------------------

    def _request_focus(self):
        async def _focus():
            try:
                await self._input.focus()
            except Exception:
                pass
        if self.page is not None:
            self.page.run_task(_focus)

    def _on_input_focus(self, e):
        self._focused = True
        self._schedule_render()

    def _on_input_blur(self, e):
        self._focused = False
        # Key-up events of held modifiers are not delivered after focus
        # leaves, so forget them to avoid "stuck" modifiers.
        self._mods.clear()
        self._schedule_render()
        if time.monotonic() - self._last_tab_time < _TAB_REFOCUS_WINDOW:
            # Tab was sent to the shell, but Flutter also moved focus to
            # the next control - take it back.
            self._request_focus()

    # ------------------------------------------------------------------
    # Mouse: focus and selection
    # ------------------------------------------------------------------

    def _on_any_tap(self, e):
        self._request_focus()

    def _cell_at(self, position):
        rows = max(1, len(self._row_texts))
        columns = self._screen.columns if self._screen is not None else 1
        row = int(position.y // self._line_h)
        col = int(position.x // self._char_w)
        return (
            min(max(row, 0), rows - 1),
            min(max(col, 0), columns - 1),
        )

    def _on_pan_down(self, e):
        # Fires immediately on every press - including the second press of
        # a double click, so it must NOT clear the selection (that would
        # erase the word just selected by the double click).
        self._request_focus()
        self._press_cell = self._cell_at(e.local_position)

    def _on_text_tap(self, e):
        # A single click (not part of a double click, not a drag).
        if self._sel_anchor is not None:
            self._sel_anchor = self._sel_head = None
            self._schedule_render()

    def _on_pan_start(self, e):
        self._sel_anchor = self._press_cell or self._cell_at(e.local_position)
        self._sel_head = self._cell_at(e.local_position)
        self._schedule_render()

    def _on_pan_update(self, e):
        if self._sel_anchor is None:
            return
        self._sel_head = self._cell_at(e.local_position)
        self._schedule_render()

    def _on_double_tap_down(self, e):
        row, col = self._cell_at(e.local_position)
        text = self._row_texts[row] if row < len(self._row_texts) else ""
        if col >= len(text) or text[col].isspace():
            return
        start = col
        while start > 0 and not text[start - 1].isspace():
            start -= 1
        end = col
        while end < len(text) - 1 and not text[end + 1].isspace():
            end += 1
        self._sel_anchor = (row, start)
        self._sel_head = (row, end)
        self._schedule_render()

    def _ordered_selection(self):
        if self._sel_anchor is None or self._sel_head is None:
            return None
        return tuple(sorted((self._sel_anchor, self._sel_head)))

    def _row_selection(self, row):
        """Inclusive (first_col, last_col) selected in ``row``, or None."""
        selection = self._ordered_selection()
        if selection is None:
            return None
        (r0, c0), (r1, c1) = selection
        if not r0 <= row <= r1:
            return None
        last_col = self._screen.columns - 1
        return (c0 if row == r0 else 0, c1 if row == r1 else last_col)

    def _selected_text(self):
        selection = self._ordered_selection()
        if selection is None:
            return ""
        (r0, _), (r1, _) = selection
        lines = []
        for row in range(r0, min(r1, len(self._row_texts) - 1) + 1):
            first, last = self._row_selection(row)
            lines.append(self._row_texts[row][first:last + 1].rstrip())
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Keyboard: printable text (hidden input field)
    # ------------------------------------------------------------------

    def _on_input_change(self, e):
        value = e.control.value or ""
        base = self._field_value
        if (
            self._field_pre_reset is not None
            and value.startswith(self._field_pre_reset)
        ):
            # This edit was made before our reset of the field reached the
            # UI; the reset will overwrite it, so the field stays empty.
            base = self._field_pre_reset
            self._field_value = ""
        else:
            self._field_pre_reset = None
            self._field_value = value

        inserted = _inserted_text(base, value)
        # Enter / Tab are sent by the key listener; text that arrives while
        # Ctrl or Alt is held (e.g. Ctrl+V pasting into the hidden field)
        # must not reach the shell either.
        inserted = inserted.replace("\n", "").replace("\r", "").replace("\t", "")
        if inserted and not ({"ctrl", "alt", "meta"} & self._mods):
            self._write(inserted.encode("utf-8"))

        self._field_change_counter += 1
        if len(self._field_value) > _FIELD_RESET_LENGTH and self.page is not None:
            self.page.run_task(
                self._reset_field_when_idle, self._field_change_counter
            )

    async def _reset_field_when_idle(self, counter):
        await asyncio.sleep(_FIELD_RESET_IDLE)
        if counter != self._field_change_counter:
            return  # the user typed again meanwhile
        self._field_pre_reset = self._field_value
        self._field_value = ""
        self._input.value = ""
        try:
            self._input.update()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Keyboard: special keys (key listener)
    # ------------------------------------------------------------------

    def _on_key_down(self, e):
        modifier = _modifier_of(e.key)
        if modifier is not None:
            self._mods.add(modifier)
            return
        self._handle_key(e.key, repeat=False)

    def _on_key_repeat(self, e):
        if _modifier_of(e.key) is None:
            self._handle_key(e.key, repeat=True)

    def _on_key_up(self, e):
        modifier = _modifier_of(e.key)
        if modifier is not None:
            self._mods.discard(modifier)

    def _handle_key(self, key, repeat):
        ctrl = "ctrl" in self._mods
        shift = "shift" in self._mods
        alt = "alt" in self._mods

        if ctrl and shift and key.lower() in ("c", "x", "v"):
            # Ctrl+Shift+C / X / V: copy / copy / paste. (Plain Ctrl+C/X/V
            # keep their terminal meaning.)
            if not repeat and self.page is not None:
                self.page.run_task(self._handle_clipboard_key, key.lower())
            return

        if ctrl:
            if len(key) == 1 and key.isalpha():
                self._write(bytes([ord(key.lower()) - ord("a") + 1]))
            elif key in _CTRL_PUNCTUATION:
                self._write(_CTRL_PUNCTUATION[key])
            elif key in _CTRL_SPECIAL_KEYS:
                self._write(_CTRL_SPECIAL_KEYS[key])
            elif key in _SPECIAL_KEYS:
                self._write(_SPECIAL_KEYS[key])
            return

        if alt and len(key) == 1:
            # Alt+key: ESC prefix ("meta" key in readline, e.g. Alt+B).
            char = key.upper() if shift else key.lower()
            self._write(b"\x1b" + char.encode("utf-8"))
            return

        if key == "Tab":
            self._last_tab_time = time.monotonic()
            self._write(b"\x1b[Z" if shift else b"\t")
            return

        if key in _SPECIAL_KEYS:
            self._write(_SPECIAL_KEYS[key])
        # Anything else is printable text, delivered via the input field.

    async def _handle_clipboard_key(self, key):
        try:
            if key == "v":
                text = await self.page.clipboard.get()
                if text:
                    self._write(text.encode("utf-8"))
            else:
                text = self._selected_text()
                if text:
                    # Terminal output cannot be "cut": Ctrl+Shift+X copies.
                    await self.page.clipboard.set(text)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Font size
    # ------------------------------------------------------------------

    def adjust_font_size(self, delta: int):
        """Changes the terminal font size by ``delta`` points. The probe
        re-measures the character grid, which triggers a resize of the
        pyte screen and the pty."""
        self._font_size = max(8, min(48, self._font_size + delta))
        self._text.size = self._font_size
        self._probe_text.size = self._font_size
        try:
            self._text.update()
            self._probe_text.update()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Resize
    # ------------------------------------------------------------------

    def _on_probe_size(self, e):
        if e.width and e.height:
            self._char_w = e.width / _PROBE_LENGTH
            self._line_h = e.height
            if self._pane_size is not None:
                self._apply_size(*self._pane_size)

    def _on_size_change(self, e):
        """Called with the pane's real rendered size (window resizes and
        split-pane divider drags)."""
        self._pane_size = (e.width, e.height)
        self._apply_size(e.width, e.height)

    def _apply_size(self, width, height):
        inner_w = width - 2 * _PANE_PADDING
        inner_h = height - 2 * _PANE_PADDING
        cols = max(20, int(inner_w // self._char_w))
        lines = max(5, int(inner_h // self._line_h))
        if (cols, lines) == (self._cols, self._lines):
            return
        self._cols, self._lines = cols, lines
        if self._screen is None:
            return
        with self._lock:
            self._screen.resize(lines, cols)
            self._sel_anchor = self._sel_head = None
        try:
            self._proc.setwinsize(lines, cols)
        except Exception:
            pass
        self._schedule_render()

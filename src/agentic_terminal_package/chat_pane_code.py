"""
The chat pane of the agentic terminal application.

The pane shows a conversation between the user and the AI agent:
- User messages appear in a bright blue-grey bubble, left aligned,
  spanning 80% of the pane's width.
- Agent messages appear as plain white areas containing rendered
  markdown (with syntax highlighted code blocks).
- At the bottom there is an input field with a send button.

The pane exposes ``add_user_message`` and ``add_agent_message`` so that
the agent logic can append messages, and an ``on_submit`` callback which
is invoked when the user sends a new message.

Installations:
pip install 'flet[all]'


Author: Asher Stern
Date: December 02, 2026
"""

import flet as ft

from command_ui_widgets import CommandStatusWidget


_BUBBLE_COLOR = "#dde7f4"   # bright blue-grey: black text reads well on it
_BUBBLE_RADIUS = 12
_BUBBLE_PADDING = ft.Padding(14, 10, 14, 10)
_AGENT_BG = ft.Colors.WHITE
_AGENT_RADIUS = 8
_USER_TEXT_COLOR = ft.Colors.BLACK
_FONT_SIZE = 20
_CODE_SIZE = 17


class ChatPane(ft.Container):
    """
    A chat pane: scrollable conversation plus a message input row.

    :param on_submit: ``callable(text)`` invoked when the user sends a
        message (via the send button or Enter in the input field).
    :param on_input_focus_change: ``callable(focused: bool)`` invoked
        when the chat input field gains or loses focus. Used by the
        terminal pane to know whether keyboard events belong to it.
    """

    def __init__(self, on_submit=None, on_input_focus_change=None, **kwargs):
        super().__init__(**kwargs)
        self._on_submit = on_submit
        self._on_input_focus_change = on_input_focus_change
        self._font_size = _FONT_SIZE
        # (role, text) of every message shown, for Markdown export.
        self._transcript = []

        self._messages = ft.ListView(
            controls=[],
            expand=True,
            auto_scroll=True,
            spacing=10,
            padding=ft.Padding(12, 10, 12, 10),
        )

        self._input = ft.TextField(
            hint_text="Type a message...",
            hint_style=ft.TextStyle(color=ft.Colors.GREY_500, size=_FONT_SIZE),
            text_size=_FONT_SIZE,
            border=ft.InputBorder.OUTLINE,
            border_radius=10,
            content_padding=ft.Padding(12, 10, 12, 10),
            expand=True,
            autofocus=False,
            color=ft.Colors.BLACK,
            bgcolor=ft.Colors.WHITE,
            on_submit=self._on_send,
            on_focus=self._notify_focus,
            on_blur=self._notify_blur,
        )
        input_row = ft.Row(
            controls=[
                self._input,
                ft.IconButton(
                    icon=ft.Icons.SEND,
                    icon_color=ft.Colors.BLUE_700,
                    tooltip="Send",
                    on_click=self._on_send,
                ),
            ],
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

        # Bottom area: normally the input row; replaced by the
        # "command running" widget while the agent executes a command.
        self._bottom_area = ft.Container(
            content=input_row,
            padding=ft.Padding(12, 0, 12, 10),
        )
        self._input_row = input_row
        self._on_command_done = None

        self.content = ft.Column(
            controls=[self._messages, self._bottom_area],
            expand=True,
            spacing=0,
        )
        self.bgcolor = ft.Colors.GREY_100
        self.expand = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _md_style_sheet(self) -> ft.MarkdownStyleSheet:
        """The markdown stylesheet scaled to the current font size."""
        size = self._font_size
        return ft.MarkdownStyleSheet(
            p_text_style=ft.TextStyle(color=ft.Colors.BLACK, size=size),
            h1_text_style=ft.TextStyle(
                color=ft.Colors.BLACK, size=size + 10
            ),
            h2_text_style=ft.TextStyle(
                color=ft.Colors.BLACK, size=size + 7
            ),
            h3_text_style=ft.TextStyle(
                color=ft.Colors.BLACK, size=size + 4
            ),
            h4_text_style=ft.TextStyle(
                color=ft.Colors.BLACK, size=size + 2
            ),
            list_bullet_text_style=ft.TextStyle(
                color=ft.Colors.BLACK, size=size
            ),
            code_text_style=ft.TextStyle(
                font_family="monospace",
                size=max(8, size - 3),
            ),
        )

    def adjust_font_size(self, delta: int):
        """Changes the chat font size by ``delta`` points and restyles
        the input field and all existing messages."""
        self._font_size = max(10, min(40, self._font_size + delta))
        self._input.text_size = self._font_size
        self._input.hint_style.size = self._font_size
        for control in self._messages.controls:
            inner = (
                control.controls[0].content
                if isinstance(control, ft.Row)
                else control.content
            )
            if isinstance(inner, ft.Text):
                inner.size = self._font_size
            elif isinstance(inner, ft.Markdown):
                inner.md_style_sheet = self._md_style_sheet()
        self.update()

    def export_markdown(self) -> str:
        """Returns the whole conversation as Markdown text."""
        parts = []
        for role, text in self._transcript:
            parts.append(f"### {role}\n\n{text}\n")
        return "\n".join(parts)

    def add_user_message(self, text: str):
        """Appends a user message bubble to the conversation."""
        self._transcript.append(("User", text))
        bubble = ft.Container(
            content=ft.Text(
                text,
                color=_USER_TEXT_COLOR,
                size=self._font_size,
                selectable=True,
            ),
            bgcolor=_BUBBLE_COLOR,
            border_radius=_BUBBLE_RADIUS,
            padding=_BUBBLE_PADDING,
            expand=8,
        )
        self._messages.controls.append(
            ft.Row(controls=[bubble, ft.Container(expand=2)], spacing=0)
        )
        self._messages.update()

    def add_agent_message(self, markdown_text: str):
        """Appends an agent message rendered as markdown."""
        self._transcript.append(("Agent", markdown_text))
        self._messages.controls.append(
            ft.Container(
                content=ft.Markdown(
                    markdown_text,
                    selectable=True,
                    extension_set=ft.MarkdownExtensionSet.GITHUB_WEB,
                    code_theme=ft.MarkdownCodeTheme.ATOM_ONE_LIGHT,
                    soft_line_break=True,
                    md_style_sheet=self._md_style_sheet(),
                ),
                bgcolor=_AGENT_BG,
                border_radius=_AGENT_RADIUS,
                padding=ft.Padding(14, 10, 14, 10),
            )
        )
        self._messages.update()

    # ------------------------------------------------------------------
    # "Command running" widget
    # ------------------------------------------------------------------

    def show_command_running(self, command: str, on_done=None):
        """
        Replaces the input row with the "command is running" widget
        (blinking dot + command + "click when done" button).
        ``on_done`` is invoked when the user presses the button.
        """
        self._on_command_done = on_done
        self._bottom_area.content = CommandStatusWidget(
            command, on_done=self._handle_command_done
        )
        self._bottom_area.update()

    def show_input(self):
        """Restores the message input row (call after the command ends)."""
        self._bottom_area.content = self._input_row
        self._bottom_area.update()
        self._refocus_input()

    def _handle_command_done(self, reason="done"):
        """Forwards the widget's resolution ("done" / "inject") to the
        registered callback."""
        if self._on_command_done is not None:
            self._on_command_done(reason)

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------

    def _notify_focus(self, e):
        if self._on_input_focus_change is not None:
            self._on_input_focus_change(True)

    def _notify_blur(self, e):
        if self._on_input_focus_change is not None:
            self._on_input_focus_change(False)

    def _on_send(self, e):
        text = (self._input.value or "").strip()
        if not text:
            return
        self._input.value = ""
        self._input.update()
        self._refocus_input()
        if self._on_submit is not None:
            self._on_submit(text)

    def _refocus_input(self):
        """Keeps the caret in the input field after sending a message,
        so the user can immediately type the next one."""
        async def _focus():
            try:
                await self._input.focus()
            except Exception:
                pass
        if self.page is not None:
            self.page.run_task(_focus)

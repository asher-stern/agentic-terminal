"""
The "command is running" widget of the agentic terminal application.

While the agent runs a command in the terminal, this widget replaces
the chat pane's input field. It shows a slowly blinking green circle
followed by the command text (wrapping to the next line if too long),
and a centered "click when done" button the user presses to signal
that the command has finished.

Installations:
pip install 'flet[all]'


Author: Asher Stern
Date: December 03, 2026
"""

import asyncio

import flet as ft

_DOT_SIZE = 12
_BLINK_PERIOD = 1.2  # seconds for a full fade out + fade in
_COMMAND_SIZE = 24
_LABEL_SIZE = 20
_BUTTON_STYLE = ft.ButtonStyle(text_style=ft.TextStyle(size=_LABEL_SIZE))


class CommandStatusWidget(ft.Container):
    """
    Shows that a command is running and lets the user mark it done.

    Two states:
    1. Blinking dot + command + auto-detection label + a button for
       "done but not detected" cases.
    2. After that button: offers to inject PROMPT_COMMAND-based
       auto-detection into the (presumably remote) shell.

    :param command: the command line being executed.
    :param on_done: callable ``f(reason)`` invoked when the user
        resolves the widget: ``"done"`` (just finished) or ``"inject"``
        (finished + inject prompt detection into the shell).
    """

    def __init__(self, command, on_done=None, **kwargs):
        super().__init__(**kwargs)
        self._on_done = on_done
        self._blinking = False

        self._dot = ft.Container(
            width=_DOT_SIZE,
            height=_DOT_SIZE,
            border_radius=_DOT_SIZE // 2,
            bgcolor=ft.Colors.GREEN_600,
            opacity=1.0,
            animate_opacity=ft.Animation(
                int(_BLINK_PERIOD * 500), ft.AnimationCurve.EASE_IN_OUT
            ),
        )
        command_text = ft.Text(
            command,
            size=_COMMAND_SIZE,
            color=ft.Colors.BLACK,
            font_family="monospace",
            expand=True,  # lets a long command wrap to the next line
        )
        done_button = ft.FilledButton(
            "Command already done but not detected? Click here.",
            icon=ft.Icons.CHECK_CIRCLE_OUTLINE,
            style=_BUTTON_STYLE,
            on_click=self._handle_not_detected,
        )

        # State 1: running command + auto-detection note + done button.
        self._state1 = ft.Column(
            controls=[
                ft.Row(
                    controls=[self._dot, command_text],
                    spacing=10,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
                ft.Text(
                    "Automatically detecting whether the command "
                    "is done.",
                    size=_LABEL_SIZE,
                    color=ft.Colors.GREY_700,
                    text_align=ft.TextAlign.CENTER,
                ),
                ft.Row(
                    controls=[done_button],
                    alignment=ft.MainAxisAlignment.CENTER,
                ),
            ],
            spacing=8,
        )

        # State 2: offer to inject prompt detection into the shell.
        self._state2 = ft.Column(
            controls=[
                ft.Text(
                    "It seems that you are in a remote shell. Let's "
                    "try to inject auto-detection to your shell.",
                    size=_LABEL_SIZE,
                    color=ft.Colors.BLACK,
                    text_align=ft.TextAlign.CENTER,
                ),
                ft.Row(
                    controls=[
                        ft.FilledButton(
                            "Let's do it!",
                            icon=ft.Icons.ROCKET_LAUNCH_OUTLINED,
                            style=_BUTTON_STYLE,
                            on_click=self._handle_inject,
                        ),
                        ft.OutlinedButton(
                            "Not now.",
                            style=_BUTTON_STYLE,
                            on_click=self._handle_done_plain,
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=16,
                ),
            ],
            spacing=8,
            visible=False,
        )

        self.content = ft.Column(
            controls=[self._state1, self._state2],
            spacing=8,
        )
        self.bgcolor = "#eef6ee"  # very bright green tint
        self.border_radius = 10
        self.padding = ft.Padding(12, 10, 12, 10)

    def did_mount(self):
        """Starts the blinking loop once the widget is on the page."""
        self._blinking = True
        if self.page is not None:
            self.page.run_task(self._blink_loop)

    def will_unmount(self):
        """Stops the blinking loop."""
        self._blinking = False

    async def _blink_loop(self):
        """Slowly fades the green dot out and back in."""
        while self._blinking and self.page is not None:
            self._dot.opacity = 0.15
            self._dot.update()
            await asyncio.sleep(_BLINK_PERIOD / 2)
            if not self._blinking:
                break
            self._dot.opacity = 1.0
            self._dot.update()
            await asyncio.sleep(_BLINK_PERIOD / 2)

    def _handle_not_detected(self, e):
        """Switches to state 2: the user says the command is done but
        auto-detection missed it - offer shell instrumentation."""
        self._state1.visible = False
        self._state2.visible = True
        self._blinking = False
        self.update()

    def _handle_inject(self, e):
        """Done + inject PROMPT_COMMAND auto-detection into the shell."""
        if self._on_done is not None:
            self._on_done("inject")

    def _handle_done_plain(self, e):
        """Done, without injecting anything."""
        if self._on_done is not None:
            self._on_done("done")

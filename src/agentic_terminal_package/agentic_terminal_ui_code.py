"""
The agentic terminal application.

The window is split into two panes:
- upper pane: a chat pane (conversation with the AI agent)
- lower pane: a terminal pane running a shell on a pseudo-terminal.

A draggable divider between the panes lets the user resize them.

Installations:
pip install "ptyprocess; sys_platform != 'win32'" "pywinpty; sys_platform == 'win32'"
pip install pyte langgraph
pip install 'flet[all]'


Author: Asher Stern
Date: December 02, 2026
"""

import asyncio
from pathlib import Path

import flet as ft
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

try:
    from agentic_terminal_package.terminal_pane_code import TerminalPane
    from agentic_terminal_package.chat_pane_code import ChatPane
    from agentic_terminal_package.agentic_terminal_logic import (
        TerminalTools,
        build_agent_graph,
    )
    from agentic_terminal_package.agent_factory import AgentConfig
    from agentic_terminal_package.config_ui_code import ConfigScreen
    from agentic_terminal_package import prompt_command_inject_code
except ImportError:  # running this file directly as a script
    from terminal_pane_code import TerminalPane
    from chat_pane_code import ChatPane
    from agentic_terminal_logic import TerminalTools, build_agent_graph
    from agent_factory import AgentConfig
    from config_ui_code import ConfigScreen
    import prompt_command_inject_code


_DIVIDER_HEIGHT = 6
_MIN_FLEX = 0.1
_MAX_FLEX = 0.9
_TOOLBAR_TEXT_SIZE = 20
_TOOLBAR_BUTTON_STYLE = ft.ButtonStyle(
    text_style=ft.TextStyle(size=_TOOLBAR_TEXT_SIZE)
)


class AgenticTerminalApp:
    """The two-pane application: chat on top, terminal at the bottom."""

    def __init__(self, page: ft.Page):
        self._page = page
        self._chat_flex = 0.5

        self._terminal_pane = TerminalPane()
        self._chat_pane = ChatPane(on_submit=self._on_user_message)
        self._tools = TerminalTools(self._terminal_pane)
        # The shell's prompt marker auto-signals command completion.
        self._terminal_pane.on_prompt = self._tools.notify_prompt
        self._agent_busy = False
        # thread_id pins all invocations to one persisted conversation.
        self._agent_config = {"configurable": {"thread_id": "main"}}

        self._config = AgentConfig.load()
        self._agent = None
        self._init_error = None

        self._chat_container = ft.Container(
            content=self._chat_pane, expand=50
        )
        self._terminal_container = ft.Container(
            content=self._terminal_pane, expand=50
        )
        divider = ft.GestureDetector(
            content=ft.Container(
                height=_DIVIDER_HEIGHT,
                bgcolor=ft.Colors.GREY_400,
            ),
            on_vertical_drag_update=self._on_divider_drag,
            drag_interval=5,
            mouse_cursor=ft.MouseCursor.RESIZE_UP_DOWN,
        )

        self._main_view = ft.Column(
            controls=[
                self._build_toolbar(),
                self._chat_container,
                divider,
                self._terminal_container,
            ],
            expand=True,
            spacing=0,
        )
        # Both views stay on the page and are toggled with ``visible``:
        # removing the main view would unmount the terminal pane, which
        # terminates its shell.
        self._config_view = ft.Container(expand=True, visible=False)
        self._view = ft.Column(
            controls=[self._main_view, self._config_view],
            expand=True,
            spacing=0,
        )
        self._page.add(self._view)

        if self._config_ready():
            self._build_agent()
            self._report_init_error()
        else:
            self._show_config(allow_cancel=False)

    # ------------------------------------------------------------------
    # Toolbar
    # ------------------------------------------------------------------

    def _font_group(self, label: str, target) -> ft.Container:
        """Label + minus/plus icon buttons controlling a pane's font,
        framed as one logical group."""
        return ft.Container(
            content=ft.Row(
                controls=[
                    ft.Text(label, size=_TOOLBAR_TEXT_SIZE),
                    ft.IconButton(
                        ft.Icons.REMOVE,
                        tooltip=f"{label} font: smaller",
                        icon_size=22,
                        on_click=lambda e: target(-2),
                    ),
                    ft.IconButton(
                        ft.Icons.ADD,
                        tooltip=f"{label} font: larger",
                        icon_size=22,
                        on_click=lambda e: target(2),
                    ),
                ],
                spacing=0,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            border=ft.Border.all(1, ft.Colors.GREY_400),
            border_radius=8,
            padding=ft.Padding(8, 0, 4, 0),
        )

    def _build_toolbar(self) -> ft.Row:
        controls = [
            self._font_group("Chat", self._chat_pane.adjust_font_size),
            self._font_group(
                "Terminal", self._terminal_pane.adjust_font_size
            ),
            ft.VerticalDivider(width=12),
            ft.TextButton(
                "Title",
                style=_TOOLBAR_BUTTON_STYLE,
                on_click=self._on_title,
            ),
            ft.TextButton(
                "Inject",
                style=_TOOLBAR_BUTTON_STYLE,
                on_click=self._on_inject,
            ),
            ft.TextButton(
                "Download",
                style=_TOOLBAR_BUTTON_STYLE,
                on_click=self._on_download,
            ),
            ft.TextButton(
                "Restart",
                style=_TOOLBAR_BUTTON_STYLE,
                on_click=self._on_restart,
            ),
            ft.Container(expand=True),
            ft.Row(
                controls=[
                    ft.Text("Settings", size=_TOOLBAR_TEXT_SIZE),
                    ft.IconButton(
                        ft.Icons.SETTINGS,
                        tooltip="Configuration",
                        icon_size=24,
                        on_click=self._on_open_settings,
                    ),
                ],
                spacing=4,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ]
        return ft.Row(
            controls=controls,
            spacing=4,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

    def _on_title(self, e):
        """Opens a dialog to change the window's title."""
        title_field = ft.TextField(
            label="Window title",
            value=self._page.title,
            text_size=20,
            width=420,
        )

        def _apply(e):
            self._page.title = title_field.value or "Agentic Terminal"
            self._page.update()
            _close(e)

        def _close(e):
            self._page.pop_dialog()

        dialog = ft.AlertDialog(
            title=ft.Text("Window title", size=20),
            content=title_field,
            actions=[
                ft.TextButton("Cancel", on_click=_close),
                ft.FilledButton("OK", on_click=_apply),
            ],
        )
        self._page.show_dialog(dialog)

    def _on_inject(self, e):
        """Proactively injects prompt detection into the current shell
        (possibly a remote one, e.g. over ssh)."""
        async def _do():
            try:
                _, message = await asyncio.to_thread(
                    prompt_command_inject_code.inject_prompt_marker,
                    self._terminal_pane,
                )
            except Exception as exc:
                message = (
                    f"Prompt-detection injection failed: {exc}"
                )
            self._chat_pane.add_agent_message(message)
        self._page.run_task(_do)

    def _on_download(self, e):
        """Exports the whole chat plus the terminal's contents to a
        Markdown file chosen by the user."""
        async def _do():
            picker = ft.FilePicker()
            self._page.services.append(picker)
            try:
                path = await picker.save_file(
                    dialog_title="Save session as Markdown",
                    file_name="agentic-terminal-session.md",
                    allowed_extensions=["md"],
                )
            finally:
                self._page.services.remove(picker)
            if not path:
                return
            chat_md = self._chat_pane.export_markdown()
            birth_marker = getattr(
                self._terminal_pane, "birth_marker", None
            )
            try:
                terminal_text = (
                    self._terminal_pane.capture_content_since(
                        birth_marker
                    )
                    if birth_marker is not None
                    else ""
                )
            except Exception:
                terminal_text = ""
            markdown = (
                "# Agentic Terminal session\n\n"
                "## Chat\n\n"
                f"{chat_md or '_The chat is empty._'}\n\n"
                "## Terminal\n\n"
                "```\n"
                f"{terminal_text}\n"
                "```\n"
            )
            Path(path).write_text(markdown, encoding="utf-8")
        self._page.run_task(_do)

    def _on_restart(self, e):
        """Restarts the app: a fresh chat pane and a fresh terminal.
        The current shell is terminated."""
        try:
            self._terminal_pane.will_unmount()
        except Exception:
            pass
        self._page.controls.clear()
        AgenticTerminalApp(self._page)
        self._page.update()

    # ------------------------------------------------------------------
    # Configuration screen and agent (re)construction
    # ------------------------------------------------------------------

    def _config_ready(self) -> bool:
        """True when the stored configuration is complete enough to
        build the LLM without asking the user anything."""
        cfg = self._config
        provider = cfg.default_provider
        return (
            cfg.config_path().exists()
            and bool(provider)
            and bool(cfg.default_model)
            and cfg.has_api_key(provider)
            and not cfg.requires_password()
        )

    def _build_agent(self):
        """(Re)builds the LangGraph agent from the current config."""
        try:
            self._agent = build_agent_graph(
                self._config.get_llm(),
                self._tools,
                command_started=self._ui_command_started,
                command_finished=self._ui_command_finished,
                display=self._ui_display,
                checkpointer=InMemorySaver(),
            )
        except Exception as exc:
            self._agent = None
            self._init_error = str(exc)
        else:
            self._init_error = None

    def _report_init_error(self):
        if self._init_error is not None:
            self._chat_pane.add_agent_message(
                f"**Agent unavailable:** {self._init_error}"
            )

    def _show_config(self, allow_cancel: bool):
        self._config_view.content = ConfigScreen(
            self._config,
            on_done=self._on_config_done,
            allow_cancel=allow_cancel,
        )
        self._main_view.visible = False
        self._config_view.visible = True
        self._view.update()

    def _on_config_done(self, result: str):
        if result == "deleted":
            # Fresh config object: drops session keys and any unlocked
            # password held by the old one. Then show the same
            # first-run screen as a brand-new launch.
            self._config = AgentConfig.load()
            self._agent = None
            self._init_error = "No configuration found."
            self._show_config(allow_cancel=False)
            return
        if result == "saved":
            self._build_agent()
        self._config_view.content = None
        self._config_view.visible = False
        self._main_view.visible = True
        self._view.update()
        if result == "saved":
            self._report_init_error()

    def _on_open_settings(self, e):
        self._show_config(allow_cancel=True)

    # ------------------------------------------------------------------
    # Agent-facing callbacks (fired on LangGraph executor threads;
    # marshaled onto the flet loop via page.run_task)
    # ------------------------------------------------------------------

    def _ui_command_started(self, command: str):
        async def _do():
            self._chat_pane.show_command_running(
                command, on_done=self._tools.signal_command_finished
            )
        self._page.run_task(_do)

    def _ui_command_finished(self):
        async def _do():
            self._chat_pane.show_input()
        self._page.run_task(_do)

    def _ui_display(self, markdown: str):
        async def _do():
            self._chat_pane.add_agent_message(markdown)
        self._page.run_task(_do)

    # ------------------------------------------------------------------
    # Chat input -> agent invocation
    # ------------------------------------------------------------------

    def _on_user_message(self, text: str):
        """Called when the user sends a cha`t message."""
        if self._agent_busy:
            # One request at a time: ignore input while the agent works.
            self._chat_pane.add_agent_message(
                "_Still working on the previous request..._"
            )
            return
        self._chat_pane.add_user_message(text)
        if self._agent is None:
            self._chat_pane.add_agent_message(
                f"**Agent unavailable:** {self._init_error}"
            )
            return
        self._agent_busy = True
        self._page.run_task(self._run_agent, text)

    async def _run_agent(self, text: str):
        """Invokes the compiled graph for one user message. Sync nodes
        run on a LangGraph executor, so the UI stays responsive; the
        "click when done" button unblocks tool_run_single_command."""
        try:
            await self._agent.ainvoke(
                {"messages": [HumanMessage(text)]},
                self._agent_config,
            )
        except Exception as exc:
            self._ui_display(f"**Agent error:** {exc}")
        finally:
            self._agent_busy = False

    def _on_divider_drag(self, e: ft.DragUpdateEvent):
        page_height = self._page.height or 1
        delta = (e.primary_delta or 0) / page_height
        self._chat_flex = min(
            _MAX_FLEX, max(_MIN_FLEX, self._chat_flex + delta)
        )
        self._chat_container.expand = round(self._chat_flex * 100)
        self._terminal_container.expand = 100 - self._chat_container.expand
        self._chat_container.update()
        self._terminal_container.update()


def app_main(page: ft.Page):
    page.title = "Agentic Terminal"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.window.maximized = True
    page.padding = 0
    AgenticTerminalApp(page)


def main():
    import sys
    if "--web" in sys.argv:
        ft.run(main=app_main, view=ft.AppView.WEB_BROWSER, port=8550)
    else:
        ft.run(main=app_main)


if __name__ == '__main__':
    main()

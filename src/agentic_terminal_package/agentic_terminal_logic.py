"""
The agent logic of the agentic terminal application.

This module contains the data structures shared by the LangGraph agent
graph (state, command records) and the LangChain tools the agent uses to
interact with the terminal:

- ``tool_terminal_history`` - reads recorded commands and their output.
- ``tool_run_single_command`` - runs one command in the terminal and
  records its output.

The graph nodes and edges are defined elsewhere.

Installations:
pip install 'flet[all]' pyte ptyprocess langgraph langchain-core pydantic


Author: Asher Stern
Date: December 03, 2026
"""

import operator
import threading
import time
from typing import Annotated, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel
from typing_extensions import TypedDict

from terminal_pane_code import TerminalPane

try:
    from agentic_terminal_package import prompt_command_inject_code
except ImportError:  # running this file directly as a script
    import prompt_command_inject_code

# A command output longer than this is truncated in history reports:
# the first and last _HISTORY_KEEP_CHARS are kept.
_HISTORY_MAX_CHARS = 1200
_HISTORY_KEEP_CHARS = 600


class ExecutedCommand(BaseModel):
    """A command that ran in the terminal and the text it produced."""

    command: str
    terminal_content: str
    status: str = "finished"  # reserved: "running" / "failed" later


class AgentState(TypedDict):
    """
    The LangGraph state passed between the agent's nodes.

    ``messages`` is the LLM-visible conversation (user requests, AI
    generations, tool calls/results). The other fields carry the
    command queue, the recorded command history, the text to display
    in the chat pane, and the judge node's verdict.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    user_request: str
    pending_commands: list[str]
    current_command: str
    # Set when the user asked to inject prompt detection into the
    # (presumably remote) shell after a manually-marked command.
    inject_prompt: bool
    # Result of Node_sanity_check for the last command: "" / "ok" /
    # "fail-and-inject-possible" / "fail-and-inject-impossible".
    sanity: str
    executed_commands: Annotated[list[ExecutedCommand], operator.add]
    leading_message: str
    trailing_message: str
    verdict: str


def _truncate_output(text: str, max_chars: int) -> str:
    """Keeps the head and tail of a long command output."""
    if len(text) <= max_chars:
        return text
    keep = max_chars // 2
    omitted = len(text) - max_chars
    return (
        text[:keep]
        + f"\n[... {omitted} characters omitted ...]\n"
        + text[-keep:]
    )


class TerminalTools:
    """
    Holds the runtime objects the agent's terminal tools need: the
    terminal pane, the marker of the last command's start, the recorded
    command history, and the event by which the UI signals that the
    running command has finished (until automatic detection exists).

    :param terminal: the TerminalPane the agent runs commands in.
    :param executed_commands: the history list to append to - pass the
        state's ``executed_commands`` so the graph and tools share it.
    """

    def __init__(
        self,
        terminal: TerminalPane,
        executed_commands: Optional[list[ExecutedCommand]] = None,
    ):
        self.terminal = terminal
        self.executed_commands = (
            executed_commands if executed_commands is not None else []
        )
        self._marker = None
        self._command_finished = threading.Event()
        # Why the wait ended: "prompt" (auto-detected), "done" (user
        # clicked done), or "inject" (done + inject PROMPT_COMMAND).
        self._finish_reason = None
        # True while tool_run_single_command is waiting for output.
        # Prompt-detected finishes only signal the event in that window.
        self._awaiting_command = False
        # Marker used to observe everything the USER does in the
        # terminal between agent steps (commands typed manually etc.).
        # Advanced after every capture and after each agent command so
        # agent output is not reported twice.
        self._activity_marker = None

    def signal_command_finished(self, reason="done"):
        """
        Called by the UI to indicate the running command is done and
        its output can be captured. ``reason`` is "done" or "inject"
        (the user also asked to inject prompt detection into the
        shell).
        """
        self._finish_reason = reason
        self._command_finished.set()

    def notify_prompt(self):
        """
        Called by the terminal when the shell prints a new prompt
        (OSC 133;D). Signals command completion only while a command
        is actually awaited - a prompt reached for any other reason
        (e.g. the user pressing Enter) is ignored.
        """
        if self._awaiting_command:
            self._finish_reason = "prompt"
            self._command_finished.set()

    def take_finish_reason(self):
        """Returns and clears the reason the last command finished."""
        reason = self._finish_reason
        self._finish_reason = None
        return reason

    def capture_user_activity(self) -> str:
        """
        Returns the terminal content since the previous call (or since
        the last agent command) - i.e. whatever the user typed and ran
        manually while the agent was not executing anything.
        """
        if self._activity_marker is None:
            # First call: report everything since the session started.
            self._activity_marker = getattr(
                self.terminal, "birth_marker", None
            ) or self.terminal.set_marker()
        previous = self._activity_marker
        self._activity_marker = self.terminal.set_marker()
        return self.terminal.capture_content_since(previous)

    def _advance_activity_marker(self):
        """Moves the user-activity marker past content the agent just
        produced, so capture_user_activity won't report it again."""
        self._activity_marker = self.terminal.set_marker()

    def make_tools(self):
        """Returns the LangChain tools bound to this instance."""
        tools_self = self

        @tool
        def tool_terminal_history(
            max_items: Optional[int] = None,
            index: Optional[int] = None,
            char_limit: Optional[int] = None,
        ) -> str:
            """
            Returns previously executed terminal commands with their
            output. Most recent command is index 1. Either give an
            index for a single command, or max_items for the newest N.
            """
            limit = char_limit or _HISTORY_MAX_CHARS
            history = tools_self.executed_commands
            if index is not None:
                if not 1 <= index <= len(history):
                    return (
                        f"No command at index {index} "
                        f"({len(history)} commands in history)."
                    )
                selected = [history[-index]]
            else:
                n = max_items if max_items is not None else len(history)
                selected = history[-n:] if n > 0 else []
            if not selected:
                return "No commands in history."
            return "\n\n".join(
                f"$ {cmd.command}\n"
                f"{_truncate_output(cmd.terminal_content, limit)}"
                for cmd in selected
            )

        @tool
        def tool_run_single_command(command: str) -> str:
            """
            Runs one command line in the terminal, waits until the UI
            signals it finished, captures its output, records it in the
            command history, and returns the captured output.
            """
            tools_self._marker = tools_self.terminal.set_marker()
            tools_self._command_finished.clear()
            tools_self._awaiting_command = True
            tools_self.terminal.send_line(command)
            # Blocked until the shell reaches a prompt (OSC 133;D ->
            # notify_prompt) or the user clicks "click when done".
            tools_self._command_finished.wait()
            tools_self._awaiting_command = False
            # Brief grace: let the last output chunk reach the screen.
            time.sleep(0.05)
            output = tools_self.terminal.capture_content_since(
                tools_self._marker
            )
            tools_self._advance_activity_marker()
            tools_self.executed_commands.append(
                ExecutedCommand(
                    command=command, terminal_content=output
                )
            )
            return output

        return [tool_terminal_history, tool_run_single_command]


# ----------------------------------------------------------------------
# Node prompts
# ----------------------------------------------------------------------

_LEADING_PROMPT = """You are a terminal assistant. The user gave an instruction \
(shown in the conversation). Before running any command, decide whether a \
short Markdown message to the user is helpful - e.g. explaining what you \
are about to do. If a message is useful, output ONLY that Markdown text. \
Otherwise output exactly: NA"""

_COMMAND_PROMPT = """Based on the conversation, output the shell command(s) \
to run in the terminal to fulfill the user's request. Output ONLY the \
command lines - one command per line, no explanations, no Markdown, no \
code fences. If no command should be run (e.g. a pure text answer was \
already given, or the request cannot be handled by a command), output \
exactly: NA"""

_TRAILING_PROMPT = """The command(s) have now run; their captured output is \
in the conversation. Write a short Markdown message to the user reporting \
the result or answering the original question based on that output. \
Rarely, a command may have failed and aborted the chain; in that case \
report which command failed and what the error was. If no message is \
needed, output exactly: NA"""

_SANITY_PROMPT = """The last shell command and its captured terminal \
output are in the conversation. Classify the outcome with exactly one \
of these answers:
OK - the command finished normally (even if its output is empty).
FAIL-AND-INJECT-POSSIBLE - the command finished with an error, and the \
shell still accepts commands (prompt detection could be injected).
FAIL-AND-INJECT-IMPOSSIBLE - the command did not return to a usable \
shell: it is stuck, waiting for input, or the terminal is otherwise \
unusable, so prompt-detection injection would not work.
Answer with exactly one of the three answers, nothing else."""

_JUDGE_PROMPT = """Look at the conversation: the user's request, the commands \
that ran, and their output. Decide whether the task is complete or whether \
a follow-up command is needed. Reply with exactly one word: DONE or FOLLOWUP."""

_HISTORY_ITEMS = 10  # how many recent commands Node_get_history fetches


def _filtered_message(text):
    """
    Returns the message text, or "" if it is an "NA" response:
    "NA" case-insensitively, ignoring all non-letter characters and
    surrounding whitespace.
    """
    letters = "".join(ch for ch in text if ch.isalpha())
    return "" if letters.upper() == "NA" else text


def build_agent_graph(
    llm,
    terminal_tools: "TerminalTools",
    command_started=None,
    command_finished=None,
    display=None,
    checkpointer=None,
):
    """
    Builds and compiles the agent's LangGraph graph.

    :param llm: a LangChain chat model (see agent_factory.get_llm).
    :param terminal_tools: TerminalTools instance bound to the terminal.
    :param command_started: UI callback ``f(command)`` fired before each
        command runs (shows the "click when done" widget).
    :param command_finished: UI callback ``f()`` fired after each command.
    :param display: UI callback ``f(markdown)`` for messages to show in
        the chat pane ("NA" responses never reach it).
    :param checkpointer: optional LangGraph checkpointer (e.g.
        ``InMemorySaver``) for persisting state across invocations.
    :return: a compiled LangGraph graph; invoke it with a state whose
        ``messages`` ends with the user's HumanMessage.
    """
    tool_terminal_history, tool_run_single_command = (
        terminal_tools.make_tools()
    )

    def _ask(prompt, state):
        """Invokes the LLM with a system prompt plus the conversation."""
        return llm.invoke(
            [SystemMessage(prompt)] + state["messages"]
        ).content

    def _show(text):
        """Displays a message in the chat pane via the callback."""
        if text and display is not None:
            display(text)

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def node_user(state: AgentState):
        """Entry point: copies the latest user message into user_request
        and resets the per-turn verdict."""
        request = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                request = msg.content
                break
        return {
            "user_request": request,
            "verdict": "done",
            "inject_prompt": False,
        }

    def node_get_history(state: AgentState):
        """Injects the recent command/output history into the
        conversation as context for the LLM."""
        history = tool_terminal_history.invoke(
            {"max_items": _HISTORY_ITEMS}
        )
        context = f"Recent terminal history:\n{history}"
        # Anything the user typed/ran manually since the last agent
        # step (their commands are not in the history list).
        activity = terminal_tools.capture_user_activity()
        if activity.strip():
            context += (
                "\n\nTerminal content since the last agent step "
                "(includes commands the user ran manually):\n"
                f"{activity}"
            )
        return {"messages": [SystemMessage(context)]}

    def node_generate_leading_message(state: AgentState):
        """Generates the optional pre-command Markdown message. Always
        resets verdict to "done"; only Node_judge_result may set it to
        "followup"."""
        text = _filtered_message(_ask(_LEADING_PROMPT, state))
        _show(text)
        return {
            "leading_message": text,
            "verdict": "done",
            "messages": [AIMessage(text or "[no message]")],
        }

    def node_generate_command(state: AgentState):
        """Generates the command line(s) to run; empty list means the
        request is handled by text alone."""
        raw = _ask(_COMMAND_PROMPT, state)
        if _filtered_message(raw) == "":
            commands = []
        else:
            commands = [
                line.strip()
                for line in raw.splitlines()
                if line.strip()
            ]
        return {
            "pending_commands": commands,
            # Reset the per-command sanity verdict at the start of each
            # chain so a stale failure never aborts a fresh chain.
            "sanity": "",
            "messages": [
                AIMessage(f"Commands:\n{raw}" if commands else "NA")
            ],
        }

    def node_run_command_or_commands(state: AgentState):
        """Router node: pops the next pending command into
        current_command (empty if the queue is drained)."""
        queue = list(state["pending_commands"])
        current = queue.pop(0) if queue else ""
        return {
            "pending_commands": queue,
            "current_command": current,
        }

    def node_run_single_command(state: AgentState):
        """Runs current_command via tool_run_single_command (blocks
        until the UI signals completion), records the result, and adds
        the output to the conversation."""
        command = state["current_command"]
        if command_started is not None:
            command_started(command)
        output = tool_run_single_command.invoke({"command": command})
        reason = terminal_tools.take_finish_reason()
        if command_finished is not None:
            command_finished()
        return {
            "current_command": "",
            "inject_prompt": reason == "inject",
            "executed_commands": [
                terminal_tools.executed_commands[-1]
            ],
            "messages": [
                SystemMessage(
                    f"Command `{command}` finished. Output:\n{output}"
                )
            ],
        }

    def node_sanity_check(state: AgentState):
        """Asks the LLM whether the last command finished OK or
        failed, and whether prompt-detection injection can still work.
        On any parse failure the verdict defaults to "ok"."""
        answer = _ask(_SANITY_PROMPT, state).strip().upper()
        if "IMPOSSIBLE" in answer:
            verdict = "fail-and-inject-impossible"
        elif "FAIL" in answer:
            verdict = "fail-and-inject-possible"
        else:
            verdict = "ok"
        return {"sanity": verdict}

    def node_inject_prompt_detection(state: AgentState):
        """Detects the current (possibly remote) shell and injects the
        appropriate OSC 133;D prompt marker into it - the user clicked
        "Let's do it!". No LLM call."""
        _, message = prompt_command_inject_code.inject_prompt_marker(
            terminal_tools.terminal
        )
        return {
            "inject_prompt": False,
            "messages": [SystemMessage(message)],
        }

    def node_generate_trailing_message(state: AgentState):
        """Generates the post-run Markdown message from the observed
        output."""
        text = _filtered_message(_ask(_TRAILING_PROMPT, state))
        _show(text)
        return {
            "trailing_message": text,
            "messages": [AIMessage(text or "[no message]")],
        }

    def node_judge_result(state: AgentState):
        """Asks the LLM whether the task is done or needs a follow-up
        command."""
        answer = _ask(_JUDGE_PROMPT, state).strip().upper()
        verdict = "followup" if "FOLLOWUP" in answer else "done"
        return {"verdict": verdict}

    # ------------------------------------------------------------------
    # Edge routers
    # ------------------------------------------------------------------

    def _route_after_generate_command(state: AgentState):
        """Run commands if any were generated; otherwise the turn is a
        pure-text reply and ends here."""
        return "run" if state["pending_commands"] else "end"

    def _route_run(state: AgentState):
        """Keep running while the queue has commands; then observe.
        A failed command (per the sanity check) aborts the chain."""
        if state["sanity"] not in ("", "ok"):
            return "observe"
        return "run" if state["current_command"] else "observe"

    def _route_after_single(state: AgentState):
        """After the sanity check: inject prompt detection only if the
        user asked for it AND the shell is still injectable; otherwise
        continue the run loop."""
        if (
            state["inject_prompt"]
            and state["sanity"] != "fail-and-inject-impossible"
        ):
            return "inject"
        return "continue"

    def _route_judge(state: AgentState):
        return state["verdict"]

    # ------------------------------------------------------------------
    # Graph wiring
    # ------------------------------------------------------------------

    graph = StateGraph(AgentState)
    graph.add_node("Node_user", node_user)
    graph.add_node("Node_get_history", node_get_history)
    graph.add_node(
        "Node_generate_leading_message", node_generate_leading_message
    )
    graph.add_node("Node_generate_command", node_generate_command)
    graph.add_node(
        "Node_run_command_or_commands", node_run_command_or_commands
    )
    graph.add_node("Node_run_single_command", node_run_single_command)
    graph.add_node("Node_sanity_check", node_sanity_check)
    graph.add_node(
        "Node_inject_prompt_detection", node_inject_prompt_detection
    )
    graph.add_node(
        "Node_generate_trailing_message", node_generate_trailing_message
    )
    graph.add_node("Node_judge_result", node_judge_result)

    graph.add_edge(START, "Node_user")
    graph.add_edge("Node_user", "Node_get_history")
    graph.add_edge(
        "Node_get_history", "Node_generate_leading_message"
    )
    graph.add_edge(
        "Node_generate_leading_message", "Node_generate_command"
    )
    graph.add_conditional_edges(
        "Node_generate_command",
        _route_after_generate_command,
        {"run": "Node_run_command_or_commands", "end": END},
    )
    graph.add_conditional_edges(
        "Node_run_command_or_commands",
        _route_run,
        {
            "run": "Node_run_single_command",
            "observe": "Node_generate_trailing_message",
        },
    )
    graph.add_edge("Node_run_single_command", "Node_sanity_check")
    graph.add_conditional_edges(
        "Node_sanity_check",
        _route_after_single,
        {
            "inject": "Node_inject_prompt_detection",
            "continue": "Node_run_command_or_commands",
        },
    )
    graph.add_edge(
        "Node_inject_prompt_detection", "Node_run_command_or_commands"
    )
    graph.add_edge(
        "Node_generate_trailing_message", "Node_judge_result"
    )
    graph.add_conditional_edges(
        "Node_judge_result",
        _route_judge,
        {"followup": "Node_get_history", "done": END},
    )
    return graph.compile(checkpointer=checkpointer)

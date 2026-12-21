"""
Shell-aware injection of the OSC 133;D "prompt shown" marker.

The agent knows a command has finished when the shell prints its next
prompt; the terminal detects that via the OSC 133;D sequence emitted
by the shell itself. For the *local* bash this is set at spawn time
(TerminalPane._spawn_env, PROMPT_COMMAND). This module handles the
runtime case: after the user (or the agent) has entered a different
shell - a subshell, or a remote shell over ssh/docker exec - we probe
the foreground shell through the pty and inject the hook that shell
understands.

Usage::

    ok, message = inject_prompt_marker(terminal)

Detection works by sending echo commands that print a
``__AT_SHELL__=<value>`` tag. Each probe only produces a meaningful
value in one shell family (syntax errors elsewhere), so the first
probe that yields a usable tag wins. The output is read back via
TerminalPane.set_marker()/capture_content_since().

Author: Asher Stern
Date: December 21, 2026
"""

import re
import time

_TAG = "__AT_SHELL__"
_TAG_RE = re.compile(r"__AT_SHELL__=(\S*)")

# Ordered probes: (command_line, normalizer-or-None).
# Each command prints __AT_SHELL__=<shell name> only in its own family.
_PROBES = [
    # POSIX shells: bash, sh, dash, zsh, ksh. $$ and $(...) are POSIX;
    # `=` after -o suppresses the header, printing just the command name.
    (
        'echo __AT_SHELL__=$(ps -p $$ -o comm= 2>/dev/null '
        '|| basename $0)',
        None,
    ),
    # fish: (cmd) substitution; a syntax error in POSIX shells.
    (
        'echo __AT_SHELL__=(basename (status filename))',
        None,
    ),
    # PowerShell / pwsh: $(...) expands $Host.Name -> e.g. ConsoleHost.
    (
        'Write-Output "__AT_SHELL__=$($Host.Name)"',
        None,
    ),
    # cmd.exe: %COMSPEC% expands to the cmd path.
    (
        'echo __AT_SHELL__=%COMSPEC%',
        None,
    ),
]

# How each shell is told to emit \033]133;D\007 before every prompt.
_INJECTIONS = {
    "bash": 'PROMPT_COMMAND=\'printf "\\033]133;D\\007"\'',
    "zsh": "precmd() { printf '\\033]133;D\\007' }",
    # POSIX sh has no hook; PS1 is re-expanded each prompt, so a
    # command substitution inside it runs before every prompt.
    "sh": "PS1='`printf \"\\033]133;D\\007\"`'\"$PS1\"",
    "dash": "PS1='`printf \"\\033]133;D\\007\"`'\"$PS1\"",
    "ksh": "PS1='`printf \"\\033]133;D\\007\"`'\"$PS1\"",
    "fish": "function __at_prompt --on-event fish_prompt; "
            "printf '\\033]133;D\\007'; end",
    # PowerShell's prompt is a function; redefine it to emit the
    # marker then the standard prompt text.
    "powershell": (
        'function prompt { "$([char]27)]133;D$([char]7)'
        'PS $($executionContext.SessionState.Path.CurrentLocation)> " }'
    ),
    # cmd's PROMPT meta-strings: $E is ESC, $E\ terminates the OSC.
    "cmd": "PROMPT=$E]133;D$E\\$P$G",
}

# Normalization of probe results to _INJECTIONS keys.
_NAME_MAP = {
    "consolehost": "powershell",
    "pwsh": "powershell",
    "powershell": "powershell",
    "powershell.exe": "powershell",
    "cmd": "cmd",
    "cmd.exe": "cmd",
    "-bash": "bash",
    "-sh": "sh",
    "-zsh": "zsh",
    "-ksh": "ksh",
    "-fish": "fish",
}


def _normalize_shell(raw: str) -> str | None:
    """Maps a raw probe value to a canonical shell name, or None."""
    value = raw.strip().lower()
    if not value or "$" in value or "%" in value:
        # Empty or still contains unexpanded substitution markers:
        # the probe ran in the wrong shell.
        return None
    value = value.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return _NAME_MAP.get(value, value if value in _INJECTIONS else None)


def detect_shell(terminal, timeout: float = 1.5) -> str | None:
    """
    Probes the terminal's foreground shell by sending echo commands
    that only resolve correctly in one shell family. Returns the
    canonical shell name (a key of _INJECTIONS) or None.
    """
    for command, _ in _PROBES:
        marker = terminal.set_marker()
        terminal.send_line(command)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            text = terminal.capture_content_since(marker)
            matches = _TAG_RE.findall(text)
            if matches:
                # The echoed probe command itself contains the tag
                # (e.g. "__AT_SHELL__=$(ps ...)"), so skip values that
                # still hold unexpanded substitution syntax and take
                # the first value that maps to a real shell name.
                for value in matches:
                    shell = _normalize_shell(value)
                    if shell:
                        return shell
                # Tag(s) seen but none usable: try the next probe.
                break
            time.sleep(0.1)
    return None


def injection_command_for(shell: str | None) -> str | None:
    """Returns the command line that installs the prompt marker hook
    for the given shell, or None if unsupported."""
    return _INJECTIONS.get(shell or "")


def inject_prompt_marker(terminal, timeout: float = 1.5) -> tuple[bool, str]:
    """
    Detects the foreground shell and injects the OSC 133;D prompt
    marker hook into it. Returns (success, human-readable message).
    """
    shell = detect_shell(terminal, timeout=timeout)
    if shell is None:
        return (
            False,
            "Could not detect the current shell. Prompt "
            "auto-detection was not injected; keep using "
            "'click when done'.",
        )
    command = injection_command_for(shell)
    if command is None:
        return (
            False,
            f"Detected shell {shell!r}, but no prompt-marker "
            f"injection is available for it; keep using "
            f"'click when done'.",
        )
    terminal.send_line(command)
    return (
        True,
        f"Prompt auto-detection was injected into the {shell} shell.",
    )

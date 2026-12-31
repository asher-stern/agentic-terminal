# Agentic Terminal

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-framework-1C3C3C.svg)](https://github.com/langchain-ai/langchain)
[![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C.svg)](https://github.com/langchain-ai/langgraph)

**Agentic terminal: your AI agent to work with a command line terminal.**

*Powered by
[LangChain](https://github.com/langchain-ai/langchain) and
[LangGraph](https://github.com/langchain-ai/langgraph).*

A desktop application, consists of:
1. An AI agent that plans and runs shell commands for you.
2. A real embedded terminal (bottom pane) that you can type in yourself.

This app is BYOK — you supply your own LLM API key. 

![Agentic Terminal](docs/screenshot.png)

## Features

- **AI-driven terminal**: describe a task in the chat, and the agent
  generates and runs the commands in the embedded terminal, reporting
  the captured output back to you.
- **Bring Your Own Key**: API keys are stored encrypted in a
  per-user config file (`platformdirs` location), secured by either keyring or a password.
- **Multi-provider via LangChain**: OpenAI, Anthropic, Google Gemini
  and xAI natively, plus any OpenAI-compatible endpoint (Qwen,
  DeepSeek, OpenRouter, Ollama, LM Studio, or a custom base URL).

## Installation & Running

```bash
pip install -r requirements.txt
python src/agentic_terminal_package/agentic_terminal_ui_code.py
```

(Note: a [virtual-env](https://docs.python.org/3/library/venv.html) is recommended.)

Choose a provider, enter the model name and your API key, and enjoy the ride.

## License

MIT — see [LICENSE](LICENSE).

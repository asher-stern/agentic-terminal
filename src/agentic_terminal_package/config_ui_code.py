"""
The configuration screen of the agentic terminal application.

A form backed by ``agent_factory.AgentConfig`` that lets the user:

- pick the default provider and model,
- enter the API key for a provider,
- choose the security method ("no" / "password" / "keyring"),
- set (or keep) the custom password for "password" mode,
- optionally define a custom OpenAI-compatible provider by giving it
  a name and a base-url.

The screen is shown at startup when no usable configuration exists
(and whenever the stored configuration is password-locked, since the
app cannot build the LLM until it is unlocked), and is reachable from
the main screen via the settings button.

Installations:
pip install 'flet[all]'

Author: Asher Stern
Date: December 21, 2026
"""

import flet as ft

try:
    from agentic_terminal_package.delete_settings_code import (
        delete_all_settings,
    )
    from agentic_terminal_package.agent_factory import (
        METHOD_KEYRING,
        METHOD_NO,
        METHOD_PASSWORD,
        AgentConfig,
        _keyring_available,
        known_providers,
    )
except ImportError:  # running the app files directly as scripts
    from delete_settings_code import delete_all_settings
    from agent_factory import (
        METHOD_KEYRING,
        METHOD_NO,
        METHOD_PASSWORD,
        AgentConfig,
        _keyring_available,
        known_providers,
    )


_CUSTOM_PROVIDER = "custom (OpenAI-compatible)..."

_TEXT_SIZE = 24
_LABEL_SIZE = 18
_FORM_WIDTH = 640
_LABEL_STYLE = ft.TextStyle(size=_LABEL_SIZE)
_HINT_STYLE = ft.TextStyle(size=_LABEL_SIZE)


def _dd_option(key: str, text: str) -> ft.dropdown.Option:
    """A dropdown option whose menu item uses the large font."""
    return ft.dropdown.Option(
        key, content=ft.Text(text, size=_TEXT_SIZE)
    )


# Display labels for the security-method dropdown. The option key is
# the label itself, so the closed combo box shows exactly the text the
# user clicked.
_METHOD_LABELS = {
    METHOD_NO: "Unsafe: no encryption",
    METHOD_PASSWORD: "Encrypt with my password",
    METHOD_KEYRING: "Encrypt with OS keyring",
}
_LABEL_TO_METHOD = {v: k for k, v in _METHOD_LABELS.items()}

# Where each major provider documents its available model names.
_PROVIDER_MODEL_DOCS = {
    "openai": "https://developers.openai.com/api/docs/models",
    "gemini": "https://aistudio.google.com/docs/models",
    "anthropic": "https://platform.claude.com/docs/en/resources/overview",
    "xai": "https://docs.grok.com/developers/models",
    "qwen": "https://www.qwencloud.com/models",
    "deepseek": "https://api-docs.deepseek.com/quick_start/pricing/",
}



class ConfigScreen(ft.Container):
    """
    A configuration form for the BYOK settings.

    ``on_done(result)`` is called when the user finishes: ``"saved"``
    if the configuration was saved (the app should (re)build the
    agent), ``"cancelled"`` if the user cancelled an edit session, or
    ``"deleted"`` if the user deleted all settings (the app should
    show the first-run screen).
    """

    def __init__(self, config: AgentConfig, on_done, allow_cancel: bool):
        super().__init__(
            expand=True,
            padding=20,
            # Frame the form at the horizontal center of the window.
            alignment=ft.Alignment(0, -1),
        )
        self._config = config
        self._on_done = on_done
        self._locked = config.requires_password()

        # --- provider selection --------------------------------------
        providers = known_providers()
        default_provider = config.default_provider
        if default_provider and default_provider not in providers:
            # A stored custom provider name (provider-options based).
            providers.append(default_provider)
        self._provider_dd = ft.Dropdown(
            label="Provider",
            options=[_dd_option(p, p) for p in providers]
            + [_dd_option(_CUSTOM_PROVIDER, _CUSTOM_PROVIDER)],
            value=default_provider or providers[0],
            on_select=self._on_provider_select,
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
        )
        self._custom_provider_tf = ft.TextField(
            label="Custom provider name",
            hint_text="e.g. my-vllm",
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
            visible=False,
        )
        self._base_url_tf = ft.TextField(
            label="Base URL (optional)",
            hint_text="leave blank when using any of the major vendors",
            value=config.provider_base_url(self._provider_dd.value) or "",
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
            visible=True,
        )

        # --- key / model ---------------------------------------------
        self._api_key_tf = ft.TextField(
            label="API key",
            hint_text="leave empty to keep the stored key",
            password=True,
            can_reveal_password=True,
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
        )
        self._remember_key_cb = ft.Checkbox(
            label=ft.Text(
                "Remember key in the config file "
                "(uncheck to use it for this session only)",
                size=_LABEL_SIZE,
                width=_FORM_WIDTH - 60,
            ),
            value=True,
        )
        self._model_tf = ft.TextField(
            label="Model name",
            value=config.default_model or "",
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
        )
        self._model_docs_link = ft.Text(size=_LABEL_SIZE, visible=False)
        self._sync_model_docs_link()

        # --- security -------------------------------------------------
        self._method_dd = ft.Dropdown(
            label="Security method",
            options=[
                _dd_option(label, label)
                for label in _LABEL_TO_METHOD
            ],
            value=_METHOD_LABELS[config.security_method],
            on_select=self._on_method_select,
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
        )
        self._current_pw_tf = ft.TextField(
            label="Current password (required to edit)",
            password=True,
            can_reveal_password=True,
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
            visible=self._locked,
        )
        self._new_pw_tf = ft.TextField(
            label="New password",
            password=True,
            can_reveal_password=True,
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
            visible=False,
        )
        self._confirm_pw_tf = ft.TextField(
            label="Confirm new password",
            password=True,
            can_reveal_password=True,
            width=_FORM_WIDTH,
            text_size=_TEXT_SIZE,
            label_style=_LABEL_STYLE,
            hint_style=_HINT_STYLE,
            visible=False,
        )
        self._sync_pw_visibility()

        self._error_text = ft.Text(
            "", color=ft.Colors.RED_400,
            size=_LABEL_SIZE, visible=False
        )

        buttons = [
            ft.FilledButton("Save", on_click=self._on_save,
                            style=ft.ButtonStyle(
                                text_style=ft.TextStyle(size=_TEXT_SIZE))),
        ]
        if allow_cancel:
            buttons.append(
                ft.OutlinedButton("Cancel", on_click=self._on_cancel,
                              style=ft.ButtonStyle(
                                  text_style=ft.TextStyle(size=_TEXT_SIZE)))
            )
        # Two-step confirm: first click asks for confirmation.
        self._delete_btn = ft.TextButton(
            "Delete all settings",
            style=ft.ButtonStyle(
                color=ft.Colors.RED_400,
                text_style=ft.TextStyle(size=_LABEL_SIZE)),
            on_click=self._on_delete,
        )
        self._delete_armed = False

        form = ft.Column(
            controls=[
                ft.Text("Agentic Terminal - Configuration", size=34),
                self._provider_dd,
                self._custom_provider_tf,
                self._base_url_tf,
                self._model_tf,
                self._model_docs_link,
                self._api_key_tf,
                self._remember_key_cb,
                self._method_dd,
                self._current_pw_tf,
                self._new_pw_tf,
                self._confirm_pw_tf,
                self._error_text,
                ft.Row(buttons, spacing=12),
                self._delete_btn,
            ],
            spacing=14,
            width=_FORM_WIDTH,
            horizontal_alignment=ft.CrossAxisAlignment.START,
        )
        # The frame is centered as one unit; its fields share a left edge.
        frame = ft.Container(
            content=form,
            padding=30,
            border=ft.Border.all(1, ft.Colors.GREY_400),
            border_radius=12,
        )
        self.content = ft.Column(
            controls=[frame],
            scroll=ft.ScrollMode.AUTO,
        )

    # ------------------------------------------------------------------
    # Field interactivity
    # ------------------------------------------------------------------

    def _is_custom_provider(self) -> bool:
        return self._provider_dd.value == _CUSTOM_PROVIDER

    def _selected_provider(self) -> str:
        if self._is_custom_provider():
            return (self._custom_provider_tf.value or "").strip()
        return self._provider_dd.value

    def _on_provider_select(self, e):
        custom = self._is_custom_provider()
        self._custom_provider_tf.visible = custom
        self._base_url_tf.value = (
            "" if custom else self._config.provider_base_url(
                self._provider_dd.value
            ) or ""
        )
        self._sync_model_docs_link()
        self._safe_update()

    def _sync_model_docs_link(self):
        """Shows a link to the provider's model list, when known."""
        url = _PROVIDER_MODEL_DOCS.get(self._selected_provider())
        if url:
            self._model_docs_link.spans = [
                ft.TextSpan(
                    "See available model names",
                    url=url,
                    style=ft.TextStyle(
                        color=ft.Colors.BLUE_700,
                        decoration=ft.TextDecoration.UNDERLINE,
                    ),
                )
            ]
            self._model_docs_link.visible = True
        else:
            self._model_docs_link.visible = False

    def _on_method_select(self, e):
        self._sync_pw_visibility()
        self._safe_update()

    def _safe_update(self):
        """Updates the control only when it is on a page."""
        try:
            self.update()
        except RuntimeError:
            pass

    def _sync_pw_visibility(self):
        wants_password = (
            _LABEL_TO_METHOD.get(self._method_dd.value)
            == METHOD_PASSWORD
        )
        self._new_pw_tf.visible = wants_password
        self._confirm_pw_tf.visible = wants_password

    def _error(self, message: str):
        self._error_text.value = message
        self._error_text.visible = True
        self._safe_update()

    # ------------------------------------------------------------------
    # Save / cancel
    # ------------------------------------------------------------------

    def _on_save(self, e):
        cfg = self._config
        try:
            # Unlock first if the stored config is password-protected.
            if self._locked:
                current = self._current_pw_tf.value or ""
                if not cfg.unlock(current):
                    self._error("Wrong current password.")
                    return
                self._locked = False

            method = _LABEL_TO_METHOD.get(self._method_dd.value)
            if method is None:
                self._error("Select a security method.")
                return
            if method == METHOD_PASSWORD:
                new_pw = self._new_pw_tf.value or ""
                if new_pw != (self._confirm_pw_tf.value or ""):
                    self._error("New passwords do not match.")
                    return
                if not new_pw:
                    # Keep the existing password: reuse the unlocked one.
                    new_pw = self._current_pw_tf.value or ""
                    if not new_pw:
                        self._error(
                            "Enter a password for 'password' mode."
                        )
                        return
                cfg.set_security_method(METHOD_PASSWORD, new_pw)
            else:
                if method == METHOD_KEYRING and not _keyring_available():
                    self._error(
                        "No OS keyring backend is available on this "
                        "system; choose another security method."
                    )
                    return
                if method != cfg.security_method:
                    cfg.set_security_method(method)

            provider = self._selected_provider()
            if not provider:
                self._error("Select a provider.")
                return
            base_url = (self._base_url_tf.value or "").strip()
            if self._is_custom_provider() and not base_url:
                self._error(
                    "A custom provider needs a base-url."
                )
                return
            if base_url:
                cfg.set_provider_base_url(provider, base_url)

            api_key = (self._api_key_tf.value or "").strip()
            if api_key:
                if self._remember_key_cb.value:
                    cfg.set_api_key(provider, api_key)
                else:
                    cfg.set_session_api_key(provider, api_key)
            elif not cfg.has_api_key(provider):
                self._error("Enter an API key for the provider.")
                return

            model = (self._model_tf.value or "").strip()
            if not model:
                self._error("Enter a default model name.")
                return
            cfg.default_provider = provider
            cfg.default_model = model
            cfg.save()
        except Exception as exc:
            self._error(str(exc))
            return
        self._on_done("saved")

    def _on_cancel(self, e):
        self._on_done("cancelled")

    def _on_delete(self, e):
        """
        First click asks for confirmation; second click deletes the
        config file and the keyring entry, then reports "deleted" so
        the app resets to its first-run state.
        """
        if not self._delete_armed:
            self._delete_armed = True
            self._delete_btn.content = (
                "Really delete everything? Click again to confirm."
            )
            self._safe_update()
            return
        delete_all_settings()
        self._on_done("deleted")

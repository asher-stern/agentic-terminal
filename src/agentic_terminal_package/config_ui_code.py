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
    from agentic_terminal_package.agent_factory import (
        METHOD_KEYRING,
        METHOD_NO,
        METHOD_PASSWORD,
        AgentConfig,
        _keyring_available,
        known_providers,
    )
except ImportError:  # running the app files directly as scripts
    from agent_factory import (
        METHOD_KEYRING,
        METHOD_NO,
        METHOD_PASSWORD,
        AgentConfig,
        _keyring_available,
        known_providers,
    )


_CUSTOM_PROVIDER = "custom (OpenAI-compatible)..."


class ConfigScreen(ft.Container):
    """
    A configuration form for the BYOK settings.

    ``on_done(saved: bool)`` is called when the user finishes: True if
    the configuration was saved (and the app should (re)build the
    agent), False if the user cancelled an edit session.
    """

    def __init__(self, config: AgentConfig, on_done, allow_cancel: bool):
        super().__init__(expand=True, padding=20)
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
            options=[ft.dropdown.Option(p) for p in providers]
            + [ft.dropdown.Option(_CUSTOM_PROVIDER)],
            value=default_provider or providers[0],
            on_select=self._on_provider_select,
            width=380,
        )
        self._custom_provider_tf = ft.TextField(
            label="Custom provider name",
            hint_text="e.g. my-vllm",
            width=380,
            visible=False,
        )
        self._base_url_tf = ft.TextField(
            label="Base URL (OpenAI-compatible endpoint)",
            hint_text="https://host/v1",
            value=config.provider_base_url(self._provider_dd.value) or "",
            width=380,
            visible=True,
        )

        # --- key / model ---------------------------------------------
        self._api_key_tf = ft.TextField(
            label="API key",
            hint_text="leave empty to keep the stored key",
            password=True,
            can_reveal_password=True,
            width=380,
        )
        self._remember_key_cb = ft.Checkbox(
            label="Remember key in the config file "
                  "(uncheck to use it for this session only)",
            value=True,
        )
        self._model_tf = ft.TextField(
            label="Default model",
            value=config.default_model or "",
            width=380,
        )

        # --- security -------------------------------------------------
        self._method_dd = ft.Dropdown(
            label="Security method",
            options=[
                ft.dropdown.Option(METHOD_NO, "Encrypt with built-in key"),
                ft.dropdown.Option(
                    METHOD_PASSWORD, "Encrypt with my password"
                ),
                ft.dropdown.Option(
                    METHOD_KEYRING, "Encrypt with OS keyring"
                ),
            ],
            value=config.security_method,
            on_select=self._on_method_select,
            width=380,
        )
        self._current_pw_tf = ft.TextField(
            label="Current password (required to edit)",
            password=True,
            can_reveal_password=True,
            width=380,
            visible=self._locked,
        )
        self._new_pw_tf = ft.TextField(
            label="New password",
            password=True,
            can_reveal_password=True,
            width=380,
            visible=False,
        )
        self._confirm_pw_tf = ft.TextField(
            label="Confirm new password",
            password=True,
            can_reveal_password=True,
            width=380,
            visible=False,
        )
        self._sync_pw_visibility()

        self._error_text = ft.Text(
            "", color=ft.Colors.RED_400, visible=False
        )

        buttons = [
            ft.FilledButton("Save", on_click=self._on_save),
        ]
        if allow_cancel:
            buttons.append(
                ft.OutlinedButton("Cancel", on_click=self._on_cancel)
            )

        self.content = ft.Column(
            controls=[
                ft.Text("Agentic Terminal - Configuration", size=24),
                self._provider_dd,
                self._custom_provider_tf,
                self._base_url_tf,
                self._api_key_tf,
                self._remember_key_cb,
                self._model_tf,
                self._method_dd,
                self._current_pw_tf,
                self._new_pw_tf,
                self._confirm_pw_tf,
                self._error_text,
                ft.Row(buttons, spacing=12),
            ],
            spacing=14,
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
        self._safe_update()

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
        wants_password = self._method_dd.value == METHOD_PASSWORD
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

            method = self._method_dd.value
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
            elif method != cfg.security_method:
                if method == METHOD_KEYRING and not _keyring_available():
                    self._error(
                        "No OS keyring backend is available on this "
                        "system; choose another security method."
                    )
                    return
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
        self._on_done(True)

    def _on_cancel(self, e):
        self._on_done(False)

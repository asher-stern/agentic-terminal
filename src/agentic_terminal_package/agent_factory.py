"""
Configuration and LLM factory for the agentic terminal application.

BYOK (bring your own keys): provider API keys are stored in a YAML
configuration file under the user's per-OS config directory
(platformdirs). Every key is Fernet-encrypted per field; the
``security-method`` field selects how the Fernet key is obtained:

* ``"no"``       - encrypted with a hard-coded default Fernet key.
                   Obfuscation only (the key is in the source code).
* ``"password"`` - double encryption: first with the hard-coded default
                   key, then with a key derived (PBKDF2) from the user's
                   password. The extra layer only deters an attacker who
                   never reads this source code.
* ``"keyring"``  - encrypted with a random Fernet key kept in the OS
                   keyring (Secret Service / Keychain / Credential
                   Manager).

The file also stores ``default-provider`` and ``default-model`` so the
user does not have to select them on every launch.

Example configuration file::

    security-method: password            # "no" | "password" | "keyring"
    kdf-salt: <urlsafe-b64>              # only for "password" mode
    unlock-check: <fernet token>         # password canary, "password" only
    default-provider: openai
    default-model: gpt-5.6-luna
    keys:                                # Fernet token per provider
      openai: gAAAAA...
      anthropic: gAAAAA...
    provider-options:                    # optional, per provider
      my-vllm:                           # a custom OpenAI-compatible
        base-url: https://gpu.internal/v1  # endpoint; enables using it
      openai:                            #   as a provider name
        base-url: https://proxy.corp/v1  # overrides the preset URL

Supported provider names for ``keys``/``default-provider`` are the
registry entries below (``openai``, ``anthropic``, ``gemini``, ``xai``,
``qwen``, ``deepseek``, ``openrouter``, ``ollama``, ``lmstudio``) plus
any custom name that has a ``base-url`` under ``provider-options``
(OpenAI-compatible API assumed). OpenAI-compatible providers reuse
``langchain_openai.ChatOpenAI`` with a different ``base_url``.

Author: Asher Stern
Date: December 20, 2026
"""

import base64
import importlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

import yaml
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from langchain_core.language_models import BaseChatModel
from platformdirs import user_config_dir

_APP_NAME = "agentic-terminal"
_CONFIG_FILENAME = "config.yaml"
_KEYRING_SERVICE = _APP_NAME
_KEYRING_USERNAME = "fernet-key"

# A valid Fernet key generated once and hard-coded here. This provides
# obfuscation only - it is not a security boundary, since it ships with
# the source code.
_DEFAULT_FERNET_KEY = b"9KlO2jZbq_jw9C6oIICB36EYkPSrgIW2QFkLunyXwwk="

_PBKDF2_ITERATIONS = 600_000

# Fixed plaintext encrypted into the "unlock-check" field in password
# mode; decrypting it proves the entered password is correct.
_UNLOCK_CANARY = b"agentic-terminal-unlock-check"

# Pip package that provides each provider's chat-model module, used in
# error messages when the package is not installed.
_PROVIDER_PIP_NAMES = {
    "langchain_openai": "langchain-openai",
    "langchain_anthropic": "langchain-anthropic",
    "langchain_google_genai": "langchain-google-genai",
    "langchain_xai": "langchain-xai",
}


@dataclass(frozen=True)
class _Provider:
    """How to construct the LangChain chat model for a provider."""

    module: str
    cls_name: str
    base_url: str | None = None  # OpenAI-compatible preset endpoint


# Provider registry. Entries whose provider exposes an OpenAI-compatible
# API reuse langchain_openai.ChatOpenAI with a preset base_url.
_PROVIDERS: dict[str, _Provider] = {
    "openai": _Provider("langchain_openai", "ChatOpenAI"),
    "anthropic": _Provider("langchain_anthropic", "ChatAnthropic"),
    "gemini": _Provider(
        "langchain_google_genai", "ChatGoogleGenerativeAI"
    ),
    "xai": _Provider("langchain_xai", "ChatXAI"),
    "qwen": _Provider(
        "langchain_openai",
        "ChatOpenAI",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    ),
    "deepseek": _Provider(
        "langchain_openai", "ChatOpenAI", base_url="https://api.deepseek.com"
    ),
    "openrouter": _Provider(
        "langchain_openai",
        "ChatOpenAI",
        base_url="https://openrouter.ai/api/v1",
    ),
    "ollama": _Provider(
        "langchain_openai",
        "ChatOpenAI",
        base_url="http://localhost:11434/v1",
    ),
    "lmstudio": _Provider(
        "langchain_openai",
        "ChatOpenAI",
        base_url="http://localhost:1234/v1",
    ),
}


def known_providers() -> list[str]:
    """All provider names in the registry (installed or not)."""
    return list(_PROVIDERS.keys())


def supported_providers() -> list[str]:
    """Registry provider names whose LangChain package is importable."""
    return [
        name
        for name, p in _PROVIDERS.items()
        if importlib.util.find_spec(p.module) is not None
    ]


def _load_chat_class(provider_name: str, module_name: str, cls_name: str):
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        pip_name = _PROVIDER_PIP_NAMES.get(module_name, module_name)
        raise RuntimeError(
            f"Provider {provider_name!r} requires the {pip_name!r} "
            f"package. Install it with: pip install {pip_name}"
        )
    return getattr(module, cls_name)


METHOD_NO = "no"
METHOD_PASSWORD = "password"
METHOD_KEYRING = "keyring"
_SECURITY_METHODS = (METHOD_NO, METHOD_PASSWORD, METHOD_KEYRING)


def get_llm():
    """Convenience wrapper: load the config file and build the LLM."""
    return AgentConfig.load().get_llm()


class AgentConfig:
    """
    Reads/writes the agentic-terminal YAML configuration file and
    provides the decrypted provider keys plus LLM construction.

    Typical usage::

        cfg = AgentConfig.load()
        if cfg.requires_password():
            cfg.unlock(password)
        llm = cfg.get_llm()
    """

    def __init__(self, path: Path, data: dict):
        self._path = path
        self._data = data
        self._data.setdefault("security-method", METHOD_KEYRING)
        self._data.setdefault("keys", {})
        self._unlocked_key: bytes | None = None
        # Keys kept only in memory (session-only); never written to the
        # config file, gone when the app exits.
        self._session_keys: dict[str, str] = {}

    # ---------- loading / saving ----------

    @classmethod
    def config_path(cls) -> Path:
        return Path(user_config_dir(_APP_NAME)) / _CONFIG_FILENAME

    @classmethod
    def load(cls, path: Path | None = None) -> "AgentConfig":
        path = path or cls.config_path()
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        else:
            data = {}
        return cls(path, data)

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self._data, f, default_flow_style=False)
        os.chmod(self._path, stat.S_IRUSR | stat.S_IWUSR)

    # ---------- security method ----------

    @property
    def security_method(self) -> str:
        return self._data["security-method"]

    def set_security_method(
        self, method: str, password: str | None = None
    ) -> None:
        """
        Switches the security method, re-encrypting every stored key.
        For "password", a non-empty password is required. For "keyring",
        falls back to "password" when no keyring backend is available.
        """
        if method not in _SECURITY_METHODS:
            raise ValueError(f"Unknown security method: {method!r}")
        plaintexts = {
            provider: self.get_api_key(provider)
            for provider in self.list_providers()
        }

        new_salt = None
        if method == METHOD_PASSWORD:
            if not password:
                raise ValueError(
                    "A password is required for 'password' mode."
                )
            new_salt = base64.urlsafe_b64encode(os.urandom(16)).decode(
                "ascii"
            )
            self._unlocked_key = password.encode("utf-8")
            self._data["kdf-salt"] = new_salt
            # Canary token lets unlock() verify the password even when
            # no API keys are stored yet.
            self._data["unlock-check"] = (
                self._password_fernet()
                .encrypt(_UNLOCK_CANARY)
                .decode("ascii")
            )
        elif method == METHOD_KEYRING:
            if not _keyring_available():
                # No backend to hold the key: degrade to password mode.
                self.set_security_method(METHOD_PASSWORD, password)
                return
            self._unlocked_key = None
        else:
            self._unlocked_key = None

        old_method = self._data["security-method"]
        self._data["security-method"] = method
        if old_method == METHOD_PASSWORD and method != METHOD_PASSWORD:
            self._data.pop("kdf-salt", None)
            self._data.pop("unlock-check", None)

        for provider, key in plaintexts.items():
            self.set_api_key(provider, key)
        self.save()

    def requires_password(self) -> bool:
        return self.security_method == METHOD_PASSWORD

    def unlock(self, password: str) -> bool:
        """
        Verifies the user password for 'password' mode by decrypting the
        "unlock-check" canary written when the mode was enabled. Returns
        True on success. For non-password modes it always returns True.
        """
        if self.security_method != METHOD_PASSWORD:
            return True
        canary = self._data.get("unlock-check")
        if canary is None:
            raise RuntimeError(
                "Configuration is in 'password' mode but has no "
                "'unlock-check' field."
            )
        try:
            self._unlocked_key = password.encode("utf-8")
            self._password_fernet().decrypt(canary.encode("ascii"))
            return True
        except InvalidToken:
            self._unlocked_key = None
            return False

    # ---------- encryption internals ----------

    def _password_fernet(self) -> Fernet:
        if self._unlocked_key is None:
            raise RuntimeError(
                "Configuration is locked: call unlock(password) first."
            )
        salt_b64 = self._data.get("kdf-salt")
        if not salt_b64:
            raise RuntimeError(
                "Configuration is in 'password' mode but has no kdf-salt."
            )
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        return Fernet(_derive_fernet_key(self._unlocked_key.decode("utf-8"), salt))

    def _encrypt_value(self, plaintext: str) -> str:
        method = self.security_method
        default_layer = Fernet(_DEFAULT_FERNET_KEY).encrypt(
            plaintext.encode("utf-8")
        )
        if method == METHOD_NO:
            return default_layer.decode("ascii")
        if method == METHOD_PASSWORD:
            return self._password_fernet().encrypt(default_layer).decode(
                "ascii"
            )
        # keyring
        return (
            Fernet(_keyring_load_key()).encrypt(default_layer).decode("ascii")
        )

    def _decrypt_value(self, token: str) -> str:
        method = self.security_method
        data = token.encode("ascii")
        if method == METHOD_NO:
            pass
        elif method == METHOD_PASSWORD:
            data = self._password_fernet().decrypt(data)
        elif method == METHOD_KEYRING:
            if not _keyring_available():
                raise RuntimeError(
                    "This configuration is encrypted with a key stored in "
                    "the OS keyring, but no keyring backend is available."
                )
            data = Fernet(_keyring_load_key()).decrypt(data)
        else:
            raise ValueError(f"Unknown security method: {method!r}")
        return Fernet(_DEFAULT_FERNET_KEY).decrypt(data).decode("utf-8")

    # ---------- keys ----------

    def set_api_key(self, provider: str, api_key: str) -> None:
        self._data["keys"][provider] = self._encrypt_value(api_key)

    def set_session_api_key(self, provider: str, api_key: str) -> None:
        """Stores a key in memory only; it is never saved to the file."""
        self._session_keys[provider] = api_key

    def get_api_key(self, provider: str) -> str:
        if provider in self._session_keys:
            return self._session_keys[provider]
        token = self._data["keys"].get(provider)
        if token is None:
            raise RuntimeError(
                f"No API key stored for provider {provider!r}."
            )
        return self._decrypt_value(token)

    def has_api_key(self, provider: str) -> bool:
        """True if a key exists for the provider (session or file)."""
        return (
            provider in self._session_keys
            or provider in self._data["keys"]
        )

    def remove_api_key(self, provider: str) -> None:
        self._data["keys"].pop(provider, None)

    def list_providers(self) -> list[str]:
        return list(self._data["keys"].keys())

    # ---------- default provider / model ----------

    @property
    def default_provider(self) -> str | None:
        return self._data.get("default-provider")

    @default_provider.setter
    def default_provider(self, provider: str) -> None:
        self._data["default-provider"] = provider

    @property
    def default_model(self) -> str | None:
        return self._data.get("default-model")

    @default_model.setter
    def default_model(self, model: str) -> None:
        self._data["default-model"] = model

    # ---------- provider options ----------

    def provider_base_url(self, provider: str) -> str | None:
        """The user-configured base-url override for a provider, if any."""
        options = self._data.get("provider-options") or {}
        return (options.get(provider) or {}).get("base-url")

    def set_provider_base_url(self, provider: str, url: str | None) -> None:
        """
        Sets (or clears, with None) the base-url for a provider. Setting a
        base-url for a name outside the registry defines a custom
        OpenAI-compatible provider.
        """
        options = self._data.setdefault("provider-options", {})
        entry = options.setdefault(provider, {})
        if url is None:
            entry.pop("base-url", None)
            if not entry:
                options.pop(provider, None)
        else:
            entry["base-url"] = url
        if not options:
            self._data.pop("provider-options", None)

    # ---------- LLM ----------

    def get_llm(
        self, provider: str | None = None, model: str | None = None
    ) -> BaseChatModel:
        """
        Builds a LangChain chat model from the stored configuration.
        Providers come from the registry, or from `provider-options`
        (a custom name with a base-url is treated as OpenAI-compatible).
        """
        provider = provider or self.default_provider
        model = model or self.default_model
        if not provider:
            raise RuntimeError("No default provider configured.")
        if not model:
            raise RuntimeError("No default model configured.")

        preset = _PROVIDERS.get(provider)
        base_url = self.provider_base_url(provider)
        if preset is None:
            # Custom provider: allowed only as an OpenAI-compatible
            # endpoint defined via provider-options.
            if base_url is None:
                raise RuntimeError(
                    f"Unsupported provider: {provider!r}. "
                    f"Supported: {', '.join(known_providers())}. To use "
                    f"a custom OpenAI-compatible endpoint, set a "
                    f"'base-url' for it under 'provider-options'."
                )
            preset = _Provider("langchain_openai", "ChatOpenAI")

        api_key = self.get_api_key(provider)
        chat_cls = _load_chat_class(
            provider, preset.module, preset.cls_name
        )
        kwargs = {"model": model, "api_key": api_key}
        effective_base_url = base_url or preset.base_url
        if effective_base_url:
            kwargs["base_url"] = effective_base_url
        return chat_cls(**kwargs)


def _derive_fernet_key(password: str, salt: bytes) -> bytes:
    """Derives a Fernet key from a user password via PBKDF2-HMAC-SHA256."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=_PBKDF2_ITERATIONS,
    )
    return base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))


def _keyring_available() -> bool:
    try:
        import keyring
        import keyring.backends.fail

        return not isinstance(
            keyring.get_keyring(), keyring.backends.fail.Keyring
        )
    except Exception:
        return False


def _keyring_load_key() -> bytes:
    """Fetches the Fernet key from the OS keyring, creating it if absent."""
    import keyring

    stored = keyring.get_password(_KEYRING_SERVICE, _KEYRING_USERNAME)
    if stored is None:
        stored = Fernet.generate_key().decode("ascii")
        keyring.set_password(_KEYRING_SERVICE, _KEYRING_USERNAME, stored)
    return stored.encode("ascii")


def main():
    llm = get_llm()
    result = llm.invoke("1, 2, 3 and ...")
    print(result)


if __name__ == '__main__':
    main()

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

Author: Asher Stern
Date: December 20, 2026
"""

import base64
import os
import stat
from pathlib import Path

import yaml
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from langchain_openai import ChatOpenAI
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

METHOD_NO = "no"
METHOD_PASSWORD = "password"
METHOD_KEYRING = "keyring"
_SECURITY_METHODS = (METHOD_NO, METHOD_PASSWORD, METHOD_KEYRING)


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
        self._data.setdefault("security-method", METHOD_NO)
        self._data.setdefault("keys", {})
        self._unlocked_key: bytes | None = None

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
        if new_salt is not None:
            self._data["kdf-salt"] = new_salt
        elif old_method == METHOD_PASSWORD:
            self._data.pop("kdf-salt", None)

        for provider, key in plaintexts.items():
            self.set_api_key(provider, key)
        self.save()

    def requires_password(self) -> bool:
        return self.security_method == METHOD_PASSWORD

    def unlock(self, password: str) -> bool:
        """
        Verifies the user password for 'password' mode by attempting to
        decrypt one stored key. Returns True on success. For non-password
        modes (or an empty key store) it always returns True.
        """
        if self.security_method != METHOD_PASSWORD:
            return True
        try:
            self._unlocked_key = password.encode("utf-8")
            providers = self.list_providers()
            if providers:
                self.get_api_key(providers[0])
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

    def get_api_key(self, provider: str) -> str:
        token = self._data["keys"].get(provider)
        if token is None:
            raise RuntimeError(
                f"No API key stored for provider {provider!r}."
            )
        return self._decrypt_value(token)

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

    # ---------- LLM ----------

    def get_llm(
        self, provider: str | None = None, model: str | None = None
    ) -> ChatOpenAI:
        """
        Builds a LangChain chat model from the stored configuration.
        Currently only the OpenAI provider is supported.
        """
        provider = provider or self.default_provider
        model = model or self.default_model
        if not provider:
            raise RuntimeError("No default provider configured.")
        if not model:
            raise RuntimeError("No default model configured.")
        api_key = self.get_api_key(provider)
        if provider == "openai":
            return ChatOpenAI(model=model, api_key=api_key)
        raise RuntimeError(f"Unsupported provider: {provider!r}")


def get_llm():
    """Convenience wrapper: load the config file and build the LLM."""
    return AgentConfig.load().get_llm()


def main():
    llm = get_llm()
    result = llm.invoke("1, 2, 3 and ...")
    print(result)


if __name__ == '__main__':
    main()

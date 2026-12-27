"""
Deletes all settings stored by the agentic terminal application.

``delete_all_settings()`` removes:

- the YAML configuration file (provider keys, defaults, options),
- the Fernet key stored in the OS keyring (used by the "keyring"
  security method).

After it runs, the app is in the same state as a first-time launch:
no configuration file exists and nothing of ours remains in the
keyring.

Installations:
pip install keyring platformdirs

Author: Asher Stern
Date: December 27, 2026
"""

try:
    from agentic_terminal_package.agent_factory import (
        _KEYRING_SERVICE,
        _KEYRING_USERNAME,
        AgentConfig,
    )
except ImportError:  # running the app files directly as scripts
    from agent_factory import (
        _KEYRING_SERVICE,
        _KEYRING_USERNAME,
        AgentConfig,
    )


def delete_all_settings() -> None:
    """
    Deletes the configuration file and the app's keyring entry.
    Missing pieces are ignored, so the function is idempotent.
    """
    config_path = AgentConfig.config_path()
    try:
        config_path.unlink()
    except FileNotFoundError:
        pass

    try:
        import keyring
        import keyring.errors

        try:
            keyring.delete_password(_KEYRING_SERVICE, _KEYRING_USERNAME)
        except keyring.errors.PasswordDeleteError:
            # Nothing stored for us in the keyring.
            pass
    except Exception:
        # No usable keyring backend on this system: nothing to delete.
        pass

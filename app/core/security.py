"""
At-rest encryption for third-party API keys (OpenAI, Anthropic, ...).

The key is never stored in plaintext. We use Fernet (AES-128-CBC + HMAC)
from the `cryptography` package, keyed by a local secret that is generated
once and persisted to disk (or taken from an env var in real deployments),
so encrypted values survive restarts but aren't portable off the machine
without that secret - exactly like a `.env` secret would be handled.
"""
import os
from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken

_KEY_ENV_VAR = "OPENEVAL_SECRET_KEY"
_KEY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".secret.key")


def _load_or_create_key() -> bytes:
    env_key = os.getenv(_KEY_ENV_VAR)
    if env_key:
        return env_key.encode() if isinstance(env_key, str) else env_key

    if os.path.exists(_KEY_FILE):
        with open(_KEY_FILE, "rb") as f:
            return f.read().strip()

    key = Fernet.generate_key()
    try:
        with open(_KEY_FILE, "wb") as f:
            f.write(key)
        os.chmod(_KEY_FILE, 0o600)
    except OSError:
        # Read-only filesystem etc. - fall back to an in-memory key for this
        # process; keys saved this run just won't survive a restart.
        pass
    return key


@lru_cache()
def _fernet() -> Fernet:
    return Fernet(_load_or_create_key())


def encrypt_value(plaintext: str) -> str:
    return _fernet().encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_value(token: str) -> str:
    try:
        return _fernet().decrypt(token.encode("utf-8")).decode("utf-8")
    except InvalidToken as e:
        raise ValueError("Stored credential could not be decrypted") from e


def mask_secret(plaintext: str) -> str:
    """e.g. 'sk-abc123xyz987' -> 'sk-a...z987'"""
    if len(plaintext) <= 8:
        return "*" * len(plaintext)
    return f"{plaintext[:4]}{'*' * 4}{plaintext[-4:]}"

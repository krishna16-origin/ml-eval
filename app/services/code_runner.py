"""Run model-written Python against benchmark tests.

This is NOT a security sandbox: the code runs as the server's user. It is off
unless OPENEVAL_ALLOW_CODE_EXEC=1, so enable it only on a machine or container
that holds nothing you care about.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile


def enabled() -> bool:
    return os.getenv("OPENEVAL_ALLOW_CODE_EXEC") == "1"


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return max(blocks, key=len) if blocks else text


def passes(code: str, tests: list[str], timeout: float = 10.0) -> bool:
    if not enabled():
        return False
    env = {k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ}  # no keys or secrets
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "solution.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(code + "\n\n" + "\n".join(tests) + "\n")
        try:
            done = subprocess.run([sys.executable, "-I", path], cwd=folder, env=env, timeout=timeout,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False
        return done.returncode == 0

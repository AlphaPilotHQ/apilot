from __future__ import annotations

import os
import random
import socket
import time

import numpy as np
import pytest


@pytest.fixture(autouse=True, scope="session")
def _test_env() -> None:
    os.environ.setdefault("TZ", "UTC")
    try:
        time.tzset()
    except AttributeError:
        return None


@pytest.fixture(autouse=True)
def _deterministic_randomness() -> None:
    random.seed(0)
    np.random.seed(0)


@pytest.fixture(autouse=True)
def _disable_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*_args: object, **_kwargs: object) -> object:
        raise OSError("Network access is disabled in tests")

    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)

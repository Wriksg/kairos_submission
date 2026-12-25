"""
Fails the whole suite loudly if anything tries to touch non-loopback network —
catches an accidental non-offline dependency while allowing Windows TestClient
socketpair() loopback calls during local runs.
"""
import os
import socket
import pytest


class NetworkAccessError(Exception):
    pass


_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True, scope="session")
def block_network():
    if os.environ.get("KAIROS_ALLOW_ALL_SOCKETS") == "1":
        yield
        return

    original_socket = socket.socket
    original_create_connection = socket.create_connection

    class _GuardedSocket(original_socket):
        def connect(self, address):
            host = address[0] if isinstance(address, tuple) else address
            if host not in _LOOPBACK_HOSTS:
                raise NetworkAccessError(
                    f"Network access attempted during airplane-mode test run: {address}"
                )
            return super().connect(address)

        def connect_ex(self, address):
            host = address[0] if isinstance(address, tuple) else address
            if host not in _LOOPBACK_HOSTS:
                raise NetworkAccessError(
                    f"Network access attempted during airplane-mode test run: {address}"
                )
            return super().connect_ex(address)

    def _guarded_create_connection(address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if host not in _LOOPBACK_HOSTS:
            raise NetworkAccessError(
                f"Network access attempted during airplane-mode test run: {address}"
            )
        return original_create_connection(address, *args, **kwargs)

    socket.socket = _GuardedSocket
    socket.create_connection = _guarded_create_connection
    try:
        yield
    finally:
        socket.socket = original_socket
        socket.create_connection = original_create_connection

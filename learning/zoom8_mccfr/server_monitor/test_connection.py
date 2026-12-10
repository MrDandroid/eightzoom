import base64
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import connection


class ConnectionTests(unittest.TestCase):
    def test_credentials_keep_password_and_support_ipv6(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "login.txt"
            path.write_text("[::1]:2200\nname\n password with spaces \n", encoding="utf-8-sig")
            self.assertEqual(connection.credentials(path), ("::1", 2200, "name", " password with spaces "))

    def test_host_key_is_checked_before_password(self):
        transport = MagicMock()
        transport.get_remote_server_key.return_value.asbytes.return_value = b"unknown key"
        with self.assertRaises(connection.PermanentError):
            connection.verify_and_login(transport, "invalid", "tester", "private")
        transport.auth_password.assert_not_called()
        digest = base64.b64encode(hashlib.sha256(b"unknown key").digest()).decode().rstrip("=")
        connection.verify_and_login(transport, "SHA256:" + digest, "tester", "private")
        transport.auth_password.assert_called_once_with("tester", "private", fallback=False)

    def test_multiple_reads_reuse_channel_and_fail_cleanly_at_eof(self):
        import io
        channel = MagicMock()
        reader = io.BytesIO(b'{"phase":"training","iteration":11}\n{"phase":"training","iteration":12}\n')
        sampler = connection.Sampler(channel, reader)
        self.assertEqual([sampler.sample()[0]["iteration"] for _ in range(2)], [11, 12])
        with self.assertRaises(ConnectionError):
            sampler.sample()
        self.assertEqual(channel.sendall.call_count, 3)


if __name__ == "__main__":
    unittest.main()

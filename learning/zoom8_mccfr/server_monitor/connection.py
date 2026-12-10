"""One authenticated SSH channel per monitoring session; nothing is installed on the server."""
import base64
import contextlib
import hashlib
import hmac
import json
import logging
import re
import shlex
import socket
import time
from pathlib import Path


class PermanentError(Exception):
    """A local setting or server identity needs attention before reconnecting."""


def credentials(path):
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        raise PermanentError("无法读取本机连接文件") from None
    if len(lines) < 3:
        raise PermanentError("连接文件需要地址、用户名和密码三行")
    address = lines[0].strip()
    if address.startswith("["):
        match = re.fullmatch(r"\[([^\]]+)\](?::(\d+))?", address)
        if not match:
            raise PermanentError("连接文件中的地址格式有误")
        host, port = match.group(1), match.group(2) or "22"
    elif address.count(":") == 1:
        host, port = address.rsplit(":", 1)
    else:
        host, port = address, "22"
    user, password = lines[1].strip(), lines[2]
    if not host or not user or not password or not port.isascii() or not port.isdigit() or not 1 <= int(port) <= 65535:
        raise PermanentError("请核对连接文件中的地址、端口和登录信息")
    return host, int(port), user, password


def verify_and_login(transport, expected, user, password):
    actual = base64.b64encode(hashlib.sha256(transport.get_remote_server_key().asbytes()).digest()).decode("ascii").rstrip("=")
    if not hmac.compare_digest(actual, expected.removeprefix("SHA256:").rstrip("=")):
        raise PermanentError("服务器指纹不匹配，已停止连接")
    transport.auth_password(user, password, fallback=False)


class Sampler:
    def __init__(self, channel, reader):
        self.channel = channel
        self.reader = reader

    def sample(self):
        self.channel.sendall(b"sample\n")
        line = self.reader.readline(8193)
        if not line or len(line) > 8192 or not line.endswith(b"\n"):
            raise ConnectionError("采样连接已中断")
        value = json.loads(line)
        if not isinstance(value, dict) or "phase" not in value:
            raise ConnectionError("服务器未返回有效的训练状态")
        return value, len(line)


@contextlib.contextmanager
def open_sampler(profile):
    try:
        import paramiko
    except ImportError:
        raise PermanentError("本机缺少 SSH 连接组件") from None
    host, port, user, password = credentials(Path(profile["credential_file"]).expanduser())
    run_name = profile["run"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise PermanentError("训练任务名称格式有误")
    source = Path(__file__).with_name("probe.py").read_text(encoding="utf-8")
    logging.getLogger("paramiko").setLevel(logging.CRITICAL)
    with contextlib.ExitStack() as stack:
        sock = stack.enter_context(socket.create_connection((host, port), timeout=10))
        transport = stack.enter_context(paramiko.Transport(sock))
        transport.get_security_options().key_types = ("ssh-ed25519",)
        transport.banner_timeout = 10
        transport.start_client(timeout=12)
        transport.auth_timeout = 10
        try:
            verify_and_login(transport, profile["host_sha256"], user, password)
        except paramiko.AuthenticationException:
            raise PermanentError("SSH 认证失败，请更新连接文件后重新打开窗口") from None
        channel = stack.enter_context(transport.open_session(timeout=10))
        channel.settimeout(12)
        channel.exec_command("exec nice -n 15 python3 -Bu -c " + shlex.quote(source) + " " + shlex.quote(run_name))
        reader = channel.makefile("rb")
        stack.callback(reader.close)
        yield Sampler(channel, reader)


def follow(profile, stop, events, interval=5):
    retry = 5
    while not stop.is_set():
        try:
            events.put(("status", "正在连接服务器"))
            with open_sampler(profile) as sampler:
                while not stop.is_set():
                    start = time.monotonic()
                    sample, _ = sampler.sample()
                    events.put(("sample", sample))
                    retry = 5
                    if stop.wait(max(0.0, interval - (time.monotonic() - start))):
                        return
        except PermanentError as err:
            events.put(("error", str(err)))
            return
        except Exception:
            # Raw network and authentication diagnostics can contain a server
            # address or account. No credentials or traffic are logged by the UI.
            events.put(("error", "连接中断，%d 秒后重连" % retry))
            stop.wait(retry)
            retry = min(60, retry * 2)

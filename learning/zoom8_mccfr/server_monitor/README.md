# 服务器训练监控

这是本机运行的 Python/Tk 窗口。打开窗口时，它建立一条 SSH 连接，按配置间隔读取服务器上的训练进度、进程计数器和数据盘可用空间。关闭窗口时，采样连接随之结束。重复打开同一份配置会激活已有窗口。

## 启动

Windows 使用带 Tk 的 Python 3.12 和 Paramiko 5。把以下配置保存为入口旁边的 `profile.local.json`，也可以用 `--profile` 指定其他路径。连接文件单独保管，前三行依次填写 SSH 地址、用户名、密码。服务器指纹应从已核实的 SSH 主机密钥获取。

```json
{
  "credential_file": "E:/private/server-login.txt",
  "run": "your-run-name",
  "host_sha256": "SHA256:<verified-ed25519-fingerprint>",
  "interval_seconds": 5
}
```

```powershell
pythonw.exe monitor.pyw
python.exe -m unittest discover -s .
```

## 读数

- 用时从本次训练进程启动算起，包含恢复时间。最近检查点显示最后完成保存的迭代数。
- 速度取最近约 30 秒内采样点之间的迭代增量。刚连接时需要两个采样点才能显示速度和 CPU 占用。
- 两项 CPU 百分比均以整机为分母。内存的常驻量属于训练进程，可用内存来自 Linux 的 MemAvailable。数据盘用量来自训练目录所在文件系统。
- 保存和恢复单独显示。恢复时的字节进度属于当前打开的检查点文件。断线后保留最后一次读数，标注时间和连接状态。

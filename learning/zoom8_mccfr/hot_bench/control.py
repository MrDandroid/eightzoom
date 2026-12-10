"""Send one command to a local Linux resident host. Uses the Python standard library."""
import argparse
import json
import socket
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=str)
    actions = parser.add_subparsers(dest="cmd")
    actions.add_parser("status")
    actions.add_parser("load").add_argument("path", type=Path)
    actions.add_parser("run").add_argument("threads", type=int)
    actions.add_parser("quit")
    args = parser.parse_args()
    if args.cmd is None:
        parser.error("specify status, load, run or quit")
    request = {"cmd": args.cmd}
    if args.cmd == "load":
        request["path"] = str(args.path.resolve())
    elif args.cmd == "run":
        request["threads"] = args.threads
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(args.socket)
        client.sendall((json.dumps(request) + "\n").encode("utf-8"))
        with client.makefile("rb") as stream:
            result = json.load(stream)
    print(json.dumps(result, ensure_ascii=False))
    return int(result.get("event") == "error")


if __name__ == "__main__":
    sys.exit(main())

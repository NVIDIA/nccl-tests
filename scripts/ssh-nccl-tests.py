#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# See LICENSE.txt for license information.

"""Launch MPI-free nccl-tests across Linux GPU hosts over SSH.

Supply hosts with -H or --hostfile. The launcher assigns process ranks,
sets the NCCL bootstrap address, and cleans up the process groups it starts.
Run with --help for options and examples.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

# The SSH stdin channel carries configuration, then heartbeats. Its loss stops
# remote ranks even when the launcher dies or a network partition hides EOF.
WORKER = r"""
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time

config = json.loads(sys.stdin.readline())
stopped = threading.Event()
for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, lambda *_: stopped.set())

def watch():
    while select.select([0], [], [], 30)[0] and os.read(0, 4096):
        pass
    stopped.set()

threading.Thread(target=watch, daemon=True).start()
children = []
completed = False
try:
    os.chdir(config["workdir"])
    env = dict(os.environ, **config["env"])
    for local_rank in range(config["processes"]):
        if stopped.is_set():
            break
        env.update(
            NCCL_TESTS_COMM_RANK=str(config["base_rank"] + local_rank),
            NCCL_TESTS_COMM_NRANKS=str(config["nranks"]),
            NCCL_TESTS_COMM_LOCAL_RANK=str(local_rank),
        )
        children.append(subprocess.Popen(
            config["command"], env=env, stdin=subprocess.DEVNULL,
            start_new_session=True,
        ))
    # Keep group leaders unreaped so their IDs cannot be reused before cleanup.
    pending = list(enumerate(children, config["base_rank"]))
    wait_flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
    while pending and not stopped.is_set():
        for rank, child in pending[:]:
            status = os.waitid(os.P_PID, child.pid, wait_flags)
            if status is not None:
                pending.remove((rank, child))
                code = status.si_status
                if code:
                    exited = status.si_code == os.CLD_EXITED
                    reason = "exited with status" if exited else "terminated by signal"
                    print("ssh-nccl-tests: {} process rank {} (PID {}) {} {}".format(
                        os.uname().nodename, rank, child.pid, reason, code), file=sys.stderr)
                    sys.exit(code if exited else 128 + code)
        stopped.wait(0.1)
    if stopped.is_set():
        sys.exit(1)
    completed = True
except OSError as error:
    print("ssh-nccl-tests: " + str(error), file=sys.stderr)
    sys.exit(1)
finally:
    signals = (signal.SIGKILL,) if completed else (signal.SIGTERM, signal.SIGKILL)
    for sig in signals:
        for child in children:
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM and children:
            time.sleep(1)
    for child in children:
        child.wait()
"""


def send(child, data):
    try:
        return os.write(child.stdin.fileno(), data)
    except (BlockingIOError, BrokenPipeError):
        return 0  # Keep polling for the actual SSH/worker exit status.


def read_hostfile(path, error):
    hosts = []
    try:
        with open(path, encoding="utf-8-sig") as hostfile:
            for number, line in enumerate(hostfile, 1):
                fields = line.partition("#")[0].split()
                if not fields:
                    continue
                host = fields[0]
                if len(fields) != 1 or "," in host or "\0" in host:
                    error("{}:{}: expected one SSH destination".format(path, number))
                hosts.append(host)
    except (OSError, UnicodeError) as exc:
        error("cannot read hostfile: " + str(exc))
    if not hosts:
        error("hostfile contains no hosts: " + path)
    return hosts


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch non-MPI nccl-tests over non-interactive SSH.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Requires Python 3.5+ on every host and the same binaries/libraries at\n"
            "the requested paths. Configure SSH users, ports and keys through ~/.ssh/config.\n"
            "\n"
            "NCCL_*, CUDA_VISIBLE_DEVICES, and LD_LIBRARY_PATH are forwarded when set\n"
            "locally. Use -x NAME to forward another variable or -x NAME=VALUE to set one.\n"
            "\n"
            "Put launcher options before -- and the benchmark command and its arguments\n"
            "after it. For example, four processes per host on two hosts:\n"
            "  ./scripts/ssh-nccl-tests.py -H node0,node1 -N 4 -- \\\n"
            "    ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 1 -T 120"
        ),
    )
    destinations = parser.add_mutually_exclusive_group(required=True)
    destinations.add_argument("-H", "--host", "--hosts", dest="hosts",
                              help="comma-separated SSH destinations")
    destinations.add_argument("--hostfile", metavar="FILE",
                              help="local file with one SSH destination per line")
    parser.add_argument("-N", "--npernode", "--ntasks-per-node", dest="processes_per_host",
                        type=int, default=1, metavar="COUNT",
                        help="processes per host (default: 1)")
    parser.add_argument("-D", "--wdir", "--chdir", dest="workdir", default=os.getcwd(),
                        help="remote working directory (default: current directory)")
    parser.add_argument("-x", "--env", action="append", default=[], metavar="NAME[=VALUE]",
                        help="forward a local variable or set its remote value")
    parser.add_argument("-v", "--verbose", action="store_true", help="print launch diagnostics")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.hostfile is None:
        args.hosts = args.hosts.split(",")
    else:
        args.hosts = read_hostfile(args.hostfile, parser.error)
    if any(not host or host.startswith("-") for host in args.hosts):
        parser.error("hosts must be nonempty SSH destinations")
    if len(set(args.hosts)) != len(args.hosts):
        parser.error("list each host once; use -N/--npernode for processes per host")
    args.nranks = len(args.hosts) * args.processes_per_host
    if args.processes_per_host < 1 or args.nranks > 2147483647:
        parser.error("processes per host must be positive and total ranks fit int32")
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command:
        parser.error("a test command is required")
    return args, parser


def ssh_hostname(host):
    try:
        config = subprocess.check_output(
            ["ssh", "-G", "--", host], stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, universal_newlines=True, timeout=5,
        )
        for line in config.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0] == "hostname":
                return fields[1]
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return host.rsplit("@", 1)[-1]


def build_env(args, error):
    env = {name: value for name, value in os.environ.items()
           if name.startswith("NCCL_") or
           name in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")}
    for setting in args.env:
        name, sep, value = setting.partition("=")
        if not name:
            error("environment variable name must not be empty")
        if sep:
            env[name] = value
        elif name in os.environ:
            env[name] = os.environ[name]
        else:
            error("environment variable is not set: " + name)
    if not env.get("NCCL_COMM_ID"):
        port = env.get("NCCL_TESTS_COMM_PORT", "29500")
        if (not 1 <= len(port) <= 5 or
                any(c not in "0123456789" for c in port) or
                not 1 <= int(port) <= 65535):
            error("NCCL_TESTS_COMM_PORT must be in 1-65535")
        master = ssh_hostname(args.hosts[0])
        if ":" in master and not master.startswith("["):
            master = "[" + master + "]"
        env["NCCL_COMM_ID"] = master + ":" + str(int(port))
    return env


def main():
    args, parser = parse_args()
    env = build_env(args, parser.error)
    interrupted = 0

    def stop(signum, _):
        nonlocal interrupted
        interrupted = 128 + signum

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)

    # Some remote login shells reject quoted multiline commands.
    worker_command = "python3 -u -c " + shlex.quote("exec({!r})".format(WORKER))
    pending = {}
    try:
        for index, host in enumerate(args.hosts):
            if interrupted:
                return interrupted
            config = dict(command=args.command, workdir=args.workdir, env=env,
                          processes=args.processes_per_host, nranks=args.nranks,
                          base_rank=index * args.processes_per_host)
            data = memoryview((json.dumps(config) + "\n").encode())
            if args.verbose:
                print("ssh-nccl-tests: {} ranks {}-{} NCCL_COMM_ID={}".format(
                    host, config["base_rank"],
                    config["base_rank"] + args.processes_per_host - 1,
                    env["NCCL_COMM_ID"]), file=sys.stderr)
            child = subprocess.Popen([
                "ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
                "--", host, worker_command,
            ], stdin=subprocess.PIPE, start_new_session=True)
            pending[host, child] = data
            os.set_blocking(child.stdin.fileno(), False)

        config_deadline = time.monotonic() + 30
        heartbeat = 0
        while pending:
            if interrupted:
                return interrupted
            now = time.monotonic()
            for (host, child), data in list(pending.items()):
                code = child.poll()
                if code is not None:
                    child.stdin.close()
                    del pending[host, child]
                    if code:
                        print("ssh-nccl-tests: {} exited with status {}".format(
                            host, code), file=sys.stderr)
                        return code if code > 0 else 128 - code
                    if data is not None:
                        print("ssh-nccl-tests: {} exited before configuration was sent".format(
                            host), file=sys.stderr)
                        return 1
                elif data is not None:
                    if now >= config_deadline:
                        print("ssh-nccl-tests: timed out sending configuration to " + host,
                              file=sys.stderr)
                        return 1
                    written = send(child, data)
                    # None marks a fully sent config; the host now gets heartbeats.
                    pending[host, child] = None if written == len(data) else data[written:]
                elif now >= heartbeat:
                    send(child, b".")
            if now >= heartbeat:
                heartbeat = now + 1
            time.sleep(0.1)
        return 0
    except OSError as error:
        print("ssh-nccl-tests: " + str(error), file=sys.stderr)
        return 1
    finally:
        for _, child in pending:
            try:
                child.stdin.close()
            except BrokenPipeError:
                pass
        deadline = time.monotonic() + 5
        for _, child in pending:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()


if __name__ == "__main__":
    sys.exit(main())

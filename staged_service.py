"""Private host handoff for staged CPU Docker checks.

The controller receives this Unix socket, never the Docker socket. The host
service pins the image and run root and accepts only relative manifest/source
paths; generated candidate containers do not receive the socket mount.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import socketserver
import stat
import subprocess
import sys
from threading import BoundedSemaphore, Event
import time
from typing import Callable

import yaml

from .plugin import StagedSpec, staged_spec_from_environment


MAX_REQUEST_BYTES = 4096
MAX_EVENT_BYTES = 1_000_000


def _within(root: Path, relative_name: str) -> Path:
    relative = Path(relative_name)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("staged path must be run-relative")
    candidate = (root / relative).resolve(strict=True)
    if not candidate.is_file() or not candidate.is_relative_to(root):
        raise ValueError("staged path escapes the pinned run root")
    return candidate


def _cleanup(process: subprocess.Popen[bytes], spec: StagedSpec) -> None:
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()
    if spec.argv[:2] == ("docker", "run") and "--name" in spec.argv:
        index = spec.argv.index("--name")
        name = spec.argv[index + 1] if index + 1 < len(spec.argv) else ""
        if name.startswith("preflight-staged-"):
            try:
                subprocess.run(
                    ("docker", "rm", "-f", name), capture_output=True,
                    timeout=15, check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass


def create_staged_server(
    address: Path, run_root: Path,
    spec_factory: Callable[[Path, Path], StagedSpec], *, max_parallel: int = 1,
) -> socketserver.UnixStreamServer:
    """Bind a fixed-policy service outside candidate mounts."""
    root = Path(run_root).resolve(strict=True)
    address = Path(address)
    parent = address.parent.resolve(strict=True)
    if (not parent.is_dir() or stat.S_IMODE(parent.stat().st_mode) & 0o077
            or parent.is_relative_to(root)):
        raise ValueError("staged control directory must be private and outside the run root")
    if address.exists() or address.is_symlink():
        raise ValueError("staged control socket already exists")
    if type(max_parallel) is not int or max_parallel < 1:
        raise ValueError("staged maximum parallelism must be positive")
    slots = BoundedSemaphore(max_parallel)
    stopping = Event()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            connection: socket.socket = self.request
            connection.settimeout(5)
            process: subprocess.Popen[bytes] | None = None
            spec: StagedSpec | None = None
            acquired = False
            try:
                request = bytearray()
                while len(request) <= MAX_REQUEST_BYTES:
                    piece = connection.recv(1)
                    if not piece:
                        return
                    if piece == b"\n":
                        break
                    request.extend(piece)
                else:
                    raise ValueError("staged request is too large")
                payload = json.loads(request)
                if not isinstance(payload, dict) or set(payload) != {
                    "manifest", "source", "node_id", "timeout_seconds",
                }:
                    raise ValueError("staged request fields are invalid")
                node_id = payload["node_id"]
                timeout = payload["timeout_seconds"]
                if (not isinstance(node_id, str) or not node_id
                        or Path(node_id).name != node_id
                        or type(timeout) not in (int, float)
                        or not math.isfinite(timeout) or timeout <= 0):
                    raise ValueError("staged request identity or timeout is invalid")
                manifest = _within(root, payload["manifest"])
                source = _within(root, payload["source"])
                manifest_data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
                candidate_data = manifest_data.get("candidate") if isinstance(manifest_data, dict) else None
                if not isinstance(candidate_data, dict) or candidate_data.get("id") != node_id:
                    raise ValueError("staged manifest and node identity differ")
                while not stopping.is_set():
                    if select.select([connection], [], [], 0)[0]:
                        return
                    if slots.acquire(timeout=0.2):
                        acquired = True
                        break
                if not acquired or select.select([connection], [], [], 0)[0]:
                    return
                spec = spec_factory(manifest, source)
                if spec.cwd.resolve() != root or timeout > spec.timeout_seconds:
                    raise ValueError("staged request exceeds host policy")
                connection.settimeout(None)
                log_dir = root / "preflight_service"
                log_dir.mkdir(mode=0o700, exist_ok=True)
                with (log_dir / f"{node_id}.stderr.log").open("ab") as stderr:
                    process = subprocess.Popen(
                        spec.argv, cwd=spec.cwd, stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=stderr, start_new_session=True,
                    )
                    assert process.stdout is not None
                    pending = bytearray()
                    deadline = time.monotonic() + timeout
                    output_open = True
                    while output_open or process.poll() is None:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("staged worker exceeded host timeout")
                        readable = [connection]
                        if output_open:
                            readable.append(process.stdout)
                        ready, _, _ = select.select(readable, [], [], 0.25)
                        if connection in ready:
                            return  # client closed or sent unexpected data; always clean up
                        if process.stdout in ready:
                            chunk = os.read(process.stdout.fileno(), 4096)
                            if not chunk:
                                output_open = False
                            else:
                                pending.extend(chunk)
                                if len(pending) > MAX_EVENT_BYTES:
                                    raise ValueError("staged event exceeds limit")
                                while b"\n" in pending:
                                    line, _, remainder = pending.partition(b"\n")
                                    pending[:] = remainder
                                    connection.sendall(line + b"\n")
                    if pending:
                        raise ValueError("staged worker left an unterminated event")
                    connection.sendall(json.dumps({
                        "service_exit_code": process.returncode,
                    }).encode() + b"\n")
            except (OSError, ValueError, TypeError, TimeoutError, json.JSONDecodeError) as error:
                try:
                    connection.sendall(json.dumps({"error": type(error).__name__}).encode() + b"\n")
                except OSError:
                    pass
            finally:
                if process is not None and spec is not None:
                    _cleanup(process, spec)
                if acquired:
                    slots.release()

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = False
        block_on_close = True

        def shutdown(self) -> None:
            stopping.set()
            super().shutdown()

        def server_close(self) -> None:
            super().server_close()
            try:
                current = address.lstat()
            except FileNotFoundError:
                return
            if stat.S_ISSOCK(current.st_mode) and current.st_ino == self.bound_inode:
                address.unlink()

    server = Server(str(address), Handler)
    os.chmod(address, 0o600)
    server.bound_inode = address.stat().st_ino
    return server


def stream_staged_events(
    address: Path, manifest: str, source: str, node_id: str, timeout_seconds: float,
    on_event: Callable[[str], None],
) -> int:
    """Forward raw event lines; retain the real Docker exit status for the bridge."""
    request = json.dumps({
        "manifest": manifest, "source": source, "node_id": node_id,
        "timeout_seconds": timeout_seconds,
    }).encode() + b"\n"
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(timeout_seconds + 20)
        connection.connect(str(address))
        connection.sendall(request)
        with connection.makefile("rb") as stream:
            for raw in stream:
                if len(raw) > MAX_EVENT_BYTES:
                    return 40
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError:
                    return 40
                if isinstance(value, dict) and "service_exit_code" in value:
                    exit_code = value["service_exit_code"]
                    return exit_code if type(exit_code) is int and 0 <= exit_code <= 255 else 40
                if isinstance(value, dict) and set(value) == {"error"}:
                    on_event(raw.decode("utf-8").rstrip("\n"))
                    return 40
                on_event(raw.decode("utf-8").rstrip("\n"))
    return 40


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Private staged CPU-checker handoff")
    modes = parser.add_subparsers(dest="mode", required=True)
    serve = modes.add_parser("serve")
    serve.add_argument("--socket", type=Path, required=True)
    serve.add_argument("--run-root", type=Path, required=True)
    serve.add_argument("--image", required=True)
    serve.add_argument("--entrypoint", choices=("python", "model-preflight"), default="python")
    serve.add_argument("--timeout", type=int, default=300)
    serve.add_argument("--max-parallel", type=int, default=1)
    serve.add_argument("--worker-memory-mb", type=int, default=2048)
    serve.add_argument("--model-cache-root", type=Path)
    client = modes.add_parser("client")
    client.add_argument("--socket", type=Path, required=True)
    client.add_argument("--manifest", required=True)
    client.add_argument("--source", required=True)
    client.add_argument("--node-id", required=True)
    client.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args(argv)
    if args.mode == "client":
        return stream_staged_events(
            args.socket, args.manifest, args.source, args.node_id,
            args.timeout, lambda line: print(line, flush=True),
        )
    if args.timeout <= 0:
        raise ValueError("staged host timeout must be positive")
    os.environ["LIGHTNING_PREFLIGHT_STAGED_IMAGE"] = args.image
    os.environ["LIGHTNING_PREFLIGHT_STAGED_ENTRYPOINT"] = args.entrypoint
    os.environ["LIGHTNING_PREFLIGHT_STAGED_TIMEOUT"] = str(args.timeout)
    server = create_staged_server(
        args.socket, args.run_root,
        lambda manifest, source: staged_spec_from_environment(
            manifest, args.run_root, source, transport="docker",
            model_cache_root=args.model_cache_root,
            worker_memory_mb=args.worker_memory_mb,
        ),
        max_parallel=args.max_parallel,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

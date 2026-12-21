"""Worker process-group and owned process-tree termination."""

import os
import signal
import time
from pathlib import Path


def terminate_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return


def kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def kill_process_tree(pid: int) -> None:
    """Stop owned Linux descendants, including children in separate sessions."""
    owned: dict[int, str] = {}
    deadline = time.monotonic() + 0.5

    def state(child: int) -> list[str]:
        return Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()

    def send(child: int, identity: str, sig: signal.Signals) -> bool:
        try:
            if state(child)[19] == identity:
                os.kill(child, sig)
                return True
        except (ProcessLookupError, FileNotFoundError):
            pass
        return False

    def capture(child: int, identity: str) -> None:
        if not send(child, identity, signal.SIGSTOP):
            return
        owned[child] = identity
        # Freeze a parent before discovering children, so it cannot keep forking.
        try:
            while state(child)[0] not in {"T", "t", "Z", "X"} and time.monotonic() < deadline:
                time.sleep(0.001)
        except (FileNotFoundError, ProcessLookupError):
            pass

    try:
        try:
            capture(pid, state(pid)[19])
        except (FileNotFoundError, ProcessLookupError):
            return
        while owned:
            discovered = False
            for path in Path("/proc").glob("[0-9]*/stat"):
                try:
                    fields = path.read_text().rsplit(")", 1)[1].split()
                    child, parent = int(path.parent.name), int(fields[1])
                    descendant = (parent in owned and child not in owned
                                  and state(parent)[19] == owned[parent])
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
                if descendant:
                    capture(child, fields[19])
                    discovered |= child in owned
            if not discovered:
                break
    finally:
        for child, identity in reversed(tuple(owned.items())):
            send(child, identity, signal.SIGKILL)

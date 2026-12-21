"""Cancellation reaches detached descendants without touching another job."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from model_preflight.execution.timeout import kill_process_tree


@pytest.mark.parametrize("unreadable_entry", [False, True])
def test_kill_process_tree_reaches_detached_grandchildren_only(
    tmp_path, monkeypatch, unreadable_entry,
):
    if unreadable_entry:
        original_glob, original_read = Path.glob, Path.read_text
        unreadable = Path("/proc/999999999/stat")

        def glob(path, pattern):
            if path == Path("/proc") and pattern == "[0-9]*/stat":
                yield unreadable
            yield from original_glob(path, pattern)

        def read(path, *args, **kwargs):
            if path == unreadable:
                raise PermissionError("unrelated process")
            return original_read(path, *args, **kwargs)

        monkeypatch.setattr(Path, "glob", glob)
        monkeypatch.setattr(Path, "read_text", read)
    marker = tmp_path / "children.json"
    child = (
        "import subprocess,sys,time,json,os; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
        "start_new_session=True); "
        "open(sys.argv[1],'w').write(json.dumps([os.getpid(),p.pid])); time.sleep(60)"
    )
    parent = (
        "import subprocess,sys,time; "
        "subprocess.Popen([sys.executable,'-c',sys.argv[2],sys.argv[1]],"
        "start_new_session=True); time.sleep(60)"
    )
    owner = subprocess.Popen([sys.executable, "-c", parent, str(marker), child],
                             start_new_session=True)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)
    identities = {}
    try:
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        owned = [owner.pid, *json.loads(marker.read_text())]
        identities = {pid: Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
                      for pid in owned}
        started = time.monotonic()
        kill_process_tree(owner.pid)
        assert owner.wait(timeout=2) == -signal.SIGKILL
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            remaining = []
            for pid, identity in identities.items():
                try:
                    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                    if fields[19] == identity and fields[0] not in {"Z", "X"}:
                        remaining.append(pid)
                except FileNotFoundError:
                    pass
            if not remaining:
                break
            time.sleep(0.01)
        assert not remaining
        assert time.monotonic() - started < 3
        assert unrelated.poll() is None
    finally:
        if owner.poll() is None:
            kill_process_tree(owner.pid)
        if unrelated.poll() is None:
            unrelated.kill()
        owner.wait()
        unrelated.wait()
        for pid, identity in identities.items():
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                if fields[19] == identity and fields[0] not in {"Z", "X"}:
                    os.kill(pid, signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError):
                pass


def test_changed_process_identity_is_never_signaled(monkeypatch):
    starts = iter(("100", "200"))
    signals = []

    def read(path, *args, **kwargs):
        fields = ["S", "1", *(["0"] * 18)]
        fields[19] = next(starts)
        return "123 (process) " + " ".join(fields)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(os, "kill", lambda *args: signals.append(args))
    kill_process_tree(123)
    assert signals == []

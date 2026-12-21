#!/usr/bin/env python3
"""Evaluate a frozen Triton corpus through the public, CPU-only checker API."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

import yaml

STATUSES = ("PASS", "PASS_WITH_RISK", "PASS_INCONCLUSIVE", "BLOCK_INCONCLUSIVE", "FAIL")
MEMORY_BUDGET = 60 * 1024 ** 3
DEADLINE_SECONDS = 300
QUOTA_FRESH_SECONDS = 35 * 60
MARKER = "MODEL_PREFLIGHT_CORPUS_JOB"
WORKER = r'''
import hashlib
import json
import sys
from pathlib import Path

manifest, destination, manifest_hash, source_hash = sys.argv[1:]
source = Path(manifest).with_name("candidate.py")
assert hashlib.sha256(Path(manifest).read_bytes()).hexdigest() == manifest_hash
assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash

def audit(event, args):
    if event == "import" and args[0].split(".")[0] in {"torch", "triton", "cupy"}:
        raise AssertionError("tensor runtime import forbidden in checker controller")
    if event == "exec" and args[0].co_filename == str(source):
        raise AssertionError("candidate execution forbidden in checker controller")

sys.addaudithook(audit)
from model_preflight.api import check
from model_preflight.execution import target_environment
from model_preflight.reporting.json_report import render_json

def forbidden(*args, **kwargs):
    raise AssertionError("GPU target collection forbidden in CPU corpus evaluation")

target_environment.collect_target_environment = forbidden
target_environment.verify_target_environment = forbidden
assert not {"torch", "triton", "cupy"}.intersection(sys.modules)
report = check(manifest, use_cache=False)
assert not {"torch", "triton", "cupy"}.intersection(sys.modules)
path = Path(destination)
temporary = path.with_suffix(".tmp")
temporary.write_text(render_json(report), encoding="utf-8")
temporary.replace(path)
startup = next((stage for stage in report.stages if stage.name == "startup"), None)
evidence = startup.evidence if startup is not None else {}
assert evidence.get("cuda_initialized") is not True, "worker initialized CUDA"
if report.overall_status.value in {"PASS", "PASS_WITH_RISK"}:
    assert report.coverage.get("startup", {}).get("certificate") is True, "missing certificate"
    assert evidence.get("pipeline_complete") is True, "missing complete startup pipeline"
    assert evidence.get("cuda_initialized") is False, "missing CPU-only worker evidence"
'''


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def checker_files(checker):
    paths = [path for path in (checker / "src").rglob("*")
             if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"]
    paths.append(checker / "pyproject.toml")
    return {str(path.relative_to(checker)): sha256(path) for path in sorted(paths)}


def load_index(path, ids_path=None):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("index must be a nonempty JSON list")
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate case IDs")
    for row in rows:
        identifier = row["id"]
        if not isinstance(identifier, str) or not identifier or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for character in identifier
        ):
            raise ValueError(f"unsafe case ID: {identifier!r}")
        if row["expected_status"] not in STATUSES:
            raise ValueError(f"unsupported expected status for {identifier}")
        if not Path(row["manifest"]).is_absolute():
            raise ValueError(f"manifest must be absolute for {identifier}")
    if ids_path is not None:
        selected = json.loads(ids_path.read_text())
        if not isinstance(selected, list) or not all(isinstance(item, str) for item in selected):
            raise ValueError("--ids must contain a JSON list of case IDs")
        if len(set(selected)) != len(selected) or set(selected) - set(identifiers):
            raise ValueError("--ids contains duplicate or unknown IDs")
        rows = [row for row in rows if row["id"] in set(selected)]
    return rows


def case_identity(row, checker_hash):
    manifest = Path(row["manifest"])
    source = manifest.with_name("candidate.py")
    for name, path in (("manifest_sha256", manifest), ("source_sha256", source)):
        if sha256(path) != row[name]:
            raise ValueError(f"{row['id']}: {name} mismatch")
    return {"checker_tree_sha256": checker_hash, "manifest_sha256": row["manifest_sha256"],
            "source_sha256": row["source_sha256"], "index_row_sha256": json_hash(row)}


def reservation(row):
    raw = yaml.safe_load(Path(row["manifest"]).read_text())
    maximum = raw.get("execution", {}).get("maximum_cpu_memory_mb", 8192)
    if type(maximum) is not int or maximum <= 0:
        raise ValueError(f"{row['id']}: maximum_cpu_memory_mb must be a positive integer")
    return maximum * 1024 ** 2 + 1024 ** 3


def load_completed(output, identities):
    results = []
    for identifier, identity in identities.items():
        path = output / "cases" / identifier / "outcome.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        if result.get("id") != identifier or result.get("identity") != identity:
            raise ValueError(f"{identifier}: completed result identity mismatch; refusing resume")
        for artifact, digest in result.get("artifact_sha256", {}).items():
            if sha256(artifact) != digest:
                raise ValueError(f"{identifier}: completed artifact hash mismatch: {artifact}")
        if result.get("status") not in (*STATUSES, None):
            raise ValueError(f"{identifier}: invalid saved checker status")
        results.append(result)
    return results


def preserve_interrupted(output, identities):
    preserved = []
    for identifier, identity in identities.items():
        run = output / "cases" / identifier
        started_path = run / "started.json"
        if (run / "outcome.json").exists() or not started_path.exists():
            continue
        started = json.loads(started_path.read_text())
        if started.get("id") != identifier or started.get("identity") != identity:
            raise ValueError(f"{identifier}: interrupted attempt identity mismatch")
        marker = uuid.UUID(started["marker"]).hex
        job = {"marker": marker,
               "owned": {int(pid): value for pid, value in started["owned"].items()}}
        snapshot = process_snapshot()
        owned = track_owned(job, snapshot, include_marker=True)
        if any(snapshot[pid]["state"] != "Z" for pid in owned):
            raise ValueError(f"{identifier}: interrupted attempt still has live owned processes")
        destination = output / "interrupted" / f"{identifier}-{marker}"
        destination.parent.mkdir(exist_ok=True)
        if destination.exists():
            raise ValueError(f"{identifier}: interrupted archive exists; refusing overwrite")
        run.rename(destination)
        preserved.append(str(destination))
    return preserved


def quota_gate(path, now=None):
    if path is None:
        return {"allowed": True, "reason": "quota_receipt_not_requested"}
    now = time.time() if now is None else now
    try:
        receipt = json.loads(path.read_text())
        checked = receipt["checkedAt"]
        if isinstance(checked, str):
            checked = datetime.fromisoformat(checked.replace("Z", "+00:00")).timestamp()
        used = [float(window["usedPercent"]) for window in receipt.get("windows", [])]
        if not used and "max_used" in receipt:
            used = [float(receipt["max_used"])]
        age = now - float(checked)
        allowed = (receipt.get("task_allowed") is True and 0 <= age <= QUOTA_FRESH_SECONDS
                   and bool(used) and all(math.isfinite(value) and 0 <= value < 90
                                         for value in used))
        return {"allowed": allowed, "reason": "allowed" if allowed else "quota_denied_or_stale",
                "age_seconds": age, "max_used_percent": max(used) if used else None,
                "receipt_sha256": sha256(path)}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"allowed": False, "reason": "quota_receipt_unavailable", "error": str(exc)}


def process_snapshot():
    result = {}
    page_size = os.sysconf("SC_PAGE_SIZE")
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = path.joinpath("stat").read_text().rsplit(")", 1)[1].split()
            result[int(path.name)] = {
                "state": fields[0], "ppid": int(fields[1]), "group": int(fields[2]),
                "started": int(fields[19]), "rss": int(fields[21]) * page_size,
            }
        except (OSError, ValueError, IndexError):
            continue
    return result


def track_owned(job, snapshot, include_marker=False):
    owned = {pid: started for pid, started in job["owned"].items()
             if pid in snapshot and snapshot[pid]["started"] == started}
    if include_marker:
        marker = f"{MARKER}={job['marker']}".encode()
        for pid, details in snapshot.items():
            if pid in owned:
                continue
            with suppress(OSError):
                if marker in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
                    owned[pid] = details["started"]
    while True:
        children = {pid: details["started"] for pid, details in snapshot.items()
                    if pid not in owned and details["ppid"] in owned}
        if not children:
            break
        owned.update(children)
    job["owned"].update(owned)
    return owned


def kill_owned(job):
    snapshot = process_snapshot()
    owned = track_owned(job, snapshot, include_marker=True)
    groups = {snapshot[pid]["group"] for pid in owned if snapshot[pid]["group"] in owned}
    for group in groups:
        with suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)
    for pid in owned:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def expire(job):
    if job["process"].poll() is None:
        job["harness_failure"] = "deadline_exceeded"
        kill_owned(job)


def memory_observation(snapshot):
    available = next(int(line.split()[1]) * 1024
                     for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    return {"available_bytes": available, "host_process_rss_bytes": sum(
        details["rss"] for details in snapshot.values()), "budget_bytes": MEMORY_BUDGET}


def first_fitting(pending, reserves, outstanding, observed):
    return next((index for index, row in enumerate(pending)
                 if outstanding + reserves[row["id"]] <= observed["available_bytes"]
                 and observed["host_process_rss_bytes"] + outstanding + reserves[row["id"]]
                 <= MEMORY_BUDGET), None)


def start_case(row, identity, checker, output, queued_at, lane):
    started = time.time()
    monotonic = time.monotonic()
    run = output / "cases" / row["id"]
    run.mkdir(parents=True, exist_ok=True)
    if (run / "started.json").exists():
        raise ValueError(f"{row['id']}: unfinished attempt exists; preserve it in another output")
    case_identity(row, identity["checker_tree_sha256"])
    marker = uuid.uuid4().hex
    environment = dict(os.environ, PYTHONPATH=str(checker / "src"), CUDA_VISIBLE_DEVICES="",
                       NVIDIA_VISIBLE_DEVICES="void", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                       MODEL_PREFLIGHT_PROGRESS_PATH=str(run / "progress.json"),
                       MODEL_PREFLIGHT_CORPUS_JOB=marker)
    handles = [(run / name).open("w") for name in ("stdout.txt", "stderr.txt")]
    try:
        process = subprocess.Popen(
            [sys.executable, "-c", WORKER, row["manifest"], str(run / "report.json"),
             row["manifest_sha256"], row["source_sha256"]], cwd=run, env=environment,
            stdout=handles[0], stderr=handles[1], start_new_session=True,
        )
    except BaseException:
        for handle in handles:
            handle.close()
        raise
    snapshot = process_snapshot()
    owned = {process.pid: snapshot[process.pid]["started"]} if process.pid in snapshot else {}
    job = {"row": row, "identity": identity, "run": run, "process": process, "handles": handles,
           "start": started, "monotonic": monotonic, "queue_wait_seconds": started - queued_at,
           "lane": lane, "marker": marker, "owned": owned, "peak_rss_bytes": 0,
           "harness_failure": None}
    job["timer"] = threading.Timer(max(0, DEADLINE_SECONDS - (time.monotonic() - monotonic)),
                                   expire, args=(job,))
    job["timer"].daemon = True
    job["timer"].start()
    write_json(run / "started.json", {"id": row["id"], "identity": identity, "start": started,
                                      "pid": process.pid, "marker": marker, "owned": owned})
    return job


def read_report(path, errors):
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("report must be an object")
        return value
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name}: {exc}")
        return {}


def report_fields(report, expected_status):
    coverage = report.get("coverage", {})
    stages = report.get("stages", [])
    source = next((stage for stage in stages if stage.get("name") == "static_source"), {})
    startup = next((stage for stage in stages if stage.get("name") == "startup"), {})
    kernels = source.get("evidence", {}).get("triton", {}).get("kernels", [])
    shapes = coverage.get("source_shapes", {})
    triton_unknown = [kernel for kernel in kernels if kernel.get("status") == "UNKNOWN"]
    triton_unknown_diagnostics = [item for item in source.get("diagnostics", [])
                                 if item.get("code") == "TRITON101"]
    inconclusive = [item for item in report.get("diagnostics", [])
                    if item.get("classification") == "inconclusive"]
    source_unknown = shapes.get("status") == "UNKNOWN" or any(
        item.get("status") == "UNKNOWN" for item in shapes.get("findings", []))
    status = report.get("overall_status")
    return {
        "status": status if status in STATUSES else None, "report_status": status,
        "expected_status_match": status in STATUSES and status == expected_status,
        "diagnostics": report.get("diagnostics", []), "stages": stages, "coverage": coverage,
        "source_shape_status": shapes.get("status", "NOT_RUN"), "source_unknown": source_unknown,
        "static_triton_unknown": bool(triton_unknown or triton_unknown_diagnostics),
        "static_triton_unknown_kernels": triton_unknown,
        "static_triton_unknown_diagnostics": triton_unknown_diagnostics,
        "raw_inconclusive": bool(inconclusive) or any(
            stage.get("status") == "INCONCLUSIVE" for stage in stages),
        "raw_inconclusive_diagnostics": inconclusive,
        "active_coverage": {"startup": coverage.get("startup", {}),
                            "startup_evidence": startup.get("evidence", {}),
                            "runtime_shapes": coverage.get("runtime_shapes", {}),
                            "static_resolutions": coverage.get("static_resolutions", []),
                            "unresolved": coverage.get("unresolved", [])},
        "stage": coverage.get("budget", {}).get("current_stage"),
    }


def save_worker_progress(job):
    errors = []
    progress = read_report(job["run"] / "progress.json", errors)
    worker_path = progress.get("coverage", {}).get("worker_progress_path")
    if worker_path:
        value = read_report(Path(worker_path), errors)
        if value:
            write_json(job["run"] / "startup_progress.json", value)


def finish_case(job):
    job["timer"].cancel()
    job["timer"].join()
    save_worker_progress(job)
    kill_owned(job)
    job["process"].wait()
    for handle in job["handles"]:
        handle.close()
    ended = time.time()
    run = job["run"]
    errors = []
    report = read_report(run / "report.json", errors)
    progress = read_report(run / "progress.json", errors)
    speculative = read_report(run / "progress.speculative.json", errors)
    fields = report_fields(report or progress, job["row"]["expected_status"])
    if not report:
        fields.update(status=None, report_status=None, expected_status_match=False)
    result = {**job["row"], **fields,
              "identity": job["identity"],
              "checker_tree_sha256": job["identity"]["checker_tree_sha256"],
              "start": job["start"], "end": ended, "seconds": time.monotonic() - job["monotonic"],
              "queue_wait_seconds": job["queue_wait_seconds"], "lane": job["lane"],
              "peak_rss_bytes": job["peak_rss_bytes"], "exit_code": job["process"].returncode,
              "harness_failure": job["harness_failure"], "report_errors": errors,
              "report": str(run / "report.json") if report else None,
              "intermediate": progress,
              "speculative": speculative or report.get("coverage", {}).get("speculative", {}),
              "deadline_seconds": DEADLINE_SECONDS}
    if result["harness_failure"] is None:
        if result["exit_code"] != 0:
            result["harness_failure"] = "controller_failed"
        elif result["status"] is None:
            result["harness_failure"] = "missing_or_invalid_final_report"
    if result["harness_failure"]:
        result["expected_status_match"] = False
    if not report:
        result["stage"] = progress.get("coverage", {}).get("budget", {}).get("current_stage")
    result["artifact_sha256"] = {str(path): sha256(path) for path in sorted(run.iterdir())
                                 if path.is_file() and path.name != "outcome.json"
                                 and not path.name.endswith(".tmp")}
    if result["report"]:
        result["report_sha256"] = result["artifact_sha256"][result["report"]]
    write_json(run / "outcome.json", result)
    print(result["id"], result["status"], f"{result['seconds']:.3f}s",
          result["harness_failure"] or "", flush=True)
    return result


def summary(results):
    durations = sorted(row["seconds"] for row in results)
    return {
        "completed": len(results), "status_counts": dict(Counter(row["status"] or "NO_REPORT"
                                                                  for row in results)),
        "by_family": {family: dict(Counter(row["status"] or "NO_REPORT" for row in results
                                           if row["family"] == family))
                      for family in sorted({row["family"] for row in results})},
        "by_category": {category: dict(Counter(row["status"] or "NO_REPORT" for row in results
                                               if row["category"] == category))
                        for category in sorted({row["category"] for row in results})},
        "latency_seconds": {"mean": statistics.mean(durations) if durations else None,
                            "median": statistics.median(durations) if durations else None,
                            "p95": durations[math.ceil(len(durations) * .95) - 1]
                            if durations else None, "max": max(durations) if durations else None},
        "unexpected_ids": [row["id"] for row in results if not row["expected_status_match"]],
        "problematic_ids": [row["id"] for row in results if not row["expected_status_match"]
                            or row["source_unknown"] or row["static_triton_unknown"]
                            or row["raw_inconclusive"]
                            or row["status"] in {"PASS_INCONCLUSIVE", "BLOCK_INCONCLUSIVE"}],
        "harness_failure_ids": [row["id"] for row in results if row["harness_failure"]],
        "raw_source_unknown_ids": [row["id"] for row in results if row["source_unknown"]],
        "raw_triton_unknown_ids": [row["id"] for row in results if row["static_triton_unknown"]],
        "raw_unknown_ids": [row["id"] for row in results
                            if row["source_unknown"] or row["static_triton_unknown"]],
        "raw_inconclusive_ids": [row["id"] for row in results if row["raw_inconclusive"]],
    }


def plot_results(output, results):
    if not results:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib unavailable"
    colors = dict(zip(STATUSES, ("#2a9d8f", "#68a030", "#e9c46a", "#f4a261", "#c43c39"),
                      strict=True))
    figure, (schedule, metrics) = plt.subplots(2, 1, figsize=(15, 8), constrained_layout=True)
    origin = min(row["start"] for row in results)
    for row in results:
        schedule.barh(row["lane"], row["seconds"], left=row["start"] - origin,
                      color=colors.get(row["status"], "#666666"), height=.75)
    schedule.set(xlabel="Seconds since first case", ylabel="CPU admission slot",
                 title="Frozen Triton corpus: CPU-only bounded preflight")
    metrics.scatter(range(len(results)), [row["seconds"] for row in results], s=12,
                    c=[colors.get(row["status"], "#666666") for row in results])
    metrics.set(xlabel="Case in completion order", ylabel="End-to-end seconds")
    for status, color in colors.items():
        metrics.scatter([], [], c=color, label=status)
    metrics.legend(ncol=3, fontsize=8)
    figure.savefig(output / "schedule-metrics.png", dpi=150)
    plt.close(figure)
    return None


def evaluate(args):
    output, checker = args.output.resolve(), args.checker.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _evaluate(args, output, checker)


def _evaluate(args, output, checker):
    started = time.time()
    rows = load_index(args.index.resolve(), args.ids)
    files = checker_files(checker)
    checker_hash = json_hash(files)
    identities = {row["id"]: case_identity(row, checker_hash) for row in rows}
    reserves = {row["id"]: reservation(row) for row in rows}
    receipt = {"checker": str(checker), "checker_tree_sha256": checker_hash,
               "checker_files": files, "index_sha256": sha256(args.index),
               "selected_ids": [row["id"] for row in rows], "identities": identities,
               "harness_sha256": sha256(__file__), "deadline_seconds": DEADLINE_SECONDS,
               "memory_budget_bytes": MEMORY_BUDGET, "workers": args.workers,
               "cache": False, "cpu_only": True}
    receipt_path = output / "receipt.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
        raise ValueError("run receipt mismatch; refusing to mix inputs or implementations")
    write_json(receipt_path, receipt)
    results = load_completed(output, identities)
    preserved = preserve_interrupted(output, identities)
    write_json(output / "results.json", results)
    done_ids = {row["id"] for row in results}
    pending = [row for row in rows if row["id"] not in done_ids]
    active = []
    stopped = None
    previous_handlers = {}

    def stop(signum, _frame):
        nonlocal stopped
        stopped = f"signal_{signum}_draining"

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.signal(signum, stop)
    last_progress = 0.0
    last_results = time.monotonic()
    gate = quota_gate(args.quota_receipt)
    observed = {}
    harness_error = None
    try:
        while pending or active:
            snapshot = process_snapshot()
            for job in list(active):
                owned = track_owned(job, snapshot)
                job["peak_rss_bytes"] = max(job["peak_rss_bytes"], sum(
                    snapshot[pid]["rss"] for pid in owned))
                save_worker_progress(job)
                if job["process"].poll() is not None:
                    result = finish_case(job)
                    if case_identity(job["row"], checker_hash) != job["identity"]:
                        raise ValueError(f"{job['row']['id']}: candidate changed during execution")
                    results.append(result)
                    active.remove(job)
            if time.monotonic() - last_results >= 30:
                write_json(output / "results.json", results)
                last_results = time.monotonic()
            gate = quota_gate(args.quota_receipt)
            if not gate["allowed"]:
                stopped = stopped or gate["reason"]
            if checker_files(checker) != files:
                stopped = "frozen_checker_changed"
            observed = memory_observation(snapshot)
            while pending and len(active) < args.workers and stopped is None:
                outstanding = sum(reserves[job["row"]["id"]] for job in active)
                index = first_fitting(pending, reserves, outstanding, observed)
                if index is None:
                    break
                row = pending.pop(index)
                lane = next(slot for slot in range(args.workers)
                            if slot not in {job["lane"] for job in active})
                active.append(start_case(
                    row, identities[row["id"]], checker, output, started, lane))
            if time.monotonic() - last_progress >= 2 or not active:
                progress = {**summary(results), "selected": len(rows), "pending": len(pending),
                            "active_ids": [job["row"]["id"] for job in active],
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                            "stop_reason": stopped, "quota": gate, "memory": observed}
                write_json(output / "progress.json", progress)
                last_progress = time.monotonic()
            if stopped and not active:
                break
            if pending and not active and any(
                reserves[row["id"]] > MEMORY_BUDGET for row in pending
            ):
                stopped = "case_reservation_exceeds_memory_budget"
                break
            if pending or active:
                time.sleep(.25)
    except Exception as exc:
        stopped = "harness_error"
        harness_error = f"{type(exc).__name__}: {exc}"
    finally:
        for job in active:
            job["harness_failure"] = job["harness_failure"] or "harness_interrupted"
            kill_owned(job)
            results.append(finish_case(job))
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    write_json(output / "results.json", results)
    final = {**summary(results), "selected": len(rows),
             "pending_ids": [row["id"] for row in pending],
             "complete": not pending and len(results) == len(rows), "stop_reason": stopped,
             "checker_tree_sha256": checker_hash,
             "checker_unchanged": checker_files(checker) == files,
             "started_at": started, "finished_at": time.time(), "quota": gate,
             "preserved_interrupted_attempts": preserved,
             "harness_error": harness_error, "plot_error": plot_results(output, results)}
    write_json(output / "done.json", final)
    write_json(output / "progress.json", final)
    return 0 if final["complete"] and final["checker_unchanged"] and not harness_error else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--checker", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--quota-receipt", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())

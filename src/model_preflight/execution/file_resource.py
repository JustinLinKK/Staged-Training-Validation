"""Correlate a native Torch archive write with the worker's file-size limit."""

from __future__ import annotations

import ast
import base64
import dis
import hashlib
import importlib.metadata
import signal
import stat
from os import stat as _stat
from pathlib import Path
from resource import RLIMIT_FSIZE, getrlimit
from signal import getsignal as _getsignal
from signal import signal as _signal
from sys import exc_info as _exc_info
from types import CodeType, FrameType, FunctionType, TracebackType
from typing import Any

from model_preflight.execution.call_positions import call_position
from model_preflight.execution.pinned_workflow import _code_sha256, _compiled


def _instruction(code: CodeType, offset: int) -> dis.Instruction | None:
    instructions = [item for item in dis.get_instructions(code) if item.offset <= offset]
    return instructions[-1] if instructions else None


class TorchFileLimitObserver:
    """Observe only; never rewrite a save call, raise from a signal, or certify success."""

    def __init__(self, torch: Any, submission: dict[str, Any], limit: int) -> None:
        self.limit = limit
        self.roots = [Path(path).resolve() for name, path in submission["paths"].items()
                      if name in {"output_dir", "scratch_dir"}]
        self.previous: Any = None
        self.callback = self._signal
        self.active = False
        self.integrity = True
        self.ready = False
        self.slots: list[tuple[Any, str, Any]] = []
        self.functions: list[tuple[FunctionType, CodeType]] = []
        self.closures: list[tuple[FunctionType, tuple[Any, ...]]] = []
        self.events: list[dict[str, Any]] = []
        self.source = ""
        self.source_sha256 = ""
        self.save_code: CodeType | None = None
        self.write_code: CodeType | None = None
        self.exit_code: CodeType | None = None
        self.trace_code: CodeType | None = None
        self.position: tuple[int | None, ...] = ()
        self.writer_type: Any = None
        self.writer_context_type: Any = None
        self.storage_type: Any = None
        self.storage_nbytes: Any = None
        try:
            from model_preflight.execution import startup_pipeline

            operation = vars(startup_pipeline)["_operation"]
            if type(operation) is not FunctionType:
                return
            self.trace_code = next(item for item in operation.__code__.co_consts
                                   if isinstance(item, CodeType) and item.co_name == "trace")
            self.slots.append((startup_pipeline, "_operation", operation))
            self.functions.append((operation, operation.__code__))
            serialization = torch.serialization
            path = Path(serialization.__file__).resolve(strict=True)
            distribution = importlib.metadata.distribution("torch")
            records = [item for item in distribution.files or []
                       if item.name == path.name
                       and Path(str(distribution.locate_file(item))).resolve() == path]
            if (len(records) != 1 or records[0].hash is None
                    or records[0].hash.mode != "sha256"):
                return
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
            if encoded != records[0].hash.value:
                return
            compiled, _ = _compiled(path, digest)
            codes = {item.co_name: item for item in compiled.co_consts
                     if isinstance(item, CodeType)}
            writer = serialization._open_zipfile_writer_file
            class_code = codes["_open_zipfile_writer_file"]
            methods = {item.co_name: item for item in class_code.co_consts
                       if isinstance(item, CodeType)}
            opener = serialization._opener
            opener_methods = {item.co_name: item for item in codes["_opener"].co_consts
                              if isinstance(item, CodeType)}
            for owner, names, expected in [
                (serialization, ["save", "_save", "_open_zipfile_writer", "_is_path"], codes),
                (writer, ["__init__", "__exit__"], methods),
                (opener, ["__init__", "__enter__"], opener_methods),
            ]:
                for name in names:
                    function = vars(owner)[name]
                    if (type(function) is not FunctionType
                            or _code_sha256(function.__code__) != _code_sha256(expected[name])):
                        return
                    closure = tuple(cell.cell_contents for cell in function.__closure__ or ())
                    if closure and (owner is not writer or function.__code__.co_freevars
                                    != ("__class__",) or len(closure) != 1
                                    or closure[0] is not writer):
                        return
                    self.slots.append((owner, name, function))
                    self.functions.append((function, function.__code__))
                    self.closures.append((function, closure))
            self.writer_type = torch._C.PyTorchFileWriter
            self.writer_context_type = writer
            self.storage_type = torch.UntypedStorage
            self.storage_nbytes = self.storage_type.nbytes
            self.slots.extend([
                (torch, "serialization", serialization), (torch, "_C", torch._C),
                (torch, "save", serialization.save),
                (torch, "UntypedStorage", self.storage_type),
                (torch._C, "PyTorchFileWriter", self.writer_type),
                (serialization, "_open_zipfile_writer_file", writer),
                (serialization, "_opener", opener),
                (self.writer_type, "write_record", vars(self.writer_type)["write_record"]),
                (self.writer_type, "write_end_of_file",
                 vars(self.writer_type)["write_end_of_file"]),
            ])
            tree = ast.parse(content)
            body = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_save")
            calls = [node for node in ast.walk(body) if isinstance(node, ast.Call)
                     and ast.unparse(node) == "zip_file.write_record(name, storage, num_bytes)"]
            if len(calls) != 1:
                return
            call = calls[0]
            self.position = (call.lineno, call.end_lineno, call.col_offset, call.end_col_offset)
            self.save_code = serialization.save.__code__
            self.write_code = serialization._save.__code__
            self.exit_code = writer.__exit__.__code__
            self.source, self.source_sha256 = str(path), digest
            self.ready = True
        except (AttributeError, KeyError, OSError, TypeError, ValueError, StopIteration,
                importlib.metadata.PackageNotFoundError):
            self.ready = False

    def _trusted(self) -> bool:
        try:
            return (self.ready
                    and all(vars(owner).get(name) is value for owner, name, value in self.slots)
                    and all(function.__code__ is code for function, code in self.functions)
                    and self.storage_type.nbytes is self.storage_nbytes
                    and all(len(function.__closure__ or ()) == len(values)
                            and all(cell.cell_contents is value for cell, value in
                                    zip(function.__closure__ or (), values, strict=True))
                            for function, values in self.closures))
        except (AttributeError, ValueError):
            return False

    def __enter__(self) -> TorchFileLimitObserver:
        if not self._trusted() or self.limit <= 0 or getrlimit(RLIMIT_FSIZE) != (self.limit,) * 2:
            return self
        self.previous = _getsignal(signal.SIGXFSZ)
        # Leave native default termination intact; the parent already recognizes SIGXFSZ.
        if self.previous == signal.SIG_DFL:
            return self
        try:
            _signal(signal.SIGXFSZ, self.callback)
            self.active = True
        except (OSError, ValueError):
            self.integrity = False
        return self

    def __exit__(self, *args: Any) -> None:
        if not self.active:
            return
        unchanged = _getsignal(signal.SIGXFSZ) is self.callback
        self.integrity = self.integrity and unchanged
        if unchanged:
            _signal(signal.SIGXFSZ, self.previous)
        self.active = False

    def _signal(self, number: int, frame: FrameType | None) -> None:
        try:
            if (number == signal.SIGXFSZ and frame is not None and self.active and self.integrity
                    and _getsignal(signal.SIGXFSZ) is self.callback and self._trusted()
                    and getrlimit(RLIMIT_FSIZE) == (self.limit,) * 2):
                self._capture(frame)
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            self.integrity = False
        finally:
            if callable(self.previous):
                self.previous(number, frame)

    def _capture(self, frame: FrameType) -> None:
        caller = frame.f_back
        if caller is None:
            return
        # Python 3.12 can deliver the pending signal in our cleanup-entry tracer.
        if (frame.f_code is self.trace_code and frame.f_locals.get("event") == "call"
                and frame.f_locals["frame"] is caller
                and caller.f_code is self.exit_code):
            frame = caller
            caller = frame.f_back
            if caller is None:
                return
        offset = frame.f_lasti
        original: BaseException | None = None
        writer_context = None
        if frame.f_code is self.save_code:
            # Python 3.10 delivers the pending signal while save unwinds _save.
            kind, error, trace = _exc_info()
            if (kind is not RuntimeError or type(error) is not RuntimeError
                    or trace is None or trace is not error.__traceback__
                    or trace.tb_frame is not frame or trace.tb_lasti != offset
                    or trace.tb_next is None or trace.tb_next.tb_next is not None):
                return
            original, caller = error, frame
            trace = trace.tb_next
            frame, offset = trace.tb_frame, trace.tb_lasti
            if frame.f_back is not caller:
                return
        elif frame.f_code is self.exit_code:
            # CPython can deliver the pending signal only as native cleanup starts.
            instruction = _instruction(frame.f_code, offset)
            arguments = frame.f_locals.get("args")
            writer_context = frame.f_locals.get("self")
            if (offset != 0 or instruction is None or instruction.opname != "RESUME"
                    or caller.f_code is not self.save_code
                    or type(writer_context) is not self.writer_context_type
                    or type(arguments) is not tuple or len(arguments) != 3
                    or arguments[0] is not RuntimeError or type(arguments[1]) is not RuntimeError
                    or type(arguments[2]) is not TracebackType):
                return
            original = arguments[1]
            trace = arguments[2]
            if (trace is not arguments[1].__traceback__ or trace.tb_frame is not caller
                    or trace.tb_next is None or trace.tb_next.tb_next is not None):
                return
            trace = trace.tb_next
            frame, offset = trace.tb_frame, trace.tb_lasti
            if frame.f_back is not caller:
                return
        if frame.f_code is not self.write_code:
            return
        instruction = _instruction(frame.f_code, offset)
        if (instruction is None or instruction.opname not in {"CALL", "CALL_METHOD"}
                or call_position(frame.f_code, instruction) != self.position
                or caller.f_code is not self.save_code):
            return
        writer = frame.f_locals.get("zip_file")
        storage = frame.f_locals.get("storage")
        count = frame.f_locals.get("num_bytes")
        destination = caller.f_locals.get("f")
        if (type(writer) is not self.writer_type or type(storage) is not self.storage_type
                or type(count) is not int or count <= 0 or self.storage_nbytes(storage) != count
                or caller.f_locals.get("opened_zipfile") is not writer
                or type(destination) is not str or not destination.isascii()):
            return
        if writer_context is not None and (
                vars(writer_context).get("file_like") is not writer
                or vars(writer_context).get("file_stream") is not None
                or vars(writer_context).get("name") != destination):
            return
        path = Path(destination).resolve(strict=True)
        if not any(root in path.parents for root in self.roots):
            return
        metadata = _stat(path)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != self.limit:
            return
        if len(self.events) >= 32:
            self.integrity = False
            return
        self.events.append({"frame": frame, "instruction": instruction.offset, "writer": writer,
                            "path": str(path), "device": metadata.st_dev,
                            "inode": metadata.st_ino, "bytes": metadata.st_size,
                            "requested_storage_bytes": count, "original_exception": original,
                            "signal_delivery": ("cleanup_entry" if original is not None
                                                else "record_write")})

    def failure(self, error: BaseException) -> dict[str, Any] | None:
        if not self.events:
            return None
        outer = error.__traceback__
        while outer is not None and outer.tb_next is not None:
            outer = outer.tb_next
        # A later candidate exception must not inherit an earlier handled write failure.
        if (type(error) is not RuntimeError or outer is None
                or all(outer.tb_frame.f_code is not code
                       for code in (self.write_code, self.exit_code))):
            return None
        pending: list[BaseException] = [error]
        seen = set()
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            trace = current.__traceback__
            while trace is not None and trace.tb_next is not None:
                trace = trace.tb_next
            if isinstance(current, RuntimeError) and trace is not None:
                for event in self.events:
                    if (event["original_exception"] is not None
                            and current is not event["original_exception"]):
                        continue
                    if trace.tb_frame is not event["frame"]:
                        continue
                    instruction = _instruction(trace.tb_frame.f_code, trace.tb_lasti)
                    if instruction is None or instruction.offset != event["instruction"]:
                        continue
                    post_error = {
                        "writer_identity_unchanged": self._trusted(),
                        "signal_handler_unchanged": self.integrity and
                            _getsignal(signal.SIGXFSZ) is self.previous,
                        "rlimit_unchanged": getrlimit(RLIMIT_FSIZE) == (self.limit,) * 2,
                        "destination_unchanged": False,
                    }
                    try:
                        metadata = _stat(event["path"])
                        post_error["destination_unchanged"] = (
                            metadata.st_dev, metadata.st_ino, metadata.st_size) == (
                                event["device"], event["inode"], self.limit)
                    except OSError:
                        pass
                    return {
                        "signal": "SIGXFSZ", "path": event["path"],
                        "signal_delivery": event["signal_delivery"],
                        "file_bytes": event["bytes"], "device": event["device"],
                        "inode": event["inode"],
                        "requested_storage_bytes": event["requested_storage_bytes"],
                        "observed_rlimit_fsize_bytes": [self.limit, self.limit],
                        "writer_source": self.source, "writer_source_sha256": self.source_sha256,
                        "exception_type": type(current).__name__,
                        "outer_exception_type": type(error).__name__,
                        "post_error_confirmation": post_error,
                        "scope": "SIGXFSZ correlated with the authenticated native Torch record "
                                 "write in this exception chain; candidate correctness unresolved",
                    }
            pending.extend(cause for cause in (current.__cause__, current.__context__)
                           if cause is not None)
        return None

"""Bounded reads of declared fixture metadata; never imports candidate dependencies."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


class FixtureUnavailable(Exception):
    pass


@dataclass(frozen=True)
class ColumnNames:
    names: tuple[str, ...]


@dataclass
class TableMetadata:
    columns: ColumnNames


class FixtureMetadata:
    def __init__(self, root: str | None) -> None:
        # Manifest loading already resolves the root, once, before source analysis.
        self.root = Path(root) if root is not None else None
        if self.root is not None and not self.root.is_absolute():
            raise FixtureUnavailable("fixture_root must be normalized before source analysis")
        self.reads = 0

    def path(self, value: Any) -> Path:
        if self.root is None:
            raise FixtureUnavailable("filesystem path requires declared fixture_root")
        if not isinstance(value, (str, PurePosixPath)):
            raise FixtureUnavailable("fixture path must be a string or pathlib path")
        path = Path(value)
        if not path.is_absolute():
            raise FixtureUnavailable("relative fixture paths require the worker working directory")
        if ".." in path.parts or not path.is_relative_to(self.root):
            raise FixtureUnavailable("fixture path escapes declared fixture_root")
        current = self.root
        for part in path.relative_to(self.root).parts:
            current = current / part
            if current.is_symlink():
                raise FixtureUnavailable("fixture metadata through a symlink is unsupported")
        self.reads += 1
        if self.reads > 64:
            raise FixtureUnavailable("fixture metadata read budget")
        return path

    def read_csv(self, args: list[Any], options: dict[str, Any]) -> TableMetadata:
        if (len(args) != 1 or options.keys() - {"nrows", "usecols"}
                or ("nrows" in options and (
                    type(options["nrows"]) is not int or options["nrows"] < 0))):
            raise FixtureUnavailable("unsupported CSV metadata options")
        path = self.path(args[0])
        if path.suffix.lower() != ".csv" or not path.is_file():
            raise FixtureUnavailable("CSV metadata requires a regular uncompressed .csv file")
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                header = stream.readline(65537)
            if len(header) > 65536:
                raise FixtureUnavailable("CSV header exceeds metadata budget")
            columns = next(csv.reader([header], strict=True))
        except (OSError, UnicodeError, csv.Error, StopIteration) as exc:
            raise FixtureUnavailable("cannot read CSV header metadata") from exc
        if (not columns or len(columns) > 4096 or any(not name for name in columns)
                or len(columns) != len(set(columns))):
            raise FixtureUnavailable("CSV metadata requires unique nonempty column names")
        usecols = options.get("usecols")
        if usecols is not None:
            if (not isinstance(usecols, (list, tuple))
                    or not all(isinstance(name, str) and name in columns for name in usecols)):
                raise FixtureUnavailable("unsupported CSV column selection")
            columns = [name for name in columns if name in usecols]
        return TableMetadata(ColumnNames(tuple(columns)))

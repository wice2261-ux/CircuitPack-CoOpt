"""Read and write EasyEDA log records while preserving their original text."""

import json
import os
import re
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

_DECODER = json.JSONDecoder()
_NEWLINE = re.compile(r"\r\n|\n|\r")


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@dataclass
class StreamRecord:
    raw_line: str
    header: dict[str, Any]
    payload: Any
    has_payload: bool
    doc_index: int
    doc_type: str | None
    line_ending: str = ""
    _modified: bool = False

    @property
    def kind(self) -> str:
        return self.header.get("type", "")

    @property
    def id(self) -> str:
        return str(self.header.get("id", ""))

    @property
    def keyed_id(self) -> list[Any]:
        if self.id.startswith("["):
            try:
                parts = json.loads(self.id)
                if isinstance(parts, list) and parts and parts[0] == self.kind:
                    return parts
            except ValueError:
                pass
        return []

    def update_payload(self, **changes: Any) -> None:
        """Update fields and mark a record for serialization only if they changed."""
        if not isinstance(self.payload, dict):
            raise ValueError(f"{self.kind} {self.id!r} has no object payload")
        updated = self.payload | changes
        if updated != self.payload:
            self.payload = updated
            self._modified = True

    def serialize(self) -> str:
        if not self._modified:
            return self.raw_line
        payload = _json(self.payload) if self.has_payload else ""
        return f"{_json(self.header)}||{payload}|{self.line_ending}"


class RecordStream:
    """An editable stream of consecutive DOCHEAD sections."""

    def __init__(self, records: list[StreamRecord], *, bom: bool = False):
        self.records = records
        self.bom = bom

    @classmethod
    def load(cls, path: str | Path) -> "RecordStream":
        path = Path(path)
        try:
            return cls.parse(path.read_bytes().decode("utf-8"))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc

    @classmethod
    def parse(cls, source: str) -> "RecordStream":
        bom = source.startswith("\ufeff")
        if bom:
            source = source[1:]
        parts = _NEWLINE.split(source)
        # Split only on physical newlines. Unicode line separators can occur in JSON.
        endings = iter(match.group() for match in _NEWLINE.finditer(source))
        records: list[StreamRecord] = []
        doc_index, doc_type = -1, None
        for index, line in enumerate(parts):
            ending = next(endings, "")
            if not line and not ending:
                continue
            raw = line + ending
            if not line.strip():
                records.append(StreamRecord(raw, {}, None, False, doc_index, doc_type, ending))
                continue
            try:
                header, end = _DECODER.raw_decode(line, len(line) - len(line.lstrip()))
                if not isinstance(header, dict) or not line[end:].lstrip().startswith("||"):
                    raise ValueError("Expected a JSON record header followed by ||")
                data = line[end:].lstrip()[2:].rstrip()
                if data.endswith("|"):
                    data = data[:-1]
                elif index != len(parts) - 1:
                    raise ValueError("Missing record terminator |")
                # Real exports can omit the final record's delimiter and newline.
                has_payload = bool(data.strip())
                payload = json.loads(data) if has_payload else None
                if header.get("type") == "DOCHEAD":
                    if not isinstance(payload, dict) or not isinstance(payload.get("docType"), str):
                        raise ValueError("DOCHEAD is missing docType")
                    doc_index += 1
                    doc_type = payload["docType"]
            except ValueError as exc:
                raise ValueError(f"line {index + 1}: {exc}") from exc
            records.append(StreamRecord(raw, header, payload, has_payload, doc_index, doc_type, ending))
        return cls(records, bom=bom)

    def sections(self, doc_type: str) -> Iterator[StreamRecord]:
        return (record for record in self.records if record.kind == "DOCHEAD" and record.doc_type == doc_type)

    def section_records(self, doc_index: int) -> list[StreamRecord]:
        return [record for record in self.records if record.doc_index == doc_index]

    def section_doc_keys(self, doc_types: set[str] | None = None) -> set[tuple[str, str]]:
        return {
            (record.doc_type, record.payload["uuid"])
            for record in self.records
            if record.kind == "DOCHEAD" and isinstance(record.payload.get("uuid"), str)
            and (doc_types is None or record.doc_type in doc_types)
        }

    def insert_section_before(self, target_doc_index: int, section_records: list[StreamRecord]) -> int:
        if not section_records or section_records[0].kind != "DOCHEAD" or any(
            record.kind == "DOCHEAD" for record in section_records[1:]
        ):
            raise ValueError("Expected exactly one DOCHEAD section")
        position = next((i for i, record in enumerate(self.records)
                         if record.doc_index == target_doc_index and record.kind == "DOCHEAD"), None)
        if position is None:
            raise ValueError(f"No DOCHEAD section at index {target_doc_index}")
        ending = self.records[position].line_ending or next(
            (record.line_ending for record in self.records if record.line_ending), "\n"
        )
        doc_type = section_records[0].doc_type
        cloned = []
        for record in section_records:
            line = record.serialize().rstrip("\r\n")
            if record.kind and not line.rstrip().endswith("|"):
                line += "|"
            cloned.append(replace(record, header=deepcopy(record.header), payload=deepcopy(record.payload),
                                  doc_index=target_doc_index, doc_type=doc_type,
                                  raw_line=line + ending, line_ending=ending, _modified=False))
        for record in self.records[position:]:
            if record.doc_index >= target_doc_index:
                record.doc_index += 1
        self.records[position:position] = cloned
        return target_doc_index

    def active_records(self, doc_index: int) -> list[StreamRecord]:
        """Resolve the latest record by type/id in a section, honoring tombstones."""
        selected: dict[tuple[str, str | int], tuple[int, StreamRecord]] = {}
        for position, record in enumerate(self.records):
            if record.doc_index != doc_index or not record.kind:
                continue
            key = (record.kind, record.id or position)
            previous = selected.get(key)
            if previous and previous[1].header.get("ticket", 0) > record.header.get("ticket", 0):
                continue
            selected[key] = (position, record)
        return [
            record for _, record in sorted(selected.values(), key=lambda entry: entry[0])
            if isinstance(record.payload, dict)
        ]

    def insert_records(self, doc_index: int, records: list[tuple[dict, dict]]) -> None:
        if not records:
            return
        following = next(
            (i for i, record in enumerate(self.records) if record.doc_index > doc_index),
            len(self.records),
        )
        previous = self.records[following - 1]
        ending = previous.line_ending or next(
            (record.line_ending for record in reversed(self.records[:following]) if record.line_ending), "\n"
        )
        # Preserve the final atom's framing by leaving it at EOF when possible.
        if not previous.line_ending:
            if previous.kind == "DOCHEAD":
                terminator = "" if previous.raw_line.rstrip().endswith("|") else "|"
                previous.raw_line = previous.raw_line.rstrip() + terminator + ending
                previous.line_ending = ending
            else:
                following -= 1
        self.records[following:following] = [
            StreamRecord("", header, payload, True, doc_index, previous.doc_type, ending, True)
            for header, payload in records
        ]

    def to_bytes(self) -> bytes:
        prefix = "\ufeff" if self.bom else ""
        return (prefix + "".join(record.serialize() for record in self.records)).encode("utf-8")

    def save(self, path: str | Path) -> None:
        """Write atomically, keeping the original file intact on serialization failure."""
        path = Path(path)
        data = self.to_bytes()
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(data)
                handle.close()
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)

"""Export an observed complete-line prefix of the PS5 console log as UTF-8.

Reads console_status.json and its UTF-16LE log without changing either. Writes
only console_readable.log and console_export.json under reports/issue-3. The
export is a point-in-time snapshot and never claims final workflow completion.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPORT_ROOT = Path(__file__).resolve().parents[1] / "reports/issue-3"
CLIENT_TIMEZONE = timezone(timedelta(hours=8))


def now():
    return datetime.now(CLIENT_TIMEZONE).isoformat()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def complete_line_prefix(raw):
    """Find LF code units on UTF-16 boundaries; discard any incomplete tail.

    Searching raw bytes without alignment can mistake a byte crossing two Unicode
    code units for LF. Truncating before decoding also safely drops a partially
    written final surrogate pair or odd final byte, with every byte accounted for.
    """
    if not raw.startswith(b"\xff\xfe"):
        raise ValueError("Expected the original Windows PowerShell 5 UTF-16LE BOM (FF FE)")
    even_end = 2 + ((len(raw) - 2) // 2) * 2
    end = 2
    for offset in range(even_end - 2, 1, -2):
        if raw[offset:offset + 2] == b"\n\x00":
            end = offset + 2
            break
    prefix = raw[2:end]
    text = prefix.decode("utf-16-le", errors="strict")
    return text, end


def atomic_write(path, content):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def main():
    started_at = now()
    status_path = REPORT_ROOT / "console_status.json"
    status_bytes = status_path.read_bytes()
    status = json.loads(status_bytes.decode("utf-8-sig"))
    source_path = Path(status["log_path"]).resolve()
    if not source_path.is_relative_to((REPORT_ROOT / "console").resolve()):
        raise ValueError("Console source path is outside this attempt's console directory")
    # Read at most the initial length: a live appending writer cannot extend this
    # read indefinitely. The raw-byte hash covers exactly the bytes actually read.
    with source_path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        raw = handle.read(before.st_size)
        after = os.fstat(handle.fileno())
    text, prefix_end = complete_line_prefix(raw)
    export_bytes = text.encode("utf-8")  # No BOM; preserve the source CRLF/LF text.
    output = REPORT_ROOT / "console_readable.log"
    metadata_path = REPORT_ROOT / "console_export.json"
    metadata = {
        "attempt_id": "issue-3", "export_started_at": started_at, "exported_at": now(),
        "source_path": str(source_path), "source_encoding": "UTF-16LE",
        "source_bom_hex": "fffe", "source_bom_note": "Original PS5 Tee-Object log has a UTF-16LE BOM; the UTF-8 export omits the BOM.",
        "source_bytes_observed_before_read": before.st_size,
        "source_bytes_read": len(raw), "source_bytes_observed_after_read": after.st_size,
        "source_raw_snapshot_sha256": digest(raw),
        "source_raw_hash_scope": "Exactly source_bytes_read bytes, including BOM and any discarded incomplete tail; not a claim about later appends.",
        "source_last_write_before_read": datetime.fromtimestamp(before.st_mtime, CLIENT_TIMEZONE).isoformat(),
        "source_last_write_after_read": datetime.fromtimestamp(after.st_mtime, CLIENT_TIMEZONE).isoformat(),
        "source_changed_during_read": before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns,
        "source_read_reached_initial_length": len(raw) == before.st_size,
        "exported_source_prefix_bytes_including_bom": prefix_end,
        "exported_source_prefix_sha256": digest(raw[:prefix_end]),
        "discarded_incomplete_tail_bytes": len(raw) - prefix_end,
        "complete_newline_terminated_lines": text.count("\n"),
        "line_policy": "Only the prefix ending at the last aligned UTF-16LE LF code unit is exported. Any later text, partial code unit or partial surrogate is discarded; no replacement characters are fabricated.",
        "output_path": str(output), "output_encoding": "UTF-8 without BOM",
        "output_bytes": len(export_bytes), "output_sha256": digest(export_bytes),
        "console_status_snapshot": {key: status.get(key) for key in ("status", "stage", "run_id", "pid", "recorded_at", "execution_code_ref")},
        "console_status_snapshot_sha256": digest(status_bytes),
        "claims_final_workflow_completion": False,
        "scope_note": "Read-only export of observed console bytes. The source log is retained unchanged; while the driver is running this is an interim prefix, and even a complete-byte export alone does not establish full workflow completion.",
        "runtime_or_driver_modified": False, "cuda_called": False,
        "exporter_path": str(Path(__file__).resolve()), "exporter_sha256": digest(Path(__file__).read_bytes()),
    }
    atomic_write(output, export_bytes)
    atomic_write(metadata_path, (json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    # Verify the two generated files by reading them back; never rewrite the source.
    readback = output.read_bytes()
    if digest(readback) != metadata["output_sha256"] or readback.decode("utf-8") != text:
        raise RuntimeError("UTF-8 export failed readback verification")
    saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if saved_metadata != metadata:
        raise RuntimeError("Console export metadata failed readback verification")
    print(json.dumps({"output": str(output), "metadata": str(metadata_path),
                      "source_status": status.get("status"), "complete_lines": text.count("\n"),
                      "discarded_tail_bytes": len(raw) - prefix_end, "readback_verified": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

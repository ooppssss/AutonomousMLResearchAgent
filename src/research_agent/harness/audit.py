"""Append-only hash-chained JSONL audit log with rebuildable SQLite index (HARNESS_SPEC 1)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research_agent.models import AuditRecord

GENESIS_PREV_HASH = "0" * 64

VALID_RECORD_TYPES = frozenset({
    "env_profile",
    "intake",
    "routing_call",
    "dataset_audit",
    "protocol_draft",
    "protocol_lock",
    "baseline_result",
    "experiment_run",
    "gate_decision",
    "check_result",
    "stop_decision",
    "deviation",
    "intervention",
    "critique",
    "final_recommendation",
})


def canonical_json(obj: Any) -> bytes:
    """Canonical JSON serialization for deterministic SHA-256 hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_record_hashes(
    seq: int,
    ts: str,
    stage: int,
    actor: str,
    rec_type: str,
    payload: dict[str, Any],
    prev_hash: str,
) -> tuple[str, str]:
    """Compute (payload_hash, hash) per HARNESS_SPEC 1."""
    payload_hash = sha256_bytes(canonical_json(payload))
    header = {
        "seq": seq,
        "ts": ts,
        "stage": stage,
        "actor": actor,
        "type": rec_type,
        "payload_hash": payload_hash,
        "prev_hash": prev_hash,
    }
    rec_hash = sha256_bytes(canonical_json(header))
    return payload_hash, rec_hash


class AuditLogger:
    """Single-writer append-only hash-chained audit logger + SQLite index."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "audit.jsonl"
        self.db_path = self.run_dir / "audit.db"
        self._seq = 0
        self._prev_hash = GENESIS_PREV_HASH
        self._init_db()
        if self.jsonl_path.exists():
            self._load_tail()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_records (
                        seq INTEGER PRIMARY KEY,
                        ts TEXT NOT NULL,
                        stage INTEGER NOT NULL,
                        actor TEXT NOT NULL,
                        type TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        payload_hash TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        hash TEXT NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_type ON audit_records(type)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_stage ON audit_records(stage)")
        finally:
            conn.close()

    def _load_tail(self) -> None:
        last_rec: dict[str, Any] | None = None
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    last_rec = json.loads(line)
        if last_rec is not None:
            self._seq = int(last_rec["seq"]) + 1
            self._prev_hash = str(last_rec["hash"])

    @property
    def last_hash(self) -> str:
        return self._prev_hash

    def append(
        self,
        stage: int,
        actor: str,
        rec_type: str,
        payload: dict[str, Any],
    ) -> AuditRecord:
        if rec_type not in VALID_RECORD_TYPES:
            raise ValueError(f"Invalid audit record type: {rec_type}")
        ts = datetime.now(timezone.utc).isoformat()
        seq = self._seq
        prev_hash = self._prev_hash
        payload_hash, rec_hash = compute_record_hashes(
            seq=seq,
            ts=ts,
            stage=stage,
            actor=actor,
            rec_type=rec_type,
            payload=payload,
            prev_hash=prev_hash,
        )
        record = AuditRecord(
            seq=seq,
            ts=ts,
            stage=stage,
            actor=actor,
            type=rec_type,
            payload=payload,
            payload_hash=payload_hash,
            prev_hash=prev_hash,
            hash=rec_hash,
        )
        line = record.model_dump_json() + "\n"
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO audit_records
                    (seq, ts, stage, actor, type, payload_json, payload_hash, prev_hash, hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.seq,
                        record.ts,
                        record.stage,
                        record.actor,
                        record.type,
                        json.dumps(record.payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
                        record.payload_hash,
                        record.prev_hash,
                        record.hash,
                    ),
                )
        finally:
            conn.close()

        self._seq += 1
        self._prev_hash = rec_hash
        return record

    def read_all(self) -> list[AuditRecord]:
        if not self.jsonl_path.exists():
            return []
        records: list[AuditRecord] = []
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(AuditRecord.model_validate_json(line))
        return records


def rebuild_index(run_dir: str | Path) -> int:
    """Rebuild audit.db from audit.jsonl (source of truth). Returns record count."""
    run_path = Path(run_dir)
    jsonl_path = run_path / "audit.jsonl"
    db_path = run_path / "audit.db"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing audit log: {jsonl_path}")

    records: list[AuditRecord] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(AuditRecord.model_validate_json(line))

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute("DROP TABLE IF EXISTS audit_records")
            conn.execute(
                """
                CREATE TABLE audit_records (
                    seq INTEGER PRIMARY KEY,
                    ts TEXT NOT NULL,
                    stage INTEGER NOT NULL,
                    actor TEXT NOT NULL,
                    type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    hash TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX idx_audit_type ON audit_records(type)")
            conn.execute("CREATE INDEX idx_audit_stage ON audit_records(stage)")
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO audit_records
                    (seq, ts, stage, actor, type, payload_json, payload_hash, prev_hash, hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.seq,
                        rec.ts,
                        rec.stage,
                        rec.actor,
                        rec.type,
                        json.dumps(rec.payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
                        rec.payload_hash,
                        rec.prev_hash,
                        rec.hash,
                    ),
                )
    finally:
        conn.close()
    return len(records)


def verify_chain(run_dir: str | Path) -> tuple[bool, list[str], int, str]:
    """Verify hash chain, contiguous seq, and SQLite index consistency.

    Returns (ok, errors, record_count, final_hash).
    """
    run_path = Path(run_dir)
    jsonl_path = run_path / "audit.jsonl"
    db_path = run_path / "audit.db"
    errors: list[str] = []

    if not jsonl_path.exists():
        return False, [f"Missing audit.jsonl at {jsonl_path}"], 0, GENESIS_PREV_HASH

    expected_prev = GENESIS_PREV_HASH
    expected_seq = 0
    records: list[AuditRecord] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
                rec = AuditRecord.model_validate(data)
            except Exception as exc:
                errors.append(f"Line {line_no}: invalid JSON/record ({exc})")
                continue

            if rec.seq != expected_seq:
                errors.append(f"Line {line_no}: expected seq {expected_seq}, got {rec.seq}")
            if rec.prev_hash != expected_prev:
                errors.append(
                    f"Line {line_no} (seq {rec.seq}): prev_hash mismatch "
                    f"(expected {expected_prev[:12]}, got {rec.prev_hash[:12]})"
                )

            p_hash, r_hash = compute_record_hashes(
                seq=rec.seq,
                ts=rec.ts,
                stage=rec.stage,
                actor=rec.actor,
                rec_type=rec.type,
                payload=rec.payload,
                prev_hash=rec.prev_hash,
            )
            if rec.payload_hash != p_hash:
                errors.append(f"Line {line_no} (seq {rec.seq}): payload_hash mismatch")
            if rec.hash != r_hash:
                errors.append(f"Line {line_no} (seq {rec.seq}): record hash mismatch")

            expected_seq += 1
            expected_prev = rec.hash
            records.append(rec)

    if not db_path.exists():
        errors.append(f"Missing SQLite index at {db_path}")
    else:
        try:
            conn = sqlite3.connect(db_path)
            try:
                rows = conn.execute(
                    "SELECT seq, hash, payload_hash FROM audit_records ORDER BY seq ASC"
                ).fetchall()
            finally:
                conn.close()
            if len(rows) != len(records):
                errors.append(
                    f"SQLite index count mismatch: db={len(rows)} vs jsonl={len(records)}"
                )
            else:
                for rec, (db_seq, db_hash, db_phash) in zip(records, rows):
                    if db_seq != rec.seq or db_hash != rec.hash or db_phash != rec.payload_hash:
                        errors.append(f"SQLite index mismatch at seq {rec.seq}")
        except Exception as exc:
            errors.append(f"SQLite index read error: {exc}")

    return len(errors) == 0, errors, len(records), expected_prev

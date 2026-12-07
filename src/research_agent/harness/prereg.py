"""Immutable preregistration protocol lock (HARNESS_SPEC 2, FR-4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from research_agent.harness.audit import AuditLogger, canonical_json, sha256_bytes
from research_agent.models import Protocol


class ProtocolLockError(RuntimeError):
    """Raised when attempting to modify or bypass a locked protocol."""


class PreregistrationRegistry:
    """Stores an immutable Protocol lock; rejects post-lock writes except deviation records."""

    def __init__(self, run_dir: str | Path, audit: AuditLogger) -> None:
        self.run_dir = Path(run_dir)
        self.audit = audit
        self.lock_file = self.run_dir / "protocol_lock.json"
        self._protocol: Protocol | None = None
        self._protocol_hash: str | None = None
        if self.lock_file.exists():
            self._load()

    def _load(self) -> None:
        data = json.loads(self.lock_file.read_text(encoding="utf-8"))
        self._protocol = Protocol.model_validate(data["protocol"])
        self._protocol_hash = data["protocol_sha256"]

    @property
    def is_locked(self) -> bool:
        return self._protocol is not None

    @property
    def protocol(self) -> Protocol:
        if self._protocol is None:
            raise ProtocolLockError("Protocol has not been locked yet.")
        return self._protocol

    @property
    def protocol_hash(self) -> str:
        if self._protocol_hash is None:
            raise ProtocolLockError("Protocol has not been locked yet.")
        return self._protocol_hash

    def lock(self, protocol: Protocol, baselines: dict[str, float]) -> str:
        """Freeze the protocol and emit the protocol_lock audit record."""
        if self.is_locked:
            raise ProtocolLockError("Protocol is already locked; modifications are forbidden.")

        proto_dict = protocol.model_dump(mode="json")
        proto_hash = sha256_bytes(canonical_json(proto_dict))

        lock_payload = {
            "protocol": proto_dict,
            "protocol_sha256": proto_hash,
            "baselines": baselines,
        }
        self.lock_file.write_text(
            json.dumps(lock_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._protocol = protocol
        self._protocol_hash = proto_hash

        self.audit.append(
            stage=4,
            actor="harness",
            rec_type="protocol_lock",
            payload={
                "protocol_sha256": proto_hash,
                "lock_path": str(self.lock_file),
                "baselines": baselines,
                "delta": protocol.delta,
                "budget_usd": protocol.budget_usd,
                "stopping": protocol.stopping,
                "permitted_models": [m.model_id for m in protocol.permitted_models],
            },
        )
        return proto_hash

    def reject_mutation(self, actor: str, reason: str) -> None:
        """Explicitly reject any attempt to overwrite or mutate the locked protocol."""
        raise ProtocolLockError(
            f"Rejected protocol mutation by {actor}: {reason}. Use request_deviation() instead."
        )

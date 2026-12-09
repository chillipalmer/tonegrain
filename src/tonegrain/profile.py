"""Versioned, machine-readable profile format (``*.tgp.json``).

A profile is one UTF-8 JSON document. Filter taps are stored losslessly as
base64-encoded little-endian float64 with a SHA-256 checksum, so a profile is
self-contained and can be validated before it is loaded on stage. See
docs/profile-format.md for the full schema.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__

FORMAT_ID = "tonegrain.profile"
SCHEMA_VERSION = 1
SUFFIX = ".tgp.json"


def encode_taps(h: np.ndarray) -> dict:
    raw = np.asarray(h, dtype="<f8").tobytes()
    return {
        "encoding": "base64-float64-le",
        "length": int(len(h)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "data": base64.b64encode(raw).decode("ascii"),
    }


def decode_taps(d: dict) -> np.ndarray:
    if d.get("encoding") != "base64-float64-le":
        raise ValueError(f"unsupported tap encoding {d.get('encoding')!r}")
    raw = base64.b64decode(d["data"])
    if hashlib.sha256(raw).hexdigest() != d["sha256"]:
        raise ValueError("filter checksum mismatch: profile is corrupt")
    h = np.frombuffer(raw, dtype="<f8").astype(np.float64)
    if len(h) != d["length"] or not np.all(np.isfinite(h)):
        raise ValueError("filter data is invalid")
    return h


@dataclass
class Profile:
    name: str
    sample_rate: int
    h: np.ndarray
    phase: str
    latency_samples: float
    variant: str = "studio"
    metadata: dict[str, Any] = field(default_factory=dict)  # instrument, pickup, microphone, position, notes
    baseline_h: np.ndarray | None = None
    baseline_eq: dict[str, Any] = field(default_factory=dict)  # band centres and gains
    response: dict[str, Any] = field(default_factory=dict)  # summary curves for analysis
    training: dict[str, Any] = field(default_factory=dict)  # settings, takes, alignment, diagnostics
    created_utc: str = ""
    tonegrain_version: str = __version__

    def to_json(self) -> dict:
        d = {
            "format": FORMAT_ID,
            "schema_version": SCHEMA_VERSION,
            "tonegrain_version": self.tonegrain_version,
            "created_utc": self.created_utc or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "name": self.name,
            "variant": self.variant,
            "metadata": self.metadata,
            "sample_rate": int(self.sample_rate),
            "filter": {
                "phase": self.phase,
                "taps": int(len(self.h)),
                "latency_samples": float(self.latency_samples),
                "latency_ms": 1000.0 * float(self.latency_samples) / self.sample_rate,
                **encode_taps(self.h),
            },
            "response": self.response,
            "training": self.training,
        }
        if self.baseline_h is not None:
            d["baseline_eq"] = {**self.baseline_eq, "filter": {"phase": "minimum", **encode_taps(self.baseline_h)}}
        return d

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if not path.name.endswith(SUFFIX):
            path = path.with_name(path.name + SUFFIX)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2, sort_keys=False) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, d: dict) -> "Profile":
        if d.get("format") != FORMAT_ID:
            raise ValueError("not a tonegrain profile")
        ver = d.get("schema_version")
        if not isinstance(ver, int) or ver > SCHEMA_VERSION:
            raise ValueError(f"profile schema version {ver!r} is newer than this tool supports ({SCHEMA_VERSION})")
        f = d["filter"]
        base = d.get("baseline_eq")
        return cls(
            name=d["name"],
            sample_rate=int(d["sample_rate"]),
            h=decode_taps(f),
            phase=f["phase"],
            latency_samples=float(f["latency_samples"]),
            variant=d.get("variant", "studio"),
            metadata=d.get("metadata", {}),
            baseline_h=decode_taps(base["filter"]) if base else None,
            baseline_eq={k: v for k, v in (base or {}).items() if k != "filter"},
            response=d.get("response", {}),
            training=d.get("training", {}),
            created_utc=d.get("created_utc", ""),
            tonegrain_version=d.get("tonegrain_version", ""),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Profile":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

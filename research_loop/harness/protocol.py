"""Task-neutral protocol values for persistent research harnesses."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from research_loop.harness.records import ArtifactRef

_SHA256_PATTERN = re.compile(r"[a-f0-9]{64}")
HARNESS_SCHEMA = "research_loop.harness.v2"



def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_sha256(path: Path, *, include_symlinks: bool = False) -> str:
    root = Path(path).resolve()
    files: list[dict[str, str]] = []

    def visit(directory: Path) -> None:
        with os.scandir(directory) as entries:
            for entry in sorted(entries, key=lambda item: os.fsencode(item.name)):
                entry_path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    visit(entry_path)
                elif entry.is_file(follow_symlinks=False):
                    files.append({
                        "path": entry_path.relative_to(root).as_posix(),
                        "sha256": file_sha256(entry_path),
                    })
                elif include_symlinks and entry.is_symlink():
                    files.append({"path": entry_path.relative_to(root).as_posix(),
                                  "symlink": os.readlink(entry_path)})
                else:
                    raise ValueError(f"unsupported harness resource entry: {entry_path}")

    visit(root)
    return canonical_sha256(files)


@dataclass(frozen=True)
class HarnessArtifactRule:
    path_pointer: str
    allowed_suffixes: tuple[str, ...]
    max_bytes: int

    def __post_init__(self) -> None:
        if not self.path_pointer.startswith("/"):
            raise ValueError("harness artifact path_pointer must be a non-root JSON Pointer")
        if not self.allowed_suffixes or any(
            not suffix.startswith(".") or "/" in suffix or "\\" in suffix
            for suffix in self.allowed_suffixes
        ):
            raise ValueError("harness artifact suffixes must be non-empty file suffixes")
        if len(set(self.allowed_suffixes)) != len(self.allowed_suffixes):
            raise ValueError("harness artifact suffixes must be unique")
        if isinstance(self.max_bytes, bool) or self.max_bytes < 1:
            raise ValueError("harness artifact max_bytes must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pathPointer": self.path_pointer,
            "allowedSuffixes": list(self.allowed_suffixes),
            "maxBytes": self.max_bytes,
        }


@dataclass(frozen=True)
class HarnessSubmissionContract:
    contract_id: str
    tool_name: str
    payload_schema: Mapping[str, Any]
    artifact_rules: tuple[HarnessArtifactRule, ...] = ()
    max_validation_attempts: int | None = None

    def __post_init__(self) -> None:
        if re.fullmatch(r"[a-z][a-z0-9_]*", self.contract_id) is None:
            raise ValueError("harness contract_id must be a lowercase identifier")
        if re.fullmatch(r"[A-Za-z0-9_-]+", self.tool_name) is None:
            raise ValueError("harness terminal tool_name must be a function identifier")
        try:
            schema = json.loads(json.dumps(dict(self.payload_schema)))
        except (TypeError, ValueError) as exc:
            raise ValueError("harness payload_schema must be JSON serializable") from exc
        if schema.get("type") != "object" or schema.get("additionalProperties") is not False:
            raise ValueError("harness payload_schema must be a strict JSON object schema")
        if len({rule.path_pointer for rule in self.artifact_rules}) != len(self.artifact_rules):
            raise ValueError("harness artifact path pointers must be unique")
        if self.max_validation_attempts is not None and (
            isinstance(self.max_validation_attempts, bool)
            or self.max_validation_attempts < 1
        ):
            raise ValueError("harness max_validation_attempts must be positive")
        object.__setattr__(self, "payload_schema", schema)

    def to_dict(self) -> dict[str, Any]:
        return {
            "contractId": self.contract_id,
            "toolName": self.tool_name,
            "payloadSchema": dict(self.payload_schema),
            "artifactRules": [rule.to_dict() for rule in self.artifact_rules],
            "maxValidationAttempts": self.max_validation_attempts,
        }

    @property
    def canonical_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HarnessProfile:
    profile_id: str
    agents_path: Path
    skill_dirs: tuple[Path, ...] = ()
    agents_sha256: str = ""
    skill_dir_sha256: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if re.fullmatch(r"[a-z][a-z0-9_]*", self.profile_id) is None:
            raise ValueError("harness profile_id must be a lowercase identifier")
        if _SHA256_PATTERN.fullmatch(self.agents_sha256) is None:
            raise ValueError("harness agents_sha256 must be a lowercase SHA-256 digest")
        if len(self.skill_dirs) != len(self.skill_dir_sha256):
            raise ValueError("harness skill directories and digests must have equal length")
        if any(_SHA256_PATTERN.fullmatch(value) is None for value in self.skill_dir_sha256):
            raise ValueError("harness skill directory digests must be lowercase SHA-256 values")

    def to_dict(self) -> dict[str, Any]:
        return {
            "profileId": self.profile_id,
            "agentsPath": str(self.agents_path),
            "agentsSha256": self.agents_sha256,
            "skillDirs": [str(path) for path in self.skill_dirs],
            "skillDirSha256": list(self.skill_dir_sha256),
        }


@dataclass(frozen=True)
class HarnessToolExtension:
    path: Path
    sha256: str
    tool_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if _SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise ValueError("harness tool extension sha256 must be a lowercase SHA-256 digest")
        if not self.tool_names or any(
            re.fullmatch(r"[a-z][a-z0-9_]*", name) is None for name in self.tool_names
        ):
            raise ValueError("harness tool extension names must be lowercase identifiers")
        if len(set(self.tool_names)) != len(self.tool_names):
            raise ValueError("harness tool extension names must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {"path": str(self.path), "sha256": self.sha256, "toolNames": list(self.tool_names)}






def profile_sha256(profile: HarnessProfile) -> str:
    return canonical_sha256({
        "agentsSha256": profile.agents_sha256,
        "profileId": profile.profile_id,
        "skillDirSha256": list(profile.skill_dir_sha256),
    })


@dataclass(frozen=True)
class HarnessLimits:
    wall_time_seconds: int = 1800
    abort_grace_seconds: int = 30
    kill_grace_seconds: int = 10
    tool_call_budgets: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("wall_time_seconds", "abort_grace_seconds", "kill_grace_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"harness {name} must be a positive integer")
        budgets = dict(self.tool_call_budgets)
        if any(
            re.fullmatch(r"[A-Za-z0-9_-]+", name) is None
            or isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 0
            for name, limit in budgets.items()
        ):
            raise ValueError("harness tool budgets require valid names and non-negative integers")
        object.__setattr__(self, "tool_call_budgets", dict(sorted(budgets.items())))

    def to_dict(self) -> dict[str, Any]:
        return {
            "wallTimeSeconds": self.wall_time_seconds,
            "abortGraceSeconds": self.abort_grace_seconds,
            "killGraceSeconds": self.kill_grace_seconds,
            "toolCallBudgets": dict(self.tool_call_budgets),
        }


def parse_tool_call_budgets(
    values: Sequence[str],
    *,
    excluded_tools: Sequence[str] = (),
) -> dict[str, int]:
    budgets: dict[str, int] = {}
    excluded = set(excluded_tools)
    for value in values:
        name, separator, raw_limit = value.partition("=")
        if not separator or re.fullmatch(r"[A-Za-z0-9_-]+", name) is None:
            raise ValueError("harness tool budgets must use NAME=COUNT")
        if name in excluded:
            raise ValueError(f"harness terminal tool cannot have a call budget: {name}")
        if name in budgets:
            raise ValueError(f"duplicate harness tool budget: {name}")
        if not raw_limit.isdigit():
            raise ValueError(f"harness tool budget for {name} must be a non-negative integer")
        budgets[name] = int(raw_limit)
    return dict(HarnessLimits(tool_call_budgets=budgets).tool_call_budgets)


@dataclass(frozen=True)
class HarnessNetworkPolicy:
    allowed_hosts: tuple[str, ...] = ()
    denied_hosts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "allowedHosts": list(self.allowed_hosts),
            "deniedHosts": list(self.denied_hosts),
        }


@dataclass(frozen=True, kw_only=True)
class HarnessWorkerConfig:
    artifact_root: Path
    profile: HarnessProfile
    campaign_id: str
    scope_id: str
    worker_id: str
    owner_epoch: int
    runtime_epoch: int
    task_id: str
    case_id: str
    seed: int
    submission_contract: HarnessSubmissionContract
    limits: HarnessLimits = field(default_factory=HarnessLimits)
    workspace_seed_dir: Path | None = None
    workspace_seed_sha256: str | None = None
    test_suite_dir: Path | None = None
    test_suite_sha256: str | None = None

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.campaign_id, self.scope_id, self.worker_id,
                                               self.task_id, self.case_id)):
            raise ValueError("harness campaign, scope, worker, task, and case identities are required")
        if any(isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 2**53 - 1
               for value in (self.owner_epoch, self.runtime_epoch)):
            raise ValueError("harness epochs must be positive safe integers")
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("harness seed must be non-negative")
        if self.submission_contract.tool_name in self.limits.tool_call_budgets:
            raise ValueError("harness terminal tool cannot have a call budget")
        for name, directory, digest in (
            ("workspace seed", self.workspace_seed_dir, self.workspace_seed_sha256),
            ("test suite", self.test_suite_dir, self.test_suite_sha256),
        ):
            if (directory is None) != (digest is None):
                raise ValueError(f"harness {name} requires a directory and SHA-256 digest")
            if directory is not None and (not directory.is_absolute()
                                          or _SHA256_PATTERN.fullmatch(digest) is None):
                raise ValueError(f"harness {name} requires an absolute directory and SHA-256 digest")

    @property
    def profile_sha256(self) -> str:
        return profile_sha256(self.profile)

    def initialize_payload(self) -> dict[str, Any]:
        return {
            "artifactRoot": str(self.artifact_root),
            "taskId": self.task_id,
            "caseId": self.case_id,
            "seed": self.seed,
            "submissionContractJson": self.submission_contract.canonical_json,
            "submissionContractSha256": self.submission_contract.sha256,
            "profileSha256": self.profile_sha256,
            "profile": self.profile.to_dict(),
            "limits": self.limits.to_dict(),
            **({"workspaceSeed": {"path": str(self.workspace_seed_dir),
                                   "sha256": self.workspace_seed_sha256}}
               if self.workspace_seed_dir is not None else {}),
            **({"testSuite": {"path": str(self.test_suite_dir),
                               "sha256": self.test_suite_sha256}}
               if self.test_suite_dir is not None else {}),

        }


@dataclass(frozen=True)
class HarnessTurn:
    profile_id: str
    delivery_id: str
    turn_attempt_id: str
    round_index: int
    history_from_seq: int
    history_to_seq: int
    history_digest: str
    message: str
    history_view: ArtifactRef | None = None
    basis_continuation_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.profile_id or not self.delivery_id or not self.turn_attempt_id or not self.message:
            raise ValueError("harness turn identity and message must be non-empty")
        if (re.fullmatch(r"[A-Za-z0-9_-]+", self.delivery_id) is None
                or re.fullmatch(r"[A-Za-z0-9_-]+", self.turn_attempt_id) is None):
            raise ValueError("harness delivery and attempt IDs must be safe path components")
        if min(self.round_index, self.history_from_seq, self.history_to_seq) < 0:
            raise ValueError("harness turn indices must be non-negative")
        if self.history_to_seq < self.history_from_seq:
            raise ValueError("harness history_to_seq must not precede history_from_seq")
        if _SHA256_PATTERN.fullmatch(self.history_digest) is None:
            raise ValueError("harness history_digest must be a lowercase SHA-256 digest")
        if self.history_view is not None and (
            self.history_view.format != "json" or self.history_view.size_bytes > 8 * 1024 * 1024
        ):
            raise ValueError("harness history view must be bounded JSON")
        if (self.basis_continuation_sha256 is not None
                and _SHA256_PATTERN.fullmatch(self.basis_continuation_sha256) is None):
            raise ValueError("harness continuation basis must be a lowercase SHA-256 digest")

    def _history_view_dict(self) -> dict[str, Any]:
        ref = self.history_view
        return {"historyView": {"sha256": ref.sha256, "sizeBytes": ref.size_bytes,
                                "uri": ref.uri}} if ref is not None else {}



    @property
    def delivery_digest(self) -> str:
        return canonical_sha256({
            "deliveryId": self.delivery_id,
            "historyDigest": self.history_digest,
            "historyFromSeq": self.history_from_seq,
            "historyToSeq": self.history_to_seq,
            "message": self.message,
            "profileId": self.profile_id,
            "roundIndex": self.round_index,
            **self._history_view_dict(),
        })

    @property
    def attempt_input_digest(self) -> str:
        if self.basis_continuation_sha256 is None:
            raise ValueError("harness attempt is not bound to a worker continuation")
        return canonical_sha256({"deliveryDigest": self.delivery_digest,
                                 "turnAttemptId": self.turn_attempt_id,
                                 "basisContinuationSha256": self.basis_continuation_sha256})

    def to_dict(self) -> dict[str, Any]:
        return {
            "profileId": self.profile_id,
            "deliveryId": self.delivery_id,
            "turnAttemptId": self.turn_attempt_id,
            "roundIndex": self.round_index,
            "historyFromSeq": self.history_from_seq,
            "historyToSeq": self.history_to_seq,
            "historyDigest": self.history_digest,
            "deliveryDigest": self.delivery_digest,
            "basisContinuationSha256": self.basis_continuation_sha256,
            "attemptInputDigest": self.attempt_input_digest,
            "message": self.message,
            **self._history_view_dict(),
        }


@dataclass(frozen=True)
class HarnessSubmittedArtifact:
    path_pointer: str
    relative_path: str
    snapshot_path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.path_pointer.startswith("/"):
            raise ValueError("harness artifact path_pointer must be a non-root JSON Pointer")
        for name, value in (
            ("relative_path", self.relative_path),
            ("snapshot_path", self.snapshot_path),
        ):
            path = PurePosixPath(value)
            if (
                not value
                or "\\" in value
                or ":" in value
                or path.is_absolute()
                or any(part in {"", ".", ".."} for part in path.parts)
            ):
                raise ValueError(f"harness artifact {name} must be a safe POSIX relative path")
        if _SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise ValueError("harness artifact sha256 must be a lowercase SHA-256 digest")
        if isinstance(self.size_bytes, bool) or self.size_bytes < 0:
            raise ValueError("harness artifact size_bytes must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pathPointer": self.path_pointer,
            "relativePath": self.relative_path,
            "snapshotPath": self.snapshot_path,
            "sha256": self.sha256,
            "sizeBytes": self.size_bytes,
        }


@dataclass(frozen=True)
class HarnessSubmissionError:
    path: str
    code: str
    message: str
    hint: str = ""

    def __post_init__(self) -> None:
        if self.path and not self.path.startswith("/"):
            raise ValueError("harness submission error path must be a JSON Pointer")
        if re.fullmatch(r"[a-z][a-z0-9_]*", self.code) is None:
            raise ValueError("harness submission error code must be a lowercase identifier")
        if not self.message.strip():
            raise ValueError("harness submission error message must not be empty")

    def to_dict(self) -> dict[str, str]:
        return {
            "path": self.path,
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
        }


@dataclass(frozen=True)
class HarnessTurnResult:
    profile_id: str
    session_id: str
    delivery_id: str
    turn_attempt_id: str
    round_index: int
    history_from_seq: int
    history_to_seq: int
    history_digest: str
    delivery_digest: str
    attempt_input_digest: str
    payload_digest: str
    replayed: bool
    settlement_kind: Literal["native", "reconciled"]
    submission_status: Literal["accepted", "rejected"]
    submission_id: str
    submission_digest: str
    submission: Mapping[str, Any]
    submitted_artifacts: tuple[HarnessSubmittedArtifact, ...]
    validation_errors: tuple[HarnessSubmissionError, ...]
    usage: dict[str, Any]
    tool_budget: dict[str, dict[str, int]]
    artifacts: dict[str, str]


@dataclass(frozen=True)
class HarnessSubmissionRequest:
    profile_id: str
    turn_attempt_id: str
    attempt_index: int
    submission: Mapping[str, Any]
    artifacts: tuple[HarnessSubmittedArtifact, ...] = ()
    submission_digest: str | None = None

    def __post_init__(self) -> None:
        if not self.profile_id or not self.turn_attempt_id:
            raise ValueError("harness submission identity must not be empty")
        if self.attempt_index < 1:
            raise ValueError("harness submission attempt_index must be positive")
        if not isinstance(self.submission, Mapping):
            raise ValueError("harness submission payload must be a mapping")
        if (
            self.submission_digest is not None
            and _SHA256_PATTERN.fullmatch(self.submission_digest) is None
        ):
            raise ValueError("harness submission_digest must be a lowercase SHA-256 digest")
        object.__setattr__(self, "submission", dict(self.submission))

    @property
    def digest(self) -> str:
        if self.submission_digest is not None:
            return self.submission_digest
        return canonical_sha256({
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "submission": dict(self.submission),
        })


@dataclass(frozen=True)
class HarnessSubmissionValidation:
    decision: Literal["accept", "retry", "reject_turn"] = "accept"
    errors: tuple[HarnessSubmissionError, ...] = ()

    def __post_init__(self) -> None:
        if self.decision not in {"accept", "retry", "reject_turn"}:
            raise ValueError("unsupported harness submission decision")
        if self.decision == "accept" and self.errors:
            raise ValueError("accepted harness submissions cannot contain errors")
        if self.decision != "accept" and not self.errors:
            raise ValueError("rejected harness submissions require errors")

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "errors": [error.to_dict() for error in self.errors],
        }


__all__ = [
    "HarnessArtifactRule",
    "HarnessLimits",
    "HarnessNetworkPolicy",
    "HarnessWorkerConfig",
    "HarnessProfile",
    "HarnessSubmissionContract",
    "HarnessSubmissionError",
    "HarnessSubmissionRequest",
    "HarnessSubmissionValidation",
    "HarnessSubmittedArtifact",
    "HarnessToolExtension",
    "HarnessTurn",
    "HarnessTurnResult",
    "canonical_sha256",
    "directory_sha256",
    "file_sha256",
    "parse_tool_call_budgets",
    "profile_sha256",
]

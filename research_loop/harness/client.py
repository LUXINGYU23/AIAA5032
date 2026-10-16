"""Long-lived JSONL subprocess client for research harness sidecars."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from research_loop.harness.protocol import (
    HARNESS_SCHEMA,
    HarnessWorkerConfig,
    HarnessSubmissionError,
    HarnessSubmissionRequest,
    HarnessSubmissionValidation,
    HarnessSubmittedArtifact,
    HarnessTurn,
    HarnessTurnResult,
)
from research_loop.harness.strict_json import parse_strict_json
from research_loop.harness.artifacts import ArtifactWriter

SubmissionValidator = Callable[[HarnessSubmissionRequest], HarnessSubmissionValidation]
_IDENTITY_KEYS = {"type", "requestId", "schema", "campaignId", "scopeId",
                  "workerId", "ownerEpoch", "runtimeEpoch"}

class HarnessError(RuntimeError):
    def __init__(self, message: str, *, turn_usage: Mapping[str, Mapping[str, Any]] | None = None):
        super().__init__(message)
        self.turn_usage = {profile: dict(usage) for profile, usage in (turn_usage or {}).items()}


class HarnessClient:
    def __init__(
        self,
        command: Sequence[str],
        *,
        api_key: str,
        config: HarnessWorkerConfig,
        environment: Mapping[str, str] | None = None,
        response_timeout_seconds: float | None = None,
    ) -> None:
        if not command:
            raise ValueError("harness command must not be empty")
        if not api_key:
            raise ValueError("harness API key must not be empty")
        timeout = (config.limits.wall_time_seconds + config.limits.abort_grace_seconds
                   if response_timeout_seconds is None else response_timeout_seconds)
        if timeout <= 0:
            raise ValueError("harness response timeout must be positive")
        self.command = tuple(str(part) for part in command)
        self._api_key = api_key
        self._environment = dict(environment or {})
        self.config = config
        self.response_timeout_seconds = float(timeout)
        self._process: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[str | None] = queue.Queue()
        self._pending: dict[str, queue.Queue[str | None]] = {}
        self._pending_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._termination_lock = threading.Lock()
        self._unexpected_output: str | None = None
        self._stderr: deque[str] = deque(maxlen=40)
        self._request_index = 0
        self._active_turn: tuple[str, threading.Event] | None = None
        self._schema: str | None = None
        self.execution_state: str | None = None

    def start(self) -> None:
        if self._process is not None:
            raise HarnessError("harness client is already started")
        self._start_process()



    def _start_process(self) -> None:
        if not self._api_key:
            raise HarnessError("harness client is closed")
        self._responses = queue.Queue()
        with self._pending_lock:
            self._pending.clear()
            self._unexpected_output = None
            self._active_turn = None
        self._stderr = deque(maxlen=40)
        secret_values = {self._api_key}
        process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=os.name == "posix",
            env={
                name: value
                for name, value in os.environ.items()
                if value not in secret_values
            } | self._environment,
        )
        self._process = process
        assert process.stdout is not None and process.stderr is not None
        threading.Thread(target=self._read_stdout, args=(process.stdout,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(process.stderr, self._stderr), daemon=True).start()
        try:
            self._schema = self._wait_for_ready()
            self._request(
                "bootstrap_secret",
                {"apiKey": self._api_key},
                "secret_bootstrapped",
            )
            initialized = self._request(
                "initialize", self.config.initialize_payload(),
                "initialized",
            )
            if initialized["profileId"] != self.config.profile.profile_id:
                raise HarnessError("harness initialized a different role")
            self.execution_state = initialized["executionState"]
            if self.execution_state not in {"ready", "reconcile_only"}:
                raise HarnessError("harness initialized with an invalid execution state")
        except BaseException:
            self._stop_process()
            raise

    def run_turn(
        self,
        turn: HarnessTurn,
        *,
        submission_validator: SubmissionValidator,
    ) -> HarnessTurnResult:
        if self.execution_state == "reconcile_only":
            raise HarnessError("harness session requires reconciliation before another turn")
        terminal_validation: tuple[str, str] | None = None
        validation_submissions = 0
        payload_json, payload_digest = self.prepare_turn_payload(turn)
        finished = threading.Event()
        with self._pending_lock:
            if self._active_turn is not None:
                raise HarnessError("harness already has an active turn")
            self._active_turn = (turn.turn_attempt_id, finished)

        def validate(request: HarnessSubmissionRequest) -> HarnessSubmissionValidation:
            nonlocal terminal_validation, validation_submissions
            if request.profile_id != turn.profile_id or request.turn_attempt_id != turn.turn_attempt_id:
                raise HarnessError(
                    "harness submission validation request does not match the turn"
                )
            validation_submissions = request.attempt_index
            validation = submission_validator(request)
            maximum = self.config.submission_contract.max_validation_attempts
            if (
                validation.decision == "retry"
                and maximum is not None
                and request.attempt_index >= maximum
            ):
                validation = HarnessSubmissionValidation("reject_turn", validation.errors)
            if validation.decision != "retry":
                status = "accepted" if validation.decision == "accept" else "rejected"
                terminal_validation = (status, request.digest)
            return validation

        try:
            payload = self._request(
                "run_turn",
                {"payloadJson": payload_json, "payloadDigest": payload_digest},
                "turn_committed",
                submission_validator=validate,
            )
            result = _parse_turn_result(payload.get("turn"))
            result.usage["validationSubmissions"] = validation_submissions
            if (
                result.profile_id != turn.profile_id
                or result.delivery_id != turn.delivery_id
                or result.delivery_digest != turn.delivery_digest
                or result.turn_attempt_id != turn.turn_attempt_id
                or result.round_index != turn.round_index
                or result.history_from_seq != turn.history_from_seq
                or result.history_to_seq != turn.history_to_seq
                or result.history_digest != turn.history_digest
                or result.attempt_input_digest != turn.attempt_input_digest
                or result.payload_digest != payload_digest
            ):
                raise HarnessError("harness response does not match the requested turn")
            interrupted = (terminal_validation is None and result.settlement_kind == "native"
                           and result.submission_status == "rejected"
                           and result.submission_id == f"{turn.turn_attempt_id}-interrupted"
                           and not result.submission and not result.submitted_artifacts
                           and not result.usage["unfinishedProviderCallIds"]
                           and len(result.validation_errors) == 1
                           and result.validation_errors[0].code == "interrupted_turn")
            if not result.replayed and not interrupted and terminal_validation != (
                result.submission_status,
                result.submission_digest,
            ):
                raise HarnessError("harness committed a submission without matching task validation")
            return result
        except HarnessError as exc:
            self.execution_state = "reconcile_only"
            exc.turn_usage.setdefault(turn.profile_id, {})["validationSubmissions"] = validation_submissions
            raise
        finally:
            finished.set()
            with self._pending_lock:
                if self._active_turn == (turn.turn_attempt_id, finished):
                    self._active_turn = None

    def prepare_turn_payload(self, turn: HarnessTurn) -> tuple[str, str]:
        if turn.profile_id != self.config.profile.profile_id:
            raise ValueError("harness turn profile differs from worker")
        payload_json = json.dumps(
            {"campaignId": self.config.campaign_id, "turn": turn.to_dict()},
            separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        )
        payload_digest = ArtifactWriter(self.config.artifact_root / "input-payloads").write_bytes(
            payload_json.encode("utf-8"), format="json",
        ).sha256
        return payload_json, payload_digest

    def inspect_turn(self, turn: HarnessTurn, *, payload_digest: str) -> tuple[str, HarnessTurnResult | None]:
        if turn.profile_id != self.config.profile.profile_id:
            raise ValueError("harness turn profile differs from worker")
        payload_digest = _required_digest(payload_digest, "payloadDigest")
        response = self._request("inspect_turn", {
            "profileId": turn.profile_id, "deliveryId": turn.delivery_id,
            "turnAttemptId": turn.turn_attempt_id, "deliveryDigest": turn.delivery_digest,
            "attemptInputDigest": turn.attempt_input_digest, "payloadDigest": payload_digest,
        }, "turn_inspected", timeout_seconds=30)
        if (response["profileId"] != turn.profile_id or response["deliveryId"] != turn.delivery_id
                or response["turnAttemptId"] != turn.turn_attempt_id):
            raise HarnessError("harness inspect response identity mismatch")
        status = response["status"]
        if status not in {"unstarted", "unknown", "unsettled", "committed"}:
            raise HarnessError("harness inspect response has invalid status")
        if status != "committed":
            if response["turn"] is not None:
                raise HarnessError("harness inspect response has unexpected commit")
            return status, None
        result = _parse_turn_result(response["turn"])
        if (result.profile_id != turn.profile_id or result.delivery_id != turn.delivery_id
                or result.turn_attempt_id != turn.turn_attempt_id
                or result.delivery_digest != turn.delivery_digest
                or result.attempt_input_digest != turn.attempt_input_digest
                or result.payload_digest != payload_digest):
            raise HarnessError("harness inspect commit identity mismatch")
        return status, result

    def cancel_turn(self, turn: HarnessTurn, *, reason: str) -> None:
        if turn.profile_id != self.config.profile.profile_id:
            raise ValueError("harness turn profile differs from worker")
        if not reason:
            raise ValueError("harness cancellation reason must not be empty")
        with self._pending_lock:
            active = self._active_turn
            process = self._process
        if active is None or active[0] != turn.turn_attempt_id or process is None:
            raise HarnessError("harness cancel does not match an active turn")
        deadline = time.monotonic() + self.config.limits.abort_grace_seconds
        try:
            response = self._request("cancel_turn", {
                "profileId": turn.profile_id,
                "turnAttemptId": turn.turn_attempt_id,
                "reason": reason,
            }, "cancel_requested", timeout_seconds=self.config.limits.abort_grace_seconds)
            if (response["profileId"] != turn.profile_id or
                    response["turnAttemptId"] != turn.turn_attempt_id):
                raise HarnessError("harness cancel response identity mismatch")
        except HarnessError:
            self._terminate_process(process)
            raise
        if not active[1].wait(max(0, deadline - time.monotonic())):
            self._terminate_process(process)
            raise HarnessError("harness cancel exceeded abort grace; turn requires reconciliation")

    def reconcile_turn(self, turn: HarnessTurn, *, payload_digest: str,
                       prepared_sha256: str) -> HarnessTurnResult:
        response = self._request("reconcile_turn", {
            "profileId": turn.profile_id, "deliveryId": turn.delivery_id,
            "turnAttemptId": turn.turn_attempt_id, "deliveryDigest": turn.delivery_digest,
            "attemptInputDigest": turn.attempt_input_digest,
            "payloadDigest": _required_digest(payload_digest, "payloadDigest"),
            "preparedSha256": _required_digest(prepared_sha256, "preparedSha256"),
        }, "turn_reconciled", timeout_seconds=30)
        result = _parse_turn_result(response["turn"])
        if (result.profile_id != turn.profile_id or result.turn_attempt_id != turn.turn_attempt_id
                or result.delivery_id != turn.delivery_id
                or result.delivery_digest != turn.delivery_digest
                or result.attempt_input_digest != turn.attempt_input_digest
                or result.payload_digest != payload_digest):
            raise HarnessError("harness reconciliation response identity differs")
        if response["executionState"] not in {"ready", "reconcile_only"}:
            raise HarnessError("harness reconciliation returned invalid execution state")
        self.execution_state = response["executionState"]
        return result

    def close(self) -> None:
        process = self._process
        try:
            if process is not None and process.poll() is None:
                if self._schema is None:
                    self._terminate_process(process)
                else:
                    try:
                        self._request("close", {}, "closed", timeout_seconds=30)
                    except HarnessError:
                        self._terminate_process(process)
                    try:
                        process.wait(timeout=self.config.limits.kill_grace_seconds)
                    except subprocess.TimeoutExpired:
                        self._terminate_process(process)
        finally:
            try:
                self._stop_process()
            finally:
                self._api_key = ""

    def _stop_process(self) -> None:
        if self._process is not None:
            self._terminate_process(self._process)
            if self._process.stdin is not None:
                try:
                    self._process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
        self._process = None
        self._schema = None
        self.execution_state = None

    def __enter__(self) -> "HarnessClient":
        self.start()
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.close()

    def _request(
        self,
        frame_type: str,
        fields: dict[str, Any],
        expected_type: str,
        *,
        timeout_seconds: float | None = None,
        submission_validator: SubmissionValidator | None = None,
    ) -> dict[str, Any]:
        frame = self._frame(self._next_request_id(), frame_type, fields)
        response_queue: queue.Queue[str | None] = queue.Queue()
        with self._pending_lock:
            if self._unexpected_output is not None:
                raise HarnessError(self._unexpected_output)
            self._pending[frame["requestId"]] = response_queue
        try:
            return self._await_request(frame, frame_type, expected_type, response_queue,
                                       timeout_seconds, submission_validator)
        finally:
            with self._pending_lock:
                self._pending.pop(frame["requestId"], None)

    def _await_request(
        self, frame: dict[str, Any], frame_type: str, expected_type: str,
        response_queue: queue.Queue[str | None], timeout_seconds: float | None,
        submission_validator: SubmissionValidator | None,
    ) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdin is None:
            raise HarnessError("harness client is not started")
        if process.poll() is not None:
            raise self._process_error("harness sidecar exited")
        self._send_frame(frame)
        timeout = self.response_timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._terminate_process(process)
                raise self._process_error("harness sidecar response timed out")
            try:
                line = response_queue.get(timeout=remaining)
            except queue.Empty as exc:
                self._terminate_process(process)
                raise self._process_error("harness sidecar response timed out") from exc
            if line is None:
                self._terminate_process(process)
                raise self._process_error("harness sidecar output closed")
            try:
                response = parse_strict_json(line)
            except (json.JSONDecodeError, ValueError) as exc:
                raise HarnessError("harness sidecar returned invalid JSON") from exc
            if not isinstance(response, dict) or response.get("requestId") != frame["requestId"]:
                raise HarnessError("harness sidecar response requestId mismatch")
            if (
                response.get("schema") != self._schema
                or response.get("campaignId") != self.config.campaign_id
                or response.get("scopeId") != self.config.scope_id
                or response.get("workerId") != self.config.worker_id
                or response.get("ownerEpoch") != self.config.owner_epoch
                or response.get("runtimeEpoch") != self.config.runtime_epoch
            ):
                raise HarnessError("harness sidecar response protocol identity mismatch")
            if response.get("type") != "submission_validation_requested":
                break
            if submission_validator is None:
                self._terminate_process(process)
                raise HarnessError("harness requested submission validation outside run_turn")
            try:
                validation_started = time.monotonic()
                self._answer_submission_validation(response, submission_validator)
                deadline += time.monotonic() - validation_started
            except BaseException:
                self._terminate_process(process)
                raise
        if response.get("type") == "error":
            _assert_response_keys(response, _IDENTITY_KEYS | {"error"})
            error = response.get("error")
            message = error.get("message") if isinstance(error, dict) else "unknown sidecar error"
            turn_usage = {}
            turn_payload = json.loads(frame["payloadJson"]) if frame_type == "run_turn" else {}
            requested_turn = turn_payload.get("turn", {})
            raw_usage = error.get("turnUsage", []) if isinstance(error, dict) else []
            if not isinstance(raw_usage, list):
                raise HarnessError("harness error turnUsage must be an array")
            for item in raw_usage:
                _assert_response_keys(item, {"profileId", "turnAttemptId", "usage"})
                profile = _required_string(item["profileId"], "profileId")
                if (profile in turn_usage or profile != requested_turn.get("profileId")
                        or item["turnAttemptId"] != requested_turn.get("turnAttemptId")):
                    raise HarnessError("harness error usage does not match the requested turn")
                turn_usage[profile] = _parse_usage(item["usage"])
            raise HarnessError(
                str(message), turn_usage=turn_usage,
            )
        if response.get("type") != expected_type:
            raise HarnessError(f"expected harness response {expected_type!r}")
        expected_keys = {
            "secret_bootstrapped": _IDENTITY_KEYS,
            "initialized": _IDENTITY_KEYS | {"profileId", "manifest", "executionState"},
            "turn_committed": _IDENTITY_KEYS | {"turn"},
            "turn_reconciled": _IDENTITY_KEYS | {"turn", "executionState"},
            "turn_inspected": _IDENTITY_KEYS | {"profileId", "deliveryId", "turnAttemptId", "status", "turn"},
            "cancel_requested": _IDENTITY_KEYS | {"profileId", "turnAttemptId"},
            "closed": _IDENTITY_KEYS,
        }
        _assert_response_keys(response, expected_keys[expected_type])
        return response

    def _answer_submission_validation(
        self,
        response: dict[str, Any],
        validator: SubmissionValidator,
    ) -> None:
        _assert_response_keys(response, _IDENTITY_KEYS | {
            "validationId",
            "profileId", "turnAttemptId", "attemptIndex", "submission", "artifacts",
            "submissionJson", "submissionDigest",
        })
        submission = response["submission"]
        if not isinstance(submission, dict):
            raise HarnessError("harness submission validation request has invalid payload")
        artifacts = _parse_submitted_artifacts(response["artifacts"])
        submission_digest = _required_digest(response["submissionDigest"], "submissionDigest")
        _verify_submission_json(
            response["submissionJson"],
            submission_digest,
            submission,
            response["artifacts"],
        )
        request = HarnessSubmissionRequest(
            profile_id=_required_string(response["profileId"], "profileId"),
            turn_attempt_id=_required_string(response["turnAttemptId"], "turnAttemptId"),
            attempt_index=_required_positive_int(response["attemptIndex"], "attemptIndex"),
            submission=dict(submission),
            artifacts=artifacts,
            submission_digest=submission_digest,
        )
        validation = validator(request)
        if not isinstance(validation, HarnessSubmissionValidation):
            raise HarnessError("submission validator returned an invalid result")
        self._send_frame({
            **self._frame(response["requestId"], "submission_validation_result"),
            "validationId": _required_string(response["validationId"], "validationId"),
            "submissionDigest": submission_digest,
            **validation.to_dict(),
        })

    def _frame(
        self,
        request_id: str,
        frame_type: str,
        fields: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._schema is None:
            raise HarnessError("harness sidecar did not declare a schema")
        return {
            "type": frame_type,
            "requestId": request_id,
            "schema": self._schema,
            "campaignId": self.config.campaign_id,
            "scopeId": self.config.scope_id,
            "workerId": self.config.worker_id,
            "ownerEpoch": self.config.owner_epoch,
            "runtimeEpoch": self.config.runtime_epoch,
            **dict(fields or {}),
        }

    def _wait_for_ready(self) -> str:
        process = self._process
        if process is None:
            raise HarnessError("harness client is not started")
        timeout = min(self.response_timeout_seconds, 30)
        try:
            line = self._responses.get(timeout=timeout)
        except queue.Empty as exc:
            raise self._process_error("harness sidecar did not declare a schema") from exc
        if line is None:
            raise self._process_error("harness sidecar exited before declaring a schema")
        try:
            response = parse_strict_json(line)
        except (json.JSONDecodeError, ValueError) as exc:
            raise HarnessError("harness sidecar returned invalid JSON") from exc
        _assert_response_keys(response, {"type", "schema"})
        if response.get("type") != "ready":
            raise HarnessError("harness sidecar did not declare a schema")
        schema = response.get("schema")
        if schema != HARNESS_SCHEMA:
            raise HarnessError("harness sidecar schema mismatch")
        return schema

    def _send_frame(self, frame: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            raise self._process_error("harness sidecar is not running")
        try:
            encoded = json.dumps(frame, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            parse_strict_json(encoded)
            with self._write_lock:
                process.stdin.write(encoded + "\n")
                process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise self._process_error("harness sidecar input failed") from exc

    def _next_request_id(self) -> str:
        with self._pending_lock:
            self._request_index += 1
            return f"python-{self._request_index:06d}"

    def _process_error(self, message: str) -> HarnessError:
        detail = "".join(self._stderr).strip()
        return HarnessError(f"{message}: {detail}" if detail else message)

    def _terminate_process(self, process: subprocess.Popen[str]) -> None:
        with self._termination_lock:
            self.execution_state = "reconcile_only"
            _terminate(process, self.config.limits.kill_grace_seconds)

    def _read_stdout(self, stream) -> None:
        try:
            with stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        parsed = json.loads(line)
                        request_id = parsed.get("requestId") if isinstance(parsed, dict) else None
                    except ValueError:
                        request_id = None
                    with self._pending_lock:
                        target = self._pending.get(request_id) if isinstance(request_id, str) else None
                        if target is not None:
                            target.put(line)
                        elif self._schema is None and not self._pending:
                            self._responses.put(line)
                        elif self._pending:
                            self._unexpected_output = "harness sidecar emitted a frame for an unknown request"
                            for pending in self._pending.values():
                                pending.put(line)
                        else:
                            self._unexpected_output = "harness sidecar emitted an unsolicited frame"
        finally:
            self._responses.put(None)
            with self._pending_lock:
                for pending in self._pending.values():
                    pending.put(None)

    @staticmethod
    def _read_stderr(stream, stderr: deque[str]) -> None:
        with stream:
            for line in stream:
                stderr.append(line)


def _terminate(process: subprocess.Popen[str], kill_grace_seconds: float) -> None:
    if os.name != "posix":
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=kill_grace_seconds)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=kill_grace_seconds)
        return

    group_id = process.pid
    deadline = time.monotonic() + kill_grace_seconds
    try:
        os.killpg(group_id, signal.SIGTERM)
    except ProcessLookupError:
        pass
    while _group_alive(group_id) and time.monotonic() < deadline - kill_grace_seconds / 2:
        time.sleep(0.05)
    if _group_alive(group_id):
        try:
            os.killpg(group_id, signal.SIGKILL)
        except ProcessLookupError:
            pass
    while _group_alive(group_id) and time.monotonic() < deadline:
        time.sleep(0.05)
    if _group_alive(group_id):
        raise HarnessError("harness process group termination is unconfirmed")
    try:
        process.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired as exc:
        raise HarnessError("harness process termination is unconfirmed") from exc


def _group_alive(group_id: int) -> bool:
    if sys.platform == "darwin":
        # Darwin may report EPERM for a defunct process group. Inspect members
        # explicitly so a reaped child does not mask the original startup error.
        result = subprocess.run(["/bin/ps", "-axo", "pgid=,stat="],
                                capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            return any(len(fields := line.split()) == 2 and fields[0] == str(group_id)
                       and not fields[1].startswith(("Z", "X"))
                       for line in result.stdout.splitlines())
    try:
        os.killpg(group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # Unknown liveness must not be treated as confirmed cleanup.
    if sys.platform == "linux":
        found = False
        with os.scandir("/proc") as entries:
            for entry in entries:
                if not entry.name.isdecimal():
                    continue
                try:
                    with open(entry.path + "/stat", encoding="utf-8") as stream:
                        fields = stream.read().rsplit(")", 1)[1].split()
                    member_group = int(fields[2])
                except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
                    continue
                if member_group != group_id:
                    continue
                found = True
                if fields[0] not in {"Z", "X"}:
                    return True
        if found:
            return False
    return True


def _parse_turn_result(value: Any) -> HarnessTurnResult:
    if not isinstance(value, dict):
        raise HarnessError("committed harness turn must be an object")
    _assert_response_keys(value, {
        "profileId", "sessionId", "deliveryId", "turnAttemptId", "roundIndex", "historyFromSeq",
        "historyToSeq", "historyDigest", "deliveryDigest", "attemptInputDigest", "payloadDigest", "replayed",
        "submissionStatus", "submissionId", "submissionJson", "submissionDigest", "submission",
        "submittedArtifacts", "validationErrors", "usage", "toolBudget", "artifacts", "settlementKind",
    })
    submission = value.get("submission")
    usage = value.get("usage")
    artifacts = value.get("artifacts")
    if not isinstance(submission, dict):
        raise HarnessError("committed harness turn has invalid submission")
    if not isinstance(usage, dict) or not isinstance(artifacts, dict):
        raise HarnessError("committed harness turn has invalid metadata")
    usage = _parse_usage(usage)
    tool_budget = _tool_budget(value["toolBudget"], usage["toolCalls"])
    _assert_response_keys(artifacts, {"turn", "session"})
    submitted_artifacts = _parse_submitted_artifacts(value["submittedArtifacts"])
    validation_errors = _parse_submission_errors(value["validationErrors"])
    submission_status = value["submissionStatus"]
    if submission_status not in {"accepted", "rejected"}:
        raise HarnessError("committed harness turn has invalid submissionStatus")
    if submission_status == "accepted" and validation_errors:
        raise HarnessError("accepted harness turn cannot contain validation errors")
    if submission_status == "rejected" and not validation_errors:
        raise HarnessError("rejected harness turn must contain validation errors")
    submission_digest = _required_digest(value["submissionDigest"], "submissionDigest")
    _verify_submission_json(
        value["submissionJson"],
        submission_digest,
        submission,
        value["submittedArtifacts"],
    )
    replayed = value["replayed"]
    if not isinstance(replayed, bool):
        raise HarnessError("committed harness turn has invalid replayed")
    settlement_kind = value["settlementKind"]
    if settlement_kind not in {"native", "reconciled"}:
        raise HarnessError("committed harness turn has invalid settlementKind")
    history_from_seq = _required_nonnegative_int(value["historyFromSeq"], "historyFromSeq")
    history_to_seq = _required_nonnegative_int(value["historyToSeq"], "historyToSeq")
    if history_to_seq < history_from_seq:
        raise HarnessError("committed harness turn has invalid history range")
    return HarnessTurnResult(
        profile_id=_required_string(value["profileId"], "profileId"),
        session_id=_required_string(value["sessionId"], "sessionId"),
        delivery_id=_required_string(value["deliveryId"], "deliveryId"),
        turn_attempt_id=_required_string(value["turnAttemptId"], "turnAttemptId"),
        round_index=_required_nonnegative_int(value["roundIndex"], "roundIndex"),
        history_from_seq=history_from_seq,
        history_to_seq=history_to_seq,
        history_digest=_required_digest(value["historyDigest"], "historyDigest"),
        delivery_digest=_required_digest(value["deliveryDigest"], "deliveryDigest"),
        attempt_input_digest=_required_digest(value["attemptInputDigest"], "attemptInputDigest"),
        payload_digest=_required_digest(value["payloadDigest"], "payloadDigest"),
        replayed=replayed,
        settlement_kind=settlement_kind,
        submission_status=submission_status,
        submission_id=_required_string(value["submissionId"], "submissionId"),
        submission_digest=submission_digest,
        submission=dict(submission),
        submitted_artifacts=submitted_artifacts,
        validation_errors=validation_errors,
        usage=usage,
        tool_budget=tool_budget,
        artifacts={str(key): str(item) for key, item in artifacts.items() if item is not None},
    )


def _parse_usage(value: Any) -> dict[str, Any]:
    _assert_response_keys(value, {"providerCalls", "unsettledProviderCallIds",
                                  "unfinishedProviderCallIds", "toolCalls", "artifactBytes"})
    for name in ("unsettledProviderCallIds", "unfinishedProviderCallIds"):
        items = value[name]
        if (not isinstance(items, list) or any(not isinstance(item, str) or not item for item in items)
                or len(set(items)) != len(items)):
            raise HarnessError(f"harness {name} are invalid")
    if not set(value["unfinishedProviderCallIds"]) <= set(value["unsettledProviderCallIds"]):
        raise HarnessError("unfinished provider calls must remain unsettled")
    return {
        "providerCalls": _required_nonnegative_int(value["providerCalls"], "providerCalls"),
        "unsettledProviderCallIds": list(value["unsettledProviderCallIds"]),
        "unfinishedProviderCallIds": list(value["unfinishedProviderCallIds"]),
        "toolCalls": _nonnegative_int_mapping(value["toolCalls"], "toolCalls"),
        "artifactBytes": _required_nonnegative_int(value["artifactBytes"], "artifactBytes"),
    }


def _verify_submission_json(
    value: Any,
    digest: str,
    submission: Any,
    artifacts: Any,
) -> None:
    if not isinstance(value, str):
        raise HarnessError("harness submissionJson must be a string")
    if hashlib.sha256(value.encode("utf-8")).hexdigest() != digest:
        raise HarnessError("harness submissionJson digest mismatch")
    try:
        envelope = parse_strict_json(value)
    except (json.JSONDecodeError, ValueError) as error:
        raise HarnessError("harness submissionJson is invalid JSON") from error
    if (
        not isinstance(envelope, dict)
        or set(envelope) != {"artifacts", "submission"}
        or envelope["submission"] != submission
        or envelope["artifacts"] != artifacts
    ):
        raise HarnessError("harness submissionJson does not match the submitted payload")


def _parse_submitted_artifacts(value: Any) -> tuple[HarnessSubmittedArtifact, ...]:
    if not isinstance(value, list):
        raise HarnessError("harness submittedArtifacts must be an array")
    artifacts: list[HarnessSubmittedArtifact] = []
    for raw in value:
        if not isinstance(raw, dict):
            raise HarnessError("harness submitted artifact must be an object")
        _assert_response_keys(raw, {
            "pathPointer", "relativePath", "snapshotPath", "sha256", "sizeBytes",
        })
        try:
            artifact = HarnessSubmittedArtifact(
                path_pointer=_required_string(raw["pathPointer"], "pathPointer"),
                relative_path=_required_string(raw["relativePath"], "relativePath"),
                snapshot_path=_required_string(raw["snapshotPath"], "snapshotPath"),
                sha256=_required_digest(raw["sha256"], "sha256"),
                size_bytes=_required_nonnegative_int(raw["sizeBytes"], "sizeBytes"),
            )
        except ValueError as exc:
            raise HarnessError(str(exc)) from exc
        artifacts.append(artifact)
    if len({artifact.path_pointer for artifact in artifacts}) != len(artifacts):
        raise HarnessError("harness submitted artifact pointers must be unique")
    return tuple(artifacts)


def _parse_submission_errors(value: Any) -> tuple[HarnessSubmissionError, ...]:
    if not isinstance(value, list):
        raise HarnessError("harness validationErrors must be an array")
    errors: list[HarnessSubmissionError] = []
    for raw in value:
        if not isinstance(raw, dict):
            raise HarnessError("harness validation error must be an object")
        _assert_response_keys(raw, {"path", "code", "message", "hint"})
        path = raw["path"]
        hint = raw["hint"]
        if not isinstance(path, str) or not isinstance(hint, str):
            raise HarnessError("harness validation error path and hint must be strings")
        try:
            errors.append(HarnessSubmissionError(
                path=path,
                code=_required_string(raw["code"], "code"),
                message=_required_string(raw["message"], "message"),
                hint=hint,
            ))
        except ValueError as exc:
            raise HarnessError(str(exc)) from exc
    return tuple(errors)


def _required_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise HarnessError(f"committed harness turn has invalid {name}")
    return value


def _required_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise HarnessError(f"committed harness turn has invalid {name}")
    return value


def _required_positive_int(value: Any, name: str) -> int:
    result = _required_nonnegative_int(value, name)
    if result < 1:
        raise HarnessError(f"harness frame has invalid {name}")
    return result


def _required_digest(value: Any, name: str) -> str:
    result = _required_string(value, name)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise HarnessError(f"committed harness turn has invalid {name}")
    return result


def _nonnegative_int_mapping(value: Any, name: str) -> dict[str, int]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str)
        or not key
        or isinstance(item, bool)
        or not isinstance(item, int)
        or item < 0
        for key, item in value.items()
    ):
        raise HarnessError(f"committed harness turn has invalid {name}")
    return dict(value)


def _tool_budget(value: Any, tool_calls: dict[str, int]) -> dict[str, dict[str, int]]:
    if not isinstance(value, dict):
        raise HarnessError("committed harness turn has invalid toolBudget")
    result: dict[str, dict[str, int]] = {}
    for name, raw in value.items():
        if not isinstance(name, str) or not name or not isinstance(raw, dict):
            raise HarnessError("committed harness turn has invalid toolBudget")
        _assert_response_keys(raw, {"limit", "used", "remaining"})
        limit = _required_nonnegative_int(raw["limit"], f"toolBudget.{name}.limit")
        used = _required_nonnegative_int(raw["used"], f"toolBudget.{name}.used")
        remaining = _required_nonnegative_int(raw["remaining"], f"toolBudget.{name}.remaining")
        if used + remaining != limit or tool_calls.get(name, 0) != used:
            raise HarnessError("committed harness turn has inconsistent toolBudget")
        result[name] = {"limit": limit, "used": used, "remaining": remaining}
    return result


def _assert_response_keys(response: dict[str, Any], expected: set[str]) -> None:
    if set(response) != expected:
        raise HarnessError("harness sidecar returned unexpected response fields")


__all__ = ["HarnessClient", "HarnessError"]

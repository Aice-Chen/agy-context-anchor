#!/usr/bin/env python3
"""Context Anchor: Post-compaction active-branch dialogue recovery & field inspector for Antigravity."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time
from typing import Any, Iterator
import uuid

FORMAT_VERSION = "v1"
MAX_TOTAL_CHARS_DEFAULT = 180_000
MAX_SINGLE_STEP_UTF8_BYTES = 40_000
SINGLE_RECENT_MSG_CAP = 48_000
SINGLE_HEAD_MSG_CAP = 6_000
MIDDLE_USER_VERBATIM_CAP = 1_800
MIDDLE_ASSISTANT_BASE_CAP = 520
MIDDLE_ASSISTANT_ANAPHORA_CAP = 1_000
SHORT_USER_ANAPHORA_LEN = 240
PENDING_SAME_TURN_TTL_SECONDS = 90.0
FAST_TAIL_OVERLAP_BYTES = 4_096
SNAPSHOT_SYNC_RETRIES = 3
SNAPSHOT_SYNC_SLEEP_SECONDS = 0.06
DB_READ_RETRIES = 2
DB_READ_RETRY_SLEEP_SECONDS = 0.08
MIN_DIGEST_PREFIX_LEN = 6
INSPECT_DEFAULT_LIMIT = 12_000
INSPECT_MAX_LIMIT = 60_000
MAX_PARENT_LINEAGE_HOPS = 16

# Antigravity conversations/<id>.db Cortex step_type / source / trajectory_type constants (format=0)
_DB_STEP_FORMAT_PROTO = 0
_DB_STEP_TYPE_USER_INPUT = 14
_DB_STEP_TYPE_PLANNER_RESPONSE = 15
_DB_STEP_TYPE_CHECKPOINT = 23
_DB_STEP_TYPE_SYSTEM_MESSAGE = 101
_DB_SOURCE_MODEL = 2
_DB_SOURCE_USER_EXPLICIT = 4
_DB_TRAJECTORY_TYPE_MAIN = 4
_DB_TRAJECTORY_TYPE_SIDE_QUESTION = 22

_MARKER_LINE_RE = re.compile(
    r"^<!--\s*context-anchor:v1\s+ckpt=(\S+)\s+attempt=(\S+)(?:\s+part=(\d+)/(\d+))?\s*-->$"
)
_HOOK_INJECTED_HEADER_RE = re.compile(
    r"^The following system message was injected by a [A-Za-z0-9_-]+ hook:$"
)
_ISO_UTC_SEC_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?Z$")
_COMPACT_CMD_RE = re.compile(r"^/compact(?:\s|$)", re.IGNORECASE)
_USER_REQ_OPEN = "<USER_REQUEST>"
_USER_REQ_CLOSE = "</USER_REQUEST>"
_TRAILING_META_RE = re.compile(
    r"(?:\s*<(ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>.*?</\1>\s*)+\Z",
    re.DOTALL,
)
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})([^\n`]*)$")
_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,4})\s+(.+?)\s*$")
_LIST_LEAD_RE = re.compile(
    r"^[ \t]{0,4}(?:[-*+]|\d+[.)])\s+(?:\*\*[^*]+?\*\*|.+)"
)


@dataclass(frozen=True)
class RawStepRecord:
    line_no: int
    step_index: int
    step_type: str
    source: str
    created_at: str
    content: str
    has_tool_calls: bool
    record_digest: str
    origin: str = "transcript"


@dataclass(frozen=True)
class UnifiedHistoryView:
    records: list[RawStepRecord]
    has_history_gap: bool
    earliest_available_step: int
    inherited_steps_loaded: int
    is_transient_busy: bool = False
    trajectory_type: int | None = None


@dataclass(frozen=True)
class MarkerInfo:
    ckpt_id: str
    attempt_id: str
    part_idx: int = 1
    part_total: int = 1


@dataclass(frozen=True)
class LogFileSnapshot:
    path: Path
    records: list[RawStepRecord]
    active_stack: list[RawStepRecord]
    had_incomplete_tail: bool
    committed_len: int
    tail_digest: str


@dataclass(frozen=True)
class SynchronizedTranscriptSnapshot:
    compact_snap: LogFileSnapshot
    primary_snap: LogFileSnapshot
    is_synchronized: bool


@dataclass
class MessageItem:
    role: str  # "user" | "assistant"
    step_index: int
    line_no: int
    text: str
    record_digest: str
    has_tool_calls: bool = False


@dataclass
class DialogueTurn:
    turn_no: int
    user: MessageItem | None = None
    assistant_items: list[MessageItem] = field(default_factory=list)


def _reconfigure_stdio() -> None:
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="strict")
            except Exception:  # noqa: BLE001
                pass


def _resolve_state_dir() -> Path:
    override = os.environ.get("CONTEXT_ANCHOR_STATE_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    plugin_data = os.environ.get("PLUGIN_DATA", "").strip()
    if plugin_data:
        return Path(plugin_data).expanduser().resolve()
    return (Path.home() / ".gemini" / "config" / "plugin-data" / "context-anchor").resolve()


def _safe_conv_key(conversation_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", conversation_id.strip())
    digest = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()[:12]
    prefix = cleaned[:40] if cleaned else "conv"
    return f"{prefix}_{digest}"


@contextmanager
def _session_file_lock(lock_path: Path, timeout_sec: float = 2.5) -> Iterator[bool]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    acquired = False
    deadline = time.monotonic() + timeout_sec
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"\x00")
            fh.flush()
        while True:
            try:
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.025)
        yield acquired
    finally:
        if acquired:
            try:
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _load_json_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = path.read_bytes().decode("utf-8", errors="strict")
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _append_diag_log(state_dir: Path, message: str) -> None:
    try:
        log_dir = state_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "diagnostics.log"
        if log_file.is_file() and log_file.stat().st_size > 512_000:
            rotated = log_dir / "diagnostics.prev.log"
            os.replace(log_file, rotated)
        ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {message}\n")
    except Exception:  # noqa: BLE001
        pass


def clean_user_request_text(raw_content: str) -> str:
    """Extracts user text inside top-level <USER_REQUEST> wrappers without stripping user XML."""
    if not raw_content:
        return ""
    stripped_tail = _TRAILING_META_RE.sub("", raw_content).strip()
    if _USER_REQ_OPEN in stripped_tail and _USER_REQ_CLOSE in stripped_tail:
        parts: list[str] = []
        pos = 0
        while True:
            start = stripped_tail.find(_USER_REQ_OPEN, pos)
            if start < 0:
                break
            body_start = start + len(_USER_REQ_OPEN)
            end = stripped_tail.find(_USER_REQ_CLOSE, body_start)
            if end < 0:
                break
            chunk = stripped_tail[body_start:end].strip()
            if chunk:
                parts.append(chunk)
            pos = end + len(_USER_REQ_CLOSE)
        if parts:
            return "\n\n".join(parts)
    return stripped_tail


def normalize_known_conversation_ids(text: str, lineage_cids: set[str]) -> str:
    """Replaces ONLY confirmed conversation lineage IDs (current conversationId + known ancestor
    conversationIds from parent_references / conversation_parents) with a canonical placeholder.
    Never touches arbitrary business/resource UUIDs inside user or assistant prose."""
    if not text or not lineage_cids:
        return text
    cleaned_ids = sorted(
        {c.strip() for c in lineage_cids if c and c.strip()},
        key=len,
        reverse=True,
    )
    out = text
    for cid in cleaned_ids:
        if cid in out:
            out = out.replace(cid, "<CONVERSATION_ID>")
    return out


def _rewrite_ancestor_cids_to_current(
    text: str,
    ancestor_cids: set[str],
    current_cid: str,
) -> str:
    """Applies the exact directional parent->child conversationId substitution that Antigravity
    performs when exporting transcript*.jsonl for a forked conversation."""
    target = current_cid.strip()
    if not text or not target or not ancestor_cids:
        return text
    cleaned_ancestors = sorted(
        {c.strip() for c in ancestor_cids if c and c.strip() and c.strip() != target},
        key=len,
        reverse=True,
    )
    out = text
    for aid in cleaned_ancestors:
        if aid in out:
            out = out.replace(aid, target)
    return out


def is_compact_command_text(raw_or_clean_text: str) -> bool:
    """Returns True iff the user input represents a /compact slash command."""
    if not raw_or_clean_text:
        return False
    cleaned = clean_user_request_text(raw_or_clean_text).strip()
    return bool(_COMPACT_CMD_RE.match(cleaned))


def compute_record_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _normalize_ckpt_timestamp(created_at: str) -> str:
    m = _ISO_UTC_SEC_RE.match(created_at.strip())
    return f"{m.group(1)}Z" if m else created_at.strip()


def _extract_checkpoint_core_summary(content: str) -> str:
    if not content:
        return ""
    open_tag = "<summary>"
    close_tag = "</summary>"
    start = content.find(open_tag)
    if start >= 0:
        end = content.rfind(close_tag)
        if end > start:
            return content[start : end + len(close_tag)].strip()
    return content.strip()


def compute_checkpoint_id(
    rec: RawStepRecord,
    conversation_id: str = "",
    ancestor_cids: set[str] | None = None,
) -> str:
    norm_ts = _normalize_ckpt_timestamp(rec.created_at)
    lineage = ({conversation_id.strip()} if conversation_id.strip() else set()) | set(
        ancestor_cids or set()
    )
    core_summary = normalize_known_conversation_ids(
        _extract_checkpoint_core_summary(rec.content), lineage
    )
    content_hash = hashlib.sha256(core_summary.encode("utf-8")).hexdigest()[:16]
    return f"{rec.step_index}:{norm_ts}:{content_hash}"


def compute_checkpoint_step_ts_prefix(rec: RawStepRecord) -> str:
    norm_ts = _normalize_ckpt_timestamp(rec.created_at)
    return f"{rec.step_index}:{norm_ts}:"


def compute_checkpoint_id_aliases(
    rec: RawStepRecord,
    conversation_id: str = "",
    ancestor_cids: set[str] | None = None,
) -> set[str]:
    norm_ts = _normalize_ckpt_timestamp(rec.created_at)
    lineage = ({conversation_id.strip()} if conversation_id.strip() else set()) | set(
        ancestor_cids or set()
    )
    canonical = compute_checkpoint_id(
        rec, conversation_id=conversation_id, ancestor_cids=ancestor_cids
    )
    unscoped_canonical = compute_checkpoint_id(rec)
    raw_summary_hash = hashlib.sha256(
        _extract_checkpoint_core_summary(rec.content).encode("utf-8")
    ).hexdigest()[:16]
    raw_full_hash = hashlib.sha256(rec.content.encode("utf-8")).hexdigest()[:16]
    norm_full_hash = hashlib.sha256(
        normalize_known_conversation_ids(rec.content, lineage).encode("utf-8")
    ).hexdigest()[:16]
    return {
        canonical,
        unscoped_canonical,
        f"{rec.step_index}:{norm_ts}:{raw_summary_hash}",
        f"{rec.step_index}:{rec.created_at}:{raw_full_hash}",
        f"{rec.step_index}:{norm_ts}:{raw_full_hash}",
        f"{rec.step_index}:{norm_ts}:{norm_full_hash}",
    }


def extract_marker_info(system_msg_content: str) -> MarkerInfo | None:
    if not system_msg_content:
        return None
    lines = [ln.strip() for ln in system_msg_content.splitlines()]
    idx = 0
    while idx < len(lines) and not lines[idx]:
        idx += 1
    if idx >= len(lines):
        return None

    # Unwrap Antigravity host SYSTEM_MESSAGE outer envelope if present
    if lines[idx].startswith("The following is a <SYSTEM_MESSAGE>"):
        idx += 1
        while idx < len(lines) and lines[idx] != "<SYSTEM_MESSAGE>":
            idx += 1
        if idx < len(lines) and lines[idx] == "<SYSTEM_MESSAGE>":
            idx += 1
    elif lines[idx] == "<SYSTEM_MESSAGE>":
        idx += 1

    while idx < len(lines) and not lines[idx]:
        idx += 1
    if idx >= len(lines):
        return None

    # Unwrap Antigravity hook injection attribution line if present
    if _HOOK_INJECTED_HEADER_RE.match(lines[idx]):
        idx += 1
        while idx < len(lines) and not lines[idx]:
            idx += 1
        if idx >= len(lines):
            return None

    m = _MARKER_LINE_RE.match(lines[idx])
    if not m:
        return None
    ckpt_id = m.group(1)
    attempt_id = m.group(2)
    if m.group(3) is not None and m.group(4) is not None:
        part_idx = int(m.group(3))
        part_total = int(m.group(4))
        if part_total < 1 or part_idx < 1 or part_idx > part_total:
            return None
        return MarkerInfo(
            ckpt_id=ckpt_id,
            attempt_id=attempt_id,
            part_idx=part_idx,
            part_total=part_total,
        )
    return MarkerInfo(ckpt_id=ckpt_id, attempt_id=attempt_id, part_idx=1, part_total=1)


def extract_marker_ckpt_id(system_msg_content: str) -> str | None:
    info = extract_marker_info(system_msg_content)
    return info.ckpt_id if info is not None else None


def is_checkpoint_recovery_delivered(
    post_ckpt_records: list[RawStepRecord],
    ckpt_aliases: set[str],
    ckpt_step_ts_prefix: str = "",
) -> bool:
    """Returns True iff post_ckpt_records (already reconstructed onto the current active branch
    strictly after ckpt_rec) contains a complete set of chunks {1..part_total} for at least one
    attempt_id matching ckpt_aliases or sharing ckpt_step_ts_prefix (backward compatibility across
    /fork when legacy markers hashed parent Conversation IDs inside CHECKPOINT text)."""
    by_attempt: dict[tuple[str, str], tuple[int, set[int]]] = {}
    inconsistent: set[tuple[str, str]] = set()
    for rec in post_ckpt_records:
        if rec.step_type != "SYSTEM_MESSAGE":
            continue
        info = extract_marker_info(rec.content)
        if info is None:
            continue
        matches_ckpt = info.ckpt_id in ckpt_aliases or (
            bool(ckpt_step_ts_prefix) and info.ckpt_id.startswith(ckpt_step_ts_prefix)
        )
        if not matches_ckpt:
            continue
        key = (info.ckpt_id, info.attempt_id)
        if key in inconsistent:
            continue
        if key not in by_attempt:
            by_attempt[key] = (info.part_total, {info.part_idx})
        else:
            expected_total, seen = by_attempt[key]
            if expected_total != info.part_total:
                inconsistent.add(key)
                by_attempt.pop(key, None)
                continue
            seen.add(info.part_idx)

    return any(
        expected_total >= 1 and len(seen) == expected_total
        for expected_total, seen in by_attempt.values()
    )


def read_log_file_snapshot(jsonl_path: Path) -> LogFileSnapshot:
    """Reads a single atomic byte buffer from jsonl_path, parses complete newline-terminated
    UTF-8 JSON records, builds the active branch stack, and computes the tail digest strictly
    from the inspected byte prefix (never re-reading the file)."""
    raw_bytes = jsonl_path.read_bytes()
    if not raw_bytes:
        return LogFileSnapshot(
            path=jsonl_path,
            records=[],
            active_stack=[],
            had_incomplete_tail=False,
            committed_len=0,
            tail_digest="",
        )

    last_nl = raw_bytes.rfind(b"\n")
    had_incomplete_tail = last_nl != len(raw_bytes) - 1
    complete_bytes = raw_bytes[: last_nl + 1] if last_nl >= 0 else b""
    complete_len = len(complete_bytes)
    if not complete_bytes:
        return LogFileSnapshot(
            path=jsonl_path,
            records=[],
            active_stack=[],
            had_incomplete_tail=True,
            committed_len=0,
            tail_digest="",
        )

    overlap_start = max(0, complete_len - FAST_TAIL_OVERLAP_BYTES)
    tail_digest = hashlib.sha256(complete_bytes[overlap_start:complete_len]).hexdigest()[:16]

    records: list[RawStepRecord] = []
    for line_no, raw_line in enumerate(complete_bytes.splitlines(), start=1):
        trimmed = raw_line.strip()
        if not trimmed:
            continue
        line_str = trimmed.decode("utf-8", errors="strict")
        obj = json.loads(line_str)
        if not isinstance(obj, dict):
            continue
        step_idx = obj.get("step_index")
        if not isinstance(step_idx, int):
            continue
        step_type = str(obj.get("type") or "")
        source = str(obj.get("source") or "")
        created_at = str(obj.get("created_at") or "")
        if step_type == "PLANNER_RESPONSE":
            raw_text = str(obj.get("content") or obj.get("response") or "")
        else:
            raw_text = str(obj.get("content") or "")
        tool_calls = obj.get("tool_calls")
        has_tools = isinstance(tool_calls, list) and len(tool_calls) > 0
        normalized_text = (
            clean_user_request_text(raw_text)
            if step_type == "USER_INPUT" and source == "USER_EXPLICIT"
            else raw_text.strip()
        )
        records.append(
            RawStepRecord(
                line_no=line_no,
                step_index=step_idx,
                step_type=step_type,
                source=source,
                created_at=created_at,
                content=raw_text if step_type == "CHECKPOINT" else normalized_text,
                has_tool_calls=has_tools,
                record_digest=compute_record_digest(
                    raw_text if step_type == "CHECKPOINT" else normalized_text
                ),
            )
        )

    active_stack = reconstruct_persisted_branch(records)
    return LogFileSnapshot(
        path=jsonl_path,
        records=records,
        active_stack=active_stack,
        had_incomplete_tail=had_incomplete_tail,
        committed_len=complete_len,
        tail_digest=tail_digest,
    )


def read_complete_jsonl_records(
    jsonl_path: Path,
) -> tuple[list[RawStepRecord], bool, int]:
    snap = read_log_file_snapshot(jsonl_path)
    return snap.records, snap.had_incomplete_tail, snap.committed_len


def _branches_structurally_equal(
    stack_a: list[RawStepRecord],
    stack_b: list[RawStepRecord],
) -> bool:
    if len(stack_a) != len(stack_b):
        return False
    for ra, rb in zip(stack_a, stack_b):
        if (
            ra.step_index != rb.step_index
            or ra.step_type != rb.step_type
            or ra.source != rb.source
            or ra.created_at != rb.created_at
        ):
            return False
    return True


def load_synchronized_transcript_snapshot(
    entry_log_path: Path,
    retries: int = SNAPSHOT_SYNC_RETRIES,
    retry_sleep_sec: float = SNAPSHOT_SYNC_SLEEP_SECONDS,
) -> SynchronizedTranscriptSnapshot:
    """Loads a mutually synchronized snapshot across sibling transcript.jsonl and transcript_full.jsonl.
    Ensures both active branch topologies (including rollbacks and checkpoints) match before returning
    is_synchronized=True."""
    resolved = entry_log_path.expanduser().resolve()
    if resolved.name == "transcript_full.jsonl":
        full_path = resolved
        sibling_compact = resolved.with_name("transcript.jsonl")
        compact_path = sibling_compact if sibling_compact.is_file() else full_path
    else:
        compact_path = resolved
        sibling_full = resolved.with_name("transcript_full.jsonl")
        full_path = sibling_full if sibling_full.is_file() else compact_path

    if compact_path == full_path:
        single = read_log_file_snapshot(compact_path)
        return SynchronizedTranscriptSnapshot(
            compact_snap=single,
            primary_snap=single,
            is_synchronized=not single.had_incomplete_tail,
        )

    last_compact: LogFileSnapshot | None = None
    last_full: LogFileSnapshot | None = None
    max_attempts = max(1, retries)

    for attempt in range(max_attempts):
        c_snap = read_log_file_snapshot(compact_path)
        f_snap = read_log_file_snapshot(full_path)
        last_compact, last_full = c_snap, f_snap

        if (
            not c_snap.had_incomplete_tail
            and not f_snap.had_incomplete_tail
            and _branches_structurally_equal(c_snap.active_stack, f_snap.active_stack)
        ):
            return SynchronizedTranscriptSnapshot(
                compact_snap=c_snap,
                primary_snap=f_snap,
                is_synchronized=True,
            )

        if attempt + 1 < max_attempts and retry_sleep_sec > 0:
            time.sleep(retry_sleep_sec)

    assert last_compact is not None and last_full is not None
    return SynchronizedTranscriptSnapshot(
        compact_snap=last_compact,
        primary_snap=last_full,
        is_synchronized=False,
    )


def reconstruct_persisted_branch(records: list[RawStepRecord]) -> list[RawStepRecord]:
    """Rebuilds the active branch from an append-only JSONL transcript where a step_index <= previous
    replaces all suffix records with step_index >= s."""
    stack: list[RawStepRecord] = []
    for rec in records:
        while stack and stack[-1].step_index >= rec.step_index:
            stack.pop()
        stack.append(rec)
    return stack


def apply_unflushed_turn_start_boundary(
    persisted_stack: list[RawStepRecord],
    invocation_num: int | None,
    initial_num_steps: int | None,
    last_user_input: str = "",
) -> list[RawStepRecord]:
    """Applies initialNumSteps ONLY at turn start (invocationNum == 0) when the persisted tail
    contains records from a reverted branch whose replacement USER_INPUT has not yet flushed to disk."""
    if (
        invocation_num != 0
        or initial_num_steps is None
        or initial_num_steps < 0
        or not persisted_stack
    ):
        return list(persisted_stack)

    cleaned_last_input = clean_user_request_text(last_user_input).strip() if last_user_input else ""
    pivot_step = initial_num_steps - 1

    # Detect re-edited prompt at pivot_step before new USER_INPUT flushes to disk
    pivot_prompt_rewritten = False
    pivot_was_compact_cmd = False
    if pivot_step >= 0:
        for r in persisted_stack:
            if r.step_index == pivot_step and r.step_type == "USER_INPUT" and r.source == "USER_EXPLICIT":
                if is_compact_command_text(r.content):
                    pivot_was_compact_cmd = True
                if cleaned_last_input and r.content.strip() != cleaned_last_input:
                    pivot_prompt_rewritten = True
                break

    if persisted_stack[-1].step_index < initial_num_steps:
        if pivot_prompt_rewritten:
            return [r for r in persisted_stack if r.step_index < pivot_step]
        return list(persisted_stack)

    tail_beyond = [r for r in persisted_stack if r.step_index >= initial_num_steps]
    has_reverted_turn_artifacts = (
        any(
            r.step_type in {"PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE"}
            for r in tail_beyond
        )
        or (
            any(r.step_type == "CHECKPOINT" for r in tail_beyond)
            and (len(tail_beyond) > 1 or pivot_was_compact_cmd or pivot_prompt_rewritten)
        )
    )
    if not has_reverted_turn_artifacts:
        return list(persisted_stack)

    cutoff = pivot_step if pivot_prompt_rewritten else initial_num_steps
    return [r for r in persisted_stack if r.step_index < cutoff]


def is_active_compact_command_turn(
    active_view: list[RawStepRecord],
    last_user_input: str,
    invocation_num: int | None,
    initial_num_steps: int | None,
) -> bool:
    """Returns True when the current PreInvocation belongs to an in-flight /compact slash command
    whose new CHECKPOINT has not yet been generated. Antigravity runs PreInvocation BEFORE executing
    the /compact summarization step, so injecting historical recovery here would inject before compaction."""
    if (
        active_view
        and active_view[-1].step_type == "USER_INPUT"
        and active_view[-1].source == "USER_EXPLICIT"
        and is_compact_command_text(active_view[-1].content)
    ):
        return True

    if (invocation_num is None or invocation_num == 0) and is_compact_command_text(last_user_input):
        if initial_num_steps is None:
            return not active_view or active_view[-1].step_type != "CHECKPOINT"
        if not active_view or active_view[-1].step_index < initial_num_steps - 1:
            return True

    return False


def fast_path_needs_full_check(
    compact_transcript_path: Path,
    state: dict[str, Any],
    invocation_num: int | None,
    initial_num_steps: int | None,
) -> tuple[bool, dict[str, Any]]:
    """Checks only newly appended bytes of transcript.jsonl on routine invocations.
    Returns (needs_full_check, updated_fast_tail_dict)."""
    fast_tail = dict(state.get("fastTail") or {})
    if fast_tail.get("hasUnrecoveredCandidate"):
        return True, fast_tail

    if state.get("pendingDelivery"):
        return True, fast_tail

    try:
        file_size = compact_transcript_path.stat().st_size
    except OSError:
        return False, fast_tail

    prev_size = int(fast_tail.get("compactFileSize", 0) or 0)
    prev_digest = str(fast_tail.get("compactTailDigest") or "")
    last_max_step = int(fast_tail.get("lastSeenMaxStep", -1))

    if (
        invocation_num == 0
        and isinstance(initial_num_steps, int)
        and last_max_step >= 0
        and initial_num_steps <= last_max_step
    ):
        return True, fast_tail

    if file_size < prev_size or prev_size == 0:
        return True, fast_tail

    overlap_bytes = b""
    try:
        with open(compact_transcript_path, "rb") as f:
            if prev_size > 0:
                overlap_start = max(0, prev_size - FAST_TAIL_OVERLAP_BYTES)
                f.seek(overlap_start)
                overlap_bytes = f.read(prev_size - overlap_start)
                if len(overlap_bytes) != (prev_size - overlap_start):
                    return True, fast_tail
                cur_digest = hashlib.sha256(overlap_bytes).hexdigest()[:16]
                if prev_digest and cur_digest != prev_digest:
                    return True, fast_tail

            if file_size == prev_size:
                return False, fast_tail

            f.seek(prev_size)
            delta = f.read(file_size - prev_size)
    except OSError:
        return True, fast_tail

    last_nl = delta.rfind(b"\n")
    if last_nl < 0:
        return False, fast_tail

    complete_delta = delta[: last_nl + 1]
    new_committed_size = prev_size + len(complete_delta)

    cur_max = last_max_step
    for raw_line in complete_delta.splitlines():
        trimmed = raw_line.strip()
        if not trimmed:
            continue
        try:
            obj = json.loads(trimmed.decode("utf-8", errors="strict"))
        except Exception:  # noqa: BLE001
            return True, fast_tail
        if not isinstance(obj, dict):
            continue
        if obj.get("type") == "CHECKPOINT":
            fast_tail["hasUnrecoveredCandidate"] = True
            return True, fast_tail
        s = obj.get("step_index")
        if isinstance(s, int):
            if cur_max >= 0 and s <= cur_max:
                return True, fast_tail
            cur_max = s

    # Compute new overlap digest strictly from already-inspected bytes in memory (no second file read!)
    combined_tail = (overlap_bytes + complete_delta)[-FAST_TAIL_OVERLAP_BYTES:]
    new_digest = hashlib.sha256(combined_tail).hexdigest()[:16]

    return False, {
        "compactFileSize": new_committed_size,
        "compactTailDigest": new_digest,
        "lastSeenMaxStep": cur_max,
        "hasUnrecoveredCandidate": False,
    }


def _fast_tail_from_snapshot(
    compact_snap: LogFileSnapshot,
    has_unrecovered: bool,
) -> dict[str, Any]:
    max_step = compact_snap.active_stack[-1].step_index if compact_snap.active_stack else -1
    return {
        "compactFileSize": compact_snap.committed_len,
        "compactTailDigest": compact_snap.tail_digest,
        "lastSeenMaxStep": max_step,
        "hasUnrecoveredCandidate": has_unrecovered,
    }


def _derive_app_data_dir(transcript_path: Path) -> Path | None:
    # Expected: <app_data_dir>/brain/<conversationId>/.system_generated/logs/transcript.jsonl
    parts = transcript_path.resolve().parts
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "brain" and idx >= 1:
            return Path(*parts[:idx])
    return None


def _sqlite_readonly_uri(db_path: Path) -> str:
    return f"{db_path.resolve().as_uri()}?mode=ro"


def _parse_protobuf_fields(buf: bytes) -> list[tuple[int, int, int | bytes]] | None:
    """Bounded wire-format parser for top-level / nested Protobuf messages (returns None on malformed input)."""
    i = 0
    n = len(buf)
    fields: list[tuple[int, int, int | bytes]] = []
    while i < n:
        tag = 0
        shift = 0
        while True:
            if i >= n or shift > 35:
                return None
            b = buf[i]
            i += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        field_no = tag >> 3
        wire_type = tag & 0x7
        if field_no <= 0:
            return None
        if wire_type == 0:  # varint
            val = 0
            shift = 0
            while True:
                if i >= n or shift > 70:
                    return None
                b = buf[i]
                i += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            fields.append((field_no, 0, val))
        elif wire_type == 2:  # length-delimited
            ln = 0
            shift = 0
            while True:
                if i >= n or shift > 35:
                    return None
                b = buf[i]
                i += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            if ln < 0 or i + ln > n:
                return None
            fields.append((field_no, 2, buf[i : i + ln]))
            i += ln
        elif wire_type == 1:  # 64-bit
            if i + 8 > n:
                return None
            fields.append((field_no, 1, buf[i : i + 8]))
            i += 8
        elif wire_type == 5:  # 32-bit
            if i + 4 > n:
                return None
            fields.append((field_no, 5, buf[i : i + 4]))
            i += 4
        else:
            return None
    return fields


def _extract_db_meta_src_and_timestamp(
    meta_fields: list[tuple[int, int, int | bytes]],
) -> tuple[int, str]:
    src_enum = 0
    created_iso = ""
    for fno, wt, val in meta_fields:
        if fno == 3 and wt == 0 and isinstance(val, int):
            src_enum = val
        elif fno == 1 and wt == 2 and isinstance(val, bytes):
            ts_sub = _parse_protobuf_fields(val)
            if ts_sub:
                sec = next(
                    (tv for tf, tw, tv in ts_sub if tf == 1 and tw == 0 and isinstance(tv, int)),
                    0,
                )
                if sec > 0:
                    created_iso = datetime.fromtimestamp(sec, tz=timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
    return src_enum, created_iso


def _decode_db_dialogue_step(
    idx: int,
    step_type: int,
    step_format: int,
    meta_blob: bytes | None,
    payload_blob: bytes | None,
) -> RawStepRecord | None:
    """Decodes USER_INPUT (14) or PLANNER_RESPONSE (15) from conversations/<id>.db steps table.
    Raises ValueError on structural mismatch so caller can abort inherited expansion safely."""
    if step_format != _DB_STEP_FORMAT_PROTO:
        raise ValueError(f"Unsupported step_format={step_format} at idx={idx}")
    if step_type not in (_DB_STEP_TYPE_USER_INPUT, _DB_STEP_TYPE_PLANNER_RESPONSE):
        return None

    meta_fields = _parse_protobuf_fields(meta_blob or b"")
    pay_fields = _parse_protobuf_fields(payload_blob or b"")
    if meta_fields is None or pay_fields is None:
        raise ValueError(f"Malformed protobuf blob at idx={idx}")

    src_enum, created_iso = _extract_db_meta_src_and_timestamp(meta_fields)

    if step_type == _DB_STEP_TYPE_USER_INPUT:
        if src_enum != _DB_SOURCE_USER_EXPLICIT:
            return None
        user_msg_bytes: bytes | None = None
        for fno, wt, val in pay_fields:
            if fno == 19 and wt == 2 and isinstance(val, bytes):
                u_sub = _parse_protobuf_fields(val)
                if u_sub is None:
                    raise ValueError(f"Malformed UserInput submessage at idx={idx}")
                user_msg_bytes = next(
                    (sv for sf, sw, sv in u_sub if sf == 2 and sw == 2 and isinstance(sv, bytes)),
                    b"",
                )
                break
        if user_msg_bytes is None:
            raise ValueError(f"Missing UserInput field 19 at idx={idx}")
        cleaned = clean_user_request_text(user_msg_bytes.decode("utf-8", errors="strict"))
        return RawStepRecord(
            line_no=0,
            step_index=idx,
            step_type="USER_INPUT",
            source="USER_EXPLICIT",
            created_at=created_iso,
            content=cleaned,
            has_tool_calls=False,
            record_digest=compute_record_digest(cleaned),
            origin="inherited_db",
        )

    # _DB_STEP_TYPE_PLANNER_RESPONSE (15)
    if src_enum not in (0, _DB_SOURCE_MODEL):
        return None
    planner_sub_bytes: bytes | None = None
    for fno, wt, val in pay_fields:
        if fno == 20 and wt == 2 and isinstance(val, bytes):
            planner_sub_bytes = val
            break
    if planner_sub_bytes is None:
        raise ValueError(f"Missing PlannerResponse field 20 at idx={idx}")

    p_sub = _parse_protobuf_fields(planner_sub_bytes)
    if p_sub is None:
        raise ValueError(f"Malformed PlannerResponse submessage at idx={idx}")

    has_tools = any(sf == 7 and sw == 2 for sf, sw, _ in p_sub)
    resp_1 = next(
        (sv for sf, sw, sv in p_sub if sf == 1 and sw == 2 and isinstance(sv, bytes)),
        None,
    )
    resp_8 = next(
        (sv for sf, sw, sv in p_sub if sf == 8 and sw == 2 and isinstance(sv, bytes)),
        None,
    )
    chosen = resp_8 if resp_8 else resp_1
    text = chosen.decode("utf-8", errors="strict").strip() if chosen else ""
    return RawStepRecord(
        line_no=0,
        step_index=idx,
        step_type="PLANNER_RESPONSE",
        source="MODEL",
        created_at=created_iso,
        content=text,
        has_tool_calls=has_tools,
        record_digest=compute_record_digest(text),
        origin="inherited_db",
    )


def _decode_db_control_step(
    idx: int,
    step_type: int,
    step_format: int,
    meta_blob: bytes | None,
    payload_blob: bytes | None,
) -> RawStepRecord | None:
    """Decodes inherited CHECKPOINT (23) and context-anchor SYSTEM_MESSAGE (101) records from
    conversations/<id>.db so compactions occurring right at a /fork, /btw, or /btw-promotion
    boundary are neither missed nor duplicated."""
    if step_format != _DB_STEP_FORMAT_PROTO:
        return None
    if step_type not in (_DB_STEP_TYPE_CHECKPOINT, _DB_STEP_TYPE_SYSTEM_MESSAGE):
        return None

    meta_fields = _parse_protobuf_fields(meta_blob or b"")
    pay_fields = _parse_protobuf_fields(payload_blob or b"")
    if meta_fields is None or pay_fields is None:
        return None

    _, created_iso = _extract_db_meta_src_and_timestamp(meta_fields)

    if step_type == _DB_STEP_TYPE_CHECKPOINT:
        for fno, wt, val in pay_fields:
            if fno == 30 and wt == 2 and isinstance(val, bytes):
                ckpt_sub = _parse_protobuf_fields(val)
                if not ckpt_sub:
                    return None
                sum_bytes = next(
                    (sv for sf, sw, sv in ckpt_sub if sf == 5 and sw == 2 and isinstance(sv, bytes)),
                    None,
                )
                if not sum_bytes:
                    return None
                summary_txt = sum_bytes.decode("utf-8", errors="strict")
                if not summary_txt.strip():
                    return None
                return RawStepRecord(
                    line_no=0,
                    step_index=idx,
                    step_type="CHECKPOINT",
                    source="SYSTEM",
                    created_at=created_iso,
                    content=summary_txt,
                    has_tool_calls=False,
                    record_digest=compute_record_digest(summary_txt),
                    origin="inherited_db",
                )
        return None

    # _DB_STEP_TYPE_SYSTEM_MESSAGE (101): only retain if it carries a context-anchor marker
    for fno, wt, val in pay_fields:
        if fno == 114 and wt == 2 and isinstance(val, bytes):
            sys_sub = _parse_protobuf_fields(val)
            if not sys_sub:
                return None
            msg_bytes = next(
                (sv for sf, sw, sv in sys_sub if sf == 1 and sw == 2 and isinstance(sv, bytes)),
                None,
            )
            if not msg_bytes:
                return None
            msg_txt = msg_bytes.decode("utf-8", errors="strict").strip()
            if extract_marker_info(msg_txt) is None:
                return None
            return RawStepRecord(
                line_no=0,
                step_index=idx,
                step_type="SYSTEM_MESSAGE",
                source="SYSTEM_SDK",
                created_at=created_iso,
                content=msg_txt,
                has_tool_calls=False,
                record_digest=compute_record_digest(msg_txt),
                origin="inherited_db",
            )
    return None


def _extract_ancestor_cids_from_conv_cursor(
    cur: sqlite3.Cursor,
    current_cid: str = "",
) -> set[str]:
    """Extracts confirmed ancestor conversation IDs from conversations/<id>.db parent_references
    (Protobuf field 6 holds parent cascade/conversation ID)."""
    ancestors: set[str] = set()
    has_pr = cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='parent_references'"
    ).fetchone()
    if not has_pr:
        return ancestors
    for (blob,) in cur.execute("SELECT data FROM parent_references").fetchall():
        if not isinstance(blob, (bytes, bytearray)):
            continue
        pfields = _parse_protobuf_fields(bytes(blob))
        if not pfields:
            continue
        for fno, wt, val in pfields:
            if fno == 6 and wt == 2 and isinstance(val, bytes):
                try:
                    cid_txt = val.decode("utf-8", errors="strict").strip()
                except UnicodeDecodeError:
                    continue
                if cid_txt and cid_txt != current_cid:
                    ancestors.add(cid_txt)
    return ancestors


def _query_summary_db_ancestor_cids(
    app_data_dir: Path | None,
    conversation_id: str,
) -> set[str]:
    """Walks conversation_parents in conversation_summaries.db up to MAX_PARENT_LINEAGE_HOPS."""
    ancestors: set[str] = set()
    if app_data_dir is None or not conversation_id:
        return ancestors
    sum_db = app_data_dir / "conversation_summaries.db"
    if not sum_db.is_file():
        return ancestors
    try:
        conn = sqlite3.connect(_sqlite_readonly_uri(sum_db), uri=True, timeout=0.35)
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversation_parents'"
            ).fetchone()
            if not has_tbl:
                return ancestors
            cur_cid = conversation_id
            visited = {cur_cid}
            for _ in range(MAX_PARENT_LINEAGE_HOPS):
                row = conn.execute(
                    "SELECT parent_id FROM conversation_parents WHERE conversation_id = ?",
                    (cur_cid,),
                ).fetchone()
                if not row or not row[0]:
                    break
                p_cid = str(row[0]).strip()
                if not p_cid or p_cid in visited:
                    break
                visited.add(p_cid)
                ancestors.add(p_cid)
                cur_cid = p_cid
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        pass
    return ancestors


def resolve_known_ancestor_cids(
    conversation_id: str,
    transcript_path: Path,
    conv_db_override: Path | None = None,
) -> set[str]:
    """Returns confirmed ancestor conversation IDs for conversation_id from local SQLite metadata."""
    app_data_dir = _derive_app_data_dir(transcript_path)
    ancestors = _query_summary_db_ancestor_cids(app_data_dir, conversation_id)
    db_path = conv_db_override
    if db_path is None and app_data_dir is not None and conversation_id:
        cand = app_data_dir / "conversations" / f"{conversation_id}.db"
        if cand.is_file():
            db_path = cand
    if db_path is not None and db_path.is_file():
        try:
            conn = sqlite3.connect(_sqlite_readonly_uri(db_path), uri=True, timeout=0.35)
            try:
                ancestors |= _extract_ancestor_cids_from_conv_cursor(
                    conn.cursor(), current_cid=conversation_id
                )
            finally:
                conn.close()
        except Exception:  # noqa: BLE001
            pass
    return ancestors


def resolve_unified_active_history(
    conversation_id: str,
    transcript_path: Path,
    target_local_slice: list[RawStepRecord],
    full_local_active_stack: list[RawStepRecord] | None = None,
    conv_db_override: Path | None = None,
    local_all_records: list[RawStepRecord] | None = None,
    include_inherited_control_steps: bool = False,
) -> UnifiedHistoryView:
    """Combines inherited pre-fork / pre-btw / pre-promotion steps from the conversation's own
    SQLite snapshot (<app_data_dir>/conversations/<conversationId>.db) with target_local_slice.
    Self-verifies protobuf schema compatibility against overlapping local steps before accepting
    inherited records; distinguishes transient SQLite lock contention or rollback flush lag
    (is_transient_busy=True) from missing/incompatible files (has_history_gap=True)."""
    ref_stack = (
        full_local_active_stack
        if full_local_active_stack is not None
        else target_local_slice
    )
    if not ref_stack:
        return UnifiedHistoryView(
            records=list(target_local_slice),
            has_history_gap=False,
            earliest_available_step=0,
            inherited_steps_loaded=0,
        )

    local_first_step = ref_stack[0].step_index
    if local_first_step <= 0:
        return UnifiedHistoryView(
            records=list(target_local_slice),
            has_history_gap=False,
            earliest_available_step=0,
            inherited_steps_loaded=0,
        )

    app_data_dir = _derive_app_data_dir(transcript_path)
    db_path = conv_db_override
    if db_path is None:
        if app_data_dir is not None:
            cand = app_data_dir / "conversations" / f"{conversation_id}.db"
            if cand.is_file():
                db_path = cand

    if db_path is None or not db_path.is_file():
        return UnifiedHistoryView(
            records=list(target_local_slice),
            has_history_gap=True,
            earliest_available_step=local_first_step,
            inherited_steps_loaded=0,
        )

    summary_ancestors = _query_summary_db_ancestor_cids(app_data_dir, conversation_id)

    prior_texts_by_step: dict[int, set[str]] = {}
    step_occurrences: dict[int, int] = {}
    if local_all_records:
        for r in local_all_records:
            step_occurrences[r.step_index] = step_occurrences.get(r.step_index, 0) + 1
            if r.step_type in {"USER_INPUT", "PLANNER_RESPONSE"} and r.content:
                prior_texts_by_step.setdefault(r.step_index, set()).add(r.content)

    dialogue_local = [
        r
        for r in ref_stack
        if r.step_type in {"USER_INPUT", "PLANNER_RESPONSE"} and bool(r.content)
    ]
    # Prefer steps that were not rewritten by a local rollback for schema verification
    stable_ov = [r for r in dialogue_local if step_occurrences.get(r.step_index, 1) == 1]
    rewritten_ov = [r for r in dialogue_local if step_occurrences.get(r.step_index, 1) > 1]
    overlap_candidates = (stable_ov + rewritten_ov)[:4]

    saw_busy_lock = False
    for attempt in range(DB_READ_RETRIES + 1):
        stale_rollback_lag = False
        try:
            uri = _sqlite_readonly_uri(db_path)
            conn = sqlite3.connect(uri, uri=True, timeout=0.45, isolation_level=None)
            try:
                cur = conn.cursor()
                # Pin a single consistent repeatable-read SQLite snapshot across metadata, MIN(idx),
                # overlap self-verification, and inherited-step queries.
                cur.execute("BEGIN")
                traj_type: int | None = None
                has_tm = cur.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trajectory_meta'"
                ).fetchone()
                if has_tm:
                    tm_row = cur.execute(
                        "SELECT trajectory_type FROM trajectory_meta LIMIT 1"
                    ).fetchone()
                    if tm_row and tm_row[0] is not None:
                        traj_type = int(tm_row[0])

                min_row = cur.execute("SELECT MIN(idx) FROM steps").fetchone()
                min_db_idx = int(min_row[0]) if (min_row and min_row[0] is not None) else None
                if min_db_idx is None or min_db_idx >= local_first_step:
                    return UnifiedHistoryView(
                        records=list(target_local_slice),
                        has_history_gap=True,
                        earliest_available_step=local_first_step,
                        inherited_steps_loaded=0,
                        trajectory_type=traj_type,
                    )

                ancestor_cids = summary_ancestors | _extract_ancestor_cids_from_conv_cursor(
                    cur, current_cid=conversation_id
                )

                # Schema & version self-verification against any overlapping local steps already persisted in db
                for ov_rec in overlap_candidates:
                    row = cur.execute(
                        "SELECT step_type, step_format, metadata, step_payload FROM steps WHERE idx = ?",
                        (ov_rec.step_index,),
                    ).fetchone()
                    if row is None:
                        continue
                    decoded_ov = _decode_db_dialogue_step(
                        ov_rec.step_index, int(row[0]), int(row[1]), row[2], row[3]
                    )
                    if decoded_ov is None or decoded_ov.step_type != ov_rec.step_type:
                        raise ValueError(
                            f"Overlap verification failed at step={ov_rec.step_index}"
                        )
                    rewritten_db_text = _rewrite_ancestor_cids_to_current(
                        decoded_ov.content, ancestor_cids, conversation_id
                    )
                    if decoded_ov.content != ov_rec.content and rewritten_db_text != ov_rec.content:
                        # Distinguish genuine corruption/tampering from transient rollback flush lag
                        known_prior = prior_texts_by_step.get(ov_rec.step_index, set())
                        if step_occurrences.get(ov_rec.step_index, 1) > 1 and (
                            decoded_ov.content in known_prior
                            or rewritten_db_text in known_prior
                        ):
                            stale_rollback_lag = True
                            break
                        raise ValueError(
                            f"Overlap verification failed at step={ov_rec.step_index}"
                        )

                if stale_rollback_lag:
                    saw_busy_lock = True
                    if attempt < DB_READ_RETRIES:
                        time.sleep(DB_READ_RETRY_SLEEP_SECONDS)
                        continue
                    break

                if include_inherited_control_steps:
                    inh_rows = cur.execute(
                        "SELECT idx, step_type, step_format, metadata, step_payload "
                        "FROM steps WHERE idx < ? AND step_type IN (?, ?, ?, ?) ORDER BY idx ASC",
                        (
                            local_first_step,
                            _DB_STEP_TYPE_USER_INPUT,
                            _DB_STEP_TYPE_PLANNER_RESPONSE,
                            _DB_STEP_TYPE_CHECKPOINT,
                            _DB_STEP_TYPE_SYSTEM_MESSAGE,
                        ),
                    ).fetchall()
                else:
                    inh_rows = cur.execute(
                        "SELECT idx, step_type, step_format, metadata, step_payload "
                        "FROM steps WHERE idx < ? AND step_type IN (?, ?) ORDER BY idx ASC",
                        (
                            local_first_step,
                            _DB_STEP_TYPE_USER_INPUT,
                            _DB_STEP_TYPE_PLANNER_RESPONSE,
                        ),
                    ).fetchall()

                inherited_records: list[RawStepRecord] = []
                inherited_dialogue_count = 0
                prev_idx = -1
                for r_idx, r_type, r_fmt, r_meta, r_pay in inh_rows:
                    step_i = int(r_idx)
                    step_t = int(r_type)
                    if step_i <= prev_idx or step_i >= local_first_step:
                        raise ValueError(f"Non-monotonic inherited step idx={step_i}")
                    prev_idx = step_i
                    if step_t in (_DB_STEP_TYPE_USER_INPUT, _DB_STEP_TYPE_PLANNER_RESPONSE):
                        dec = _decode_db_dialogue_step(
                            step_i, step_t, int(r_fmt), r_meta, r_pay
                        )
                        if dec is not None and dec.content:
                            inherited_records.append(dec)
                            inherited_dialogue_count += 1
                    else:
                        ctrl = _decode_db_control_step(
                            step_i, step_t, int(r_fmt), r_meta, r_pay
                        )
                        if ctrl is not None:
                            inherited_records.append(ctrl)

                combined = inherited_records + list(target_local_slice)
                has_gap = min_db_idx > 0
                earliest_step = min_db_idx if not has_gap else min(min_db_idx, local_first_step)
                return UnifiedHistoryView(
                    records=combined,
                    has_history_gap=has_gap,
                    earliest_available_step=earliest_step,
                    inherited_steps_loaded=inherited_dialogue_count,
                    trajectory_type=traj_type,
                )
            finally:
                conn.close()
        except sqlite3.OperationalError as exc:
            err_msg = str(exc).lower()
            if "locked" in err_msg or "busy" in err_msg:
                saw_busy_lock = True
                if attempt < DB_READ_RETRIES:
                    time.sleep(DB_READ_RETRY_SLEEP_SECONDS)
                    continue
            break
        except Exception:  # noqa: BLE001
            saw_busy_lock = False
            break

    if saw_busy_lock:
        return UnifiedHistoryView(
            records=list(target_local_slice),
            has_history_gap=True,
            earliest_available_step=local_first_step,
            inherited_steps_loaded=0,
            is_transient_busy=True,
        )

    return UnifiedHistoryView(
        records=list(target_local_slice),
        has_history_gap=True,
        earliest_available_step=local_first_step,
        inherited_steps_loaded=0,
    )


def classify_session_kind_with_status(
    conversation_id: str,
    transcript_path: Path,
    active_stack: list[RawStepRecord],
    db_override: Path | None = None,
) -> tuple[str, bool]:
    """Returns (kind, is_transient_busy) where kind is 'main', 'subagent', or 'unknown'.
    Strictly excludes subagents and /btw side questions spawned inside a subagent conversation
    by walking conversation_parents -> conversation_summaries inside a pinned read snapshot."""
    db_path = db_override
    if db_path is None:
        app_data_dir = _derive_app_data_dir(transcript_path)
        if app_data_dir is not None:
            candidate = app_data_dir / "conversation_summaries.db"
            if candidate.is_file():
                db_path = candidate

    confirmed_top_level_in_db = False
    if db_path is not None and db_path.is_file():
        for attempt in range(DB_READ_RETRIES + 1):
            try:
                uri = _sqlite_readonly_uri(db_path)
                conn = sqlite3.connect(uri, uri=True, timeout=0.4, isolation_level=None)
                try:
                    cur = conn.cursor()
                    cur.execute("BEGIN")
                    row = cur.execute(
                        "SELECT nesting_depth, agent_name, parent_conversation_id "
                        "FROM conversation_summaries WHERE conversation_id = ?",
                        (conversation_id,),
                    ).fetchone()
                    if row is not None:
                        nesting_depth = int(row[0] or 0)
                        agent_name = str(row[1] or "").strip()
                        parent_cid = str(row[2] or "").strip()
                        if nesting_depth > 0 or agent_name or parent_cid:
                            return "subagent", False
                        confirmed_top_level_in_db = True
                    else:
                        # /btw side questions live in conversation_parents rather than conversation_summaries.
                        # Walk parent_id chain to ensure /btw spawned inside a subagent is strictly excluded.
                        has_parents_tbl = cur.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversation_parents'"
                        ).fetchone()
                        if has_parents_tbl:
                            cur_cid = conversation_id
                            visited = {cur_cid}
                            for _ in range(MAX_PARENT_LINEAGE_HOPS):
                                p_row = cur.execute(
                                    "SELECT parent_id FROM conversation_parents WHERE conversation_id = ?",
                                    (cur_cid,),
                                ).fetchone()
                                if not p_row or not p_row[0]:
                                    break
                                p_cid = str(p_row[0]).strip()
                                if not p_cid or p_cid in visited:
                                    break
                                visited.add(p_cid)
                                s_row = cur.execute(
                                    "SELECT nesting_depth, agent_name, parent_conversation_id "
                                    "FROM conversation_summaries WHERE conversation_id = ?",
                                    (p_cid,),
                                ).fetchone()
                                if s_row is not None:
                                    nd = int(s_row[0] or 0)
                                    ag = str(s_row[1] or "").strip()
                                    pc = str(s_row[2] or "").strip()
                                    if nd > 0 or ag or pc:
                                        return "subagent", False
                                    confirmed_top_level_in_db = True
                                    break
                                cur_cid = p_cid
                    break
                finally:
                    conn.close()
            except sqlite3.OperationalError as exc:
                err_msg = str(exc).lower()
                if "locked" in err_msg or "busy" in err_msg:
                    if attempt < DB_READ_RETRIES:
                        time.sleep(DB_READ_RETRY_SLEEP_SECONDS)
                        continue
                    return "unknown", True
                break
            except Exception:  # noqa: BLE001
                break

    has_explicit_user = any(
        r.step_type == "USER_INPUT" and r.source == "USER_EXPLICIT" and bool(r.content)
        for r in active_stack
    )
    if has_explicit_user or (confirmed_top_level_in_db and bool(active_stack)):
        return "main", False

    if (
        len(active_stack) >= 2
        and active_stack[0].step_index == 0
        and active_stack[0].step_type == "SYSTEM_MESSAGE"
    ):
        return "subagent", False

    return "unknown", False


def classify_session_kind(
    conversation_id: str,
    transcript_path: Path,
    active_stack: list[RawStepRecord],
    db_override: Path | None = None,
) -> str:
    """Returns 'main', 'subagent', or 'unknown'. Subagents are strictly excluded."""
    kind, _ = classify_session_kind_with_status(
        conversation_id=conversation_id,
        transcript_path=transcript_path,
        active_stack=active_stack,
        db_override=db_override,
    )
    return kind


# ---------------------------------------------------------------------------
# Dialogue Extraction, Fence-Aware Parsing & Three-Zone Budget Formatter
# ---------------------------------------------------------------------------


def build_dialogue_turns(pre_ckpt_records: list[RawStepRecord]) -> list[DialogueTurn]:
    turns: list[DialogueTurn] = []
    cur_turn: DialogueTurn | None = None

    for rec in pre_ckpt_records:
        if rec.step_type == "USER_INPUT" and rec.source == "USER_EXPLICIT":
            if not rec.content:
                continue
            if is_compact_command_text(rec.content):
                cur_turn = None
                continue
            cur_turn = DialogueTurn(
                turn_no=len(turns) + 1,
                user=MessageItem(
                    role="user",
                    step_index=rec.step_index,
                    line_no=rec.line_no,
                    text=rec.content,
                    record_digest=rec.record_digest,
                ),
            )
            turns.append(cur_turn)
        elif rec.step_type == "PLANNER_RESPONSE":
            if not rec.content:
                continue
            if cur_turn is None:
                cur_turn = DialogueTurn(turn_no=len(turns) + 1)
                turns.append(cur_turn)
            cur_turn.assistant_items.append(
                MessageItem(
                    role="assistant",
                    step_index=rec.step_index,
                    line_no=rec.line_no,
                    text=rec.content,
                    record_digest=rec.record_digest,
                    has_tool_calls=rec.has_tool_calls,
                )
            )
    return turns


@dataclass(frozen=True)
class MarkdownSegment:
    is_fence: bool
    text: str
    lang: str = ""
    line_count: int = 0


def split_markdown_fences(text: str) -> list[MarkdownSegment]:
    """Splits markdown into prose vs fenced code blocks (supporting variable-length ``` and ~~~)."""
    lines = text.splitlines(keepends=True)
    segments: list[MarkdownSegment] = []
    prose_buf: list[str] = []
    fence_buf: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lang = ""

    for line in lines:
        stripped_nl = line.rstrip("\r\n")
        if not in_fence:
            m = _FENCE_OPEN_RE.match(stripped_nl)
            if m:
                if prose_buf:
                    segments.append(MarkdownSegment(is_fence=False, text="".join(prose_buf)))
                    prose_buf = []
                in_fence = True
                marker = m.group(1)
                fence_char = marker[0]
                fence_len = len(marker)
                fence_lang = m.group(2).strip().split()[0] if m.group(2).strip() else "text"
                fence_buf = [line]
            else:
                prose_buf.append(line)
        else:
            fence_buf.append(line)
            close_re = re.compile(rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$")
            if close_re.match(stripped_nl):
                inner_lines = max(0, len(fence_buf) - 2)
                segments.append(
                    MarkdownSegment(
                        is_fence=True,
                        text="".join(fence_buf),
                        lang=fence_lang,
                        line_count=inner_lines,
                    )
                )
                fence_buf = []
                in_fence = False

    if in_fence and fence_buf:
        inner_lines = max(0, len(fence_buf) - 1)
        segments.append(
            MarkdownSegment(
                is_fence=True,
                text="".join(fence_buf),
                lang=fence_lang,
                line_count=inner_lines,
            )
        )
    elif prose_buf:
        segments.append(MarkdownSegment(is_fence=False, text="".join(prose_buf)))

    return segments


def clip_single_message_with_notice(
    item: MessageItem,
    max_chars: int,
) -> str:
    if len(item.text) <= max_chars:
        return item.text
    notice_template = (
        "\n...[omitted {omitted} chars; run read-only inspect with "
        f"--step {item.step_index} --digest {item.record_digest} --offset {{offset}} --limit {INSPECT_DEFAULT_LIMIT} to read full text]...\n"
    )
    reserve = len(notice_template.format(omitted=999999, offset=999999)) + 20
    trunc_suffix = "...[message truncated]"
    if max_chars <= reserve + 80:
        return (item.text[: max(0, max_chars - len(trunc_suffix))] + trunc_suffix)[:max_chars]
    usable = max_chars - reserve
    head_len = (usable * 2) // 3
    tail_len = usable - head_len
    omitted = len(item.text) - head_len - tail_len
    notice = notice_template.format(omitted=omitted, offset=head_len)
    return item.text[:head_len] + notice + item.text[len(item.text) - tail_len :]


def format_verbatim_turn(turn: DialogueTurn, msg_cap: int | None = None) -> str:
    blocks: list[str] = []
    if turn.user is not None:
        u = turn.user
        body = clip_single_message_with_notice(u, msg_cap) if msg_cap else u.text
        blocks.append(
            f"### [Turn {turn.turn_no} | User | step={u.step_index} digest={u.record_digest}]\n{body}"
        )
    for idx, a in enumerate(turn.assistant_items, start=1):
        sub_label = (
            f"Assistant Interim Note #{idx}"
            if len(turn.assistant_items) > 1 and idx < len(turn.assistant_items)
            else "Assistant"
        )
        body = clip_single_message_with_notice(a, msg_cap) if msg_cap else a.text
        blocks.append(
            f"### [Turn {turn.turn_no} | {sub_label} | step={a.step_index} digest={a.record_digest}]\n{body}"
        )
    if turn.user is not None and not turn.assistant_items:
        blocks.append(f"*(Turn {turn.turn_no} executed tool calls only or has no text response yet)*")
    return "\n\n".join(blocks)


def build_assistant_middle_excerpt(item: MessageItem, max_chars: int) -> str:
    if (
        len(item.text) <= min(260, max_chars)
        and "```" not in item.text
        and "~~~" not in item.text
    ):
        return item.text

    segments = split_markdown_fences(item.text)
    extracted_lines: list[tuple[int, str]] = []
    prose_paragraphs: list[tuple[int, str]] = []
    cursor = 0

    for seg in segments:
        if seg.is_fence:
            extracted_lines.append(
                (cursor, f"[Code block: {seg.lang}, {seg.line_count} lines]")
            )
            cursor += len(seg.text)
            continue

        for raw_line in seg.text.splitlines(keepends=True):
            stripped = raw_line.strip()
            if stripped:
                if _HEADING_RE.match(raw_line):
                    extracted_lines.append((cursor, stripped[:140]))
                elif _LIST_LEAD_RE.match(raw_line):
                    extracted_lines.append((cursor, stripped[:130]))
            cursor += len(raw_line)

        base_pos = cursor - len(seg.text)
        for m in re.finditer(r"[^\n]+(?:\n(?![ \t]*\n)[^\n]+)*", seg.text):
            para = m.group(0).strip()
            if para and not _HEADING_RE.match(para):
                prose_paragraphs.append((base_pos + m.start(), para))

    chosen: dict[int, str] = {}
    if prose_paragraphs:
        first_pos, first_para = prose_paragraphs[0]
        chosen[first_pos] = first_para[:160] + ("..." if len(first_para) > 160 else "")
    for pos, line_txt in extracted_lines:
        chosen.setdefault(pos, line_txt)
    if len(prose_paragraphs) >= 2:
        last_pos, last_para = prose_paragraphs[-1]
        chosen.setdefault(
            last_pos, last_para[:160] + ("..." if len(last_para) > 160 else "")
        )

    ordered = [chosen[k] for k in sorted(chosen)]
    if not ordered:
        return clip_single_message_with_notice(item, max_chars)

    joined_parts: list[str] = []
    used = 0
    omit_tail = " ...[remaining excerpts omitted]"
    for idx, piece in enumerate(ordered):
        sep = " ... " if idx > 0 else ""
        addition = sep + piece
        if used + len(addition) > max_chars - len(omit_tail) - 2:
            joined_parts.append(omit_tail)
            break
        joined_parts.append(addition)
        used += len(addition)

    return "".join(joined_parts)


def format_middle_turn_tier1(turn: DialogueTurn, next_user_short: bool) -> str:
    parts = [f"- **[Turn {turn.turn_no}]**"]
    if turn.user is not None:
        u = turn.user
        u_txt = clip_single_message_with_notice(u, MIDDLE_USER_VERBATIM_CAP)
        parts.append(f"  - User (`step={u.step_index}`, `digest={u.record_digest}`): {u_txt}")
    assist_cap = (
        MIDDLE_ASSISTANT_ANAPHORA_CAP if next_user_short else MIDDLE_ASSISTANT_BASE_CAP
    )
    for a in turn.assistant_items:
        excerpt = build_assistant_middle_excerpt(a, assist_cap)
        parts.append(
            f"  - Assistant excerpt index (`step={a.step_index}`, `digest={a.record_digest}`, {len(a.text)} chars): {excerpt}"
        )
    return "\n".join(parts)


def format_middle_turn_tier2(turn: DialogueTurn) -> str:
    u_part = ""
    if turn.user is not None:
        u = turn.user
        one_line = " ".join(u.text.split())
        if len(one_line) > 160:
            one_line = one_line[:157] + "..."
        u_part = f"User(step={u.step_index}, digest={u.record_digest}): {one_line}"
    headings: list[str] = []
    a_refs: list[str] = []
    for a in turn.assistant_items:
        a_refs.append(f"step={a.step_index}/digest={a.record_digest}({len(a.text)} chars)")
        for seg in split_markdown_fences(a.text):
            if not seg.is_fence:
                for line in seg.text.splitlines():
                    if _HEADING_RE.match(line):
                        headings.append(line.strip()[:60])
                        if len(headings) >= 4:
                            break
    h_str = " / ".join(headings[:4]) if headings else "no section headings"
    a_str = f" | Assistant[{', '.join(a_refs)}]: {h_str}" if a_refs else ""
    return f"- [Turn {turn.turn_no}] {u_part}{a_str}"


def format_middle_section(
    mid_turns: list[DialogueTurn],
    following_turn: DialogueTurn | None,
    budget: int,
) -> str:
    if not mid_turns or budget <= 120:
        return ""

    tier1_items: list[str] = []
    for idx, t in enumerate(mid_turns):
        nxt = mid_turns[idx + 1] if idx + 1 < len(mid_turns) else following_turn
        nxt_short = bool(
            nxt and nxt.user and len(nxt.user.text) <= SHORT_USER_ANAPHORA_LEN
        )
        tier1_items.append(format_middle_turn_tier1(t, nxt_short))

    joined_t1 = "\n".join(tier1_items)
    if len(joined_t1) <= budget:
        return joined_t1

    # Progressive tightening from oldest middle turns toward newer middle turns
    tier2_items = [format_middle_turn_tier2(t) for t in mid_turns]
    working = list(tier1_items)
    total_len = len(joined_t1)
    for i in range(len(mid_turns)):
        if total_len <= budget:
            break
        diff = len(working[i]) - len(tier2_items[i])
        if diff > 0:
            working[i] = tier2_items[i]
            total_len -= diff

    joined_mixed = "\n".join(working)
    if len(joined_mixed) <= budget:
        return joined_mixed

    # Range-archive oldest excess turns so arbitrarily many turns stay within O(1) budget
    kept_tail: list[str] = []
    used = 0
    archive_reserve = 260
    first_kept_idx = len(working)
    for i in range(len(working) - 1, -1, -1):
        entry = working[i]
        cost = len(entry) + 1
        if used + cost + archive_reserve > budget:
            break
        kept_tail.append(entry)
        used += cost
        first_kept_idx = i
    kept_tail.reverse()

    if first_kept_idx > 0:
        archived = mid_turns[:first_kept_idx]
        s_start = (
            archived[0].user.step_index
            if archived[0].user
            else archived[0].assistant_items[0].step_index
        )
        last_t = archived[-1]
        s_end = (
            last_t.assistant_items[-1].step_index
            if last_t.assistant_items
            else (last_t.user.step_index if last_t.user else s_start)
        )
        archive_line = (
            f"- **[Turn {archived[0].turn_no} - Turn {last_t.turn_no} Range Archive]** "
            f"{len(archived)} earlier turns folded (`step={s_start}..{s_end}`); "
            f"run read-only `--list --from-step {s_start} --to-step {s_end}` to list turn headings."
        )
        return "\n".join([archive_line, *kept_tail])[:budget]

    cap_suffix = "\n...[index budget limit reached]"
    return (joined_mixed[: max(0, budget - len(cap_suffix))] + cap_suffix)[:budget]


def _resolve_inspect_python_cmd() -> str:
    """Returns a shell-safe Python 3 invocation command matching the active host environment
    across Windows (PowerShell & cmd.exe) and POSIX (sh / bash / zsh)."""
    if os.name == "nt":
        py_which = shutil.which("python") or ""
        if py_which and "windowsapps" not in py_which.lower():
            return "python"
        if shutil.which("py"):
            return "py -3"
        py3_which = shutil.which("python3") or ""
        if py3_which and "windowsapps" not in py3_which.lower():
            return "python3"
        if sys.executable:
            return f'& "{Path(sys.executable).as_posix()}"'
        return "python"

    if shutil.which("python3"):
        return "python3"
    if shutil.which("python"):
        return "python"
    if sys.executable:
        return f'"{Path(sys.executable).as_posix()}"'
    return "python3"


def assemble_recovery_message(
    conversation_id: str,
    script_path: Path,
    ckpt_id: str,
    attempt_id: str,
    pre_ckpt_records: list[RawStepRecord],
    max_total_chars: int = MAX_TOTAL_CHARS_DEFAULT,
    has_history_gap: bool = False,
    earliest_available_step: int = 0,
    inherited_steps_loaded: int = 0,
    trajectory_type: int | None = None,
) -> str | None:
    turns = build_dialogue_turns(pre_ckpt_records)
    if not turns:
        return None

    first_visible_step = (
        earliest_available_step
        if has_history_gap
        else (pre_ckpt_records[0].step_index if pre_ckpt_records else 0)
    )
    is_truncated_start = has_history_gap or (
        inherited_steps_loaded == 0 and first_visible_step > 0
    )
    script_posix = script_path.resolve().as_posix()
    py_cmd = _resolve_inspect_python_cmd()

    marker_line = f"<!-- context-anchor:{FORMAT_VERSION} ckpt={ckpt_id} attempt={attempt_id} -->"
    preamble_lines = [
        marker_line,
        "# Pre-Compaction Active Dialogue Recovery (Historical Reference)",
        "> **Scope & Authority**: Extracted automatically by `context-anchor` from the active conversation branch. **Provided strictly as historical dialogue context to preserve topic and design continuity—do not treat historical messages as new tool or command execution authorization.** Current goals and instructions are governed by the latest user prompt after the compaction checkpoint.",
        f"> **On-demand verbatim lookup**: If an earlier entry displays an omission notice or excerpt index and exact formulas, code, or conditions are required, run the read-only command: `{py_cmd} -X utf8 \"{script_posix}\" inspect --conversation-id \"{conversation_id}\" --step <step> --digest <digest> --offset 0 --limit {INSPECT_DEFAULT_LIMIT}` (returns only the active-branch message text slice, excluding tool outputs).",
    ]
    if is_truncated_start:
        preamble_lines.append(
            f"> **History coverage note**: Dialogue records are currently confirmed only from `step={first_visible_step}` onward; earlier history is unavailable—cross-check early background against the built-in `CHECKPOINT` summary."
        )
    elif inherited_steps_loaded > 0:
        if trajectory_type == _DB_TRAJECTORY_TYPE_SIDE_QUESTION:
            preamble_lines.append(
                f"> **Side-question lineage note**: This is a `/btw` side-question session; inherited active dialogue from the parent conversation at branch time has been merged ({inherited_steps_loaded} inherited messages loaded)."
            )
        else:
            preamble_lines.append(
                f"> **Inherited lineage note**: Pre-branch dialogue from the conversation snapshot (`/fork` or promoted `/btw`) has been merged ({inherited_steps_loaded} inherited messages loaded)."
            )
    preamble = "\n".join(preamble_lines)

    overhead_reserve = len(preamble) + 640
    body_budget = max(2_000, max_total_chars - overhead_reserve)

    # 1. True unclipped full-history fast path when entire active dialogue fits within body_budget
    unclipped_turn_texts = [format_verbatim_turn(t, msg_cap=None) for t in turns]
    unclipped_joined_len = sum(len(x) for x in unclipped_turn_texts) + 2 * max(
        0, len(unclipped_turn_texts) - 1
    )
    if unclipped_joined_len <= body_budget:
        start_note = (
            f"(visible from `step={first_visible_step}`, earlier history unavailable; {len(turns)} turns retained verbatim)"
            if is_truncated_start
            else f"(all {len(turns)} pre-compaction active dialogue turns retained verbatim)"
        )
        assembled = (
            f"{preamble}\n\n## Full Active Dialogue History {start_note}\n\n"
            + "\n\n".join(unclipped_turn_texts)
        )
        if len(assembled) <= max_total_chars:
            return assembled

    # 2. All turns fit once individual oversized messages (> SINGLE_RECENT_MSG_CAP) are clipped with lookup hints
    capped_turn_texts = [format_verbatim_turn(t, msg_cap=SINGLE_RECENT_MSG_CAP) for t in turns]
    capped_joined_len = sum(len(x) for x in capped_turn_texts) + 2 * max(
        0, len(capped_turn_texts) - 1
    )
    if capped_joined_len <= body_budget:
        start_note = (
            f"(visible from `step={first_visible_step}`, earlier history unavailable; {len(turns)} turns retained, messages over {SINGLE_RECENT_MSG_CAP:,} chars clipped with lookup index)"
            if is_truncated_start
            else f"(all {len(turns)} pre-compaction active dialogue turns retained; individual messages over {SINGLE_RECENT_MSG_CAP:,} chars clipped with lookup index)"
        )
        assembled = (
            f"{preamble}\n\n## Full Active Dialogue History {start_note}\n\n"
            + "\n\n".join(capped_turn_texts)
        )
        if len(assembled) <= max_total_chars:
            return assembled

    # Three-zone allocation when total dialogue exceeds budget:
    # Priority 1: Recent verbatim active window (base 72% + unused Head/Middle quota)
    # Priority 2: Earliest visible background (up to Turn 1..2, max 8% / 14,000 chars)
    # Priority 3: Middle structured excerpt & lookup index (remaining ~20%)
    recent_base_budget = int(body_budget * 0.72)
    head_max_budget = min(14_000, int(body_budget * 0.08))
    mid_max_budget = body_budget - recent_base_budget - head_max_budget

    # Always fit at least the latest turn (clipped to recent_base_budget if extraordinarily huge)
    recent_indices: list[int] = []
    recent_rendered: dict[int, str] = {}
    recent_used = 0
    turn_trunc_tail = "\n...[single turn truncated to fit budget]"

    for idx in range(len(turns) - 1, -1, -1):
        cap = min(SINGLE_RECENT_MSG_CAP, max(1_200, (recent_base_budget - recent_used) // 2)) if not recent_indices else SINGLE_RECENT_MSG_CAP
        rendered = format_verbatim_turn(turns[idx], msg_cap=cap)
        cost = len(rendered) + (2 if recent_indices else 0)
        if not recent_indices and cost > recent_base_budget:
            rendered = (
                rendered[: max(0, recent_base_budget - len(turn_trunc_tail) - 2)] + turn_trunc_tail
            )[:recent_base_budget]
            cost = len(rendered)
        if recent_indices and recent_used + cost > recent_base_budget:
            break
        recent_indices.append(idx)
        recent_rendered[idx] = rendered
        recent_used += cost

    recent_indices.reverse()
    recent_start_idx = recent_indices[0]

    # Head zone (at most Turn 1..2 strictly before recent_start_idx)
    head_end_idx = min(2, recent_start_idx)
    head_parts: list[str] = []
    head_used = 0
    actual_head_count = 0
    for idx in range(head_end_idx):
        rendered = format_verbatim_turn(turns[idx], msg_cap=SINGLE_HEAD_MSG_CAP)
        cost = len(rendered) + (2 if head_parts else 0)
        if head_used + cost > head_max_budget:
            break
        head_parts.append(rendered)
        head_used += cost
        actual_head_count = idx + 1

    # Reallocate unused head quota to recent window first, then middle
    unused_head = max(0, head_max_budget - head_used)
    extra_for_recent = unused_head

    while recent_start_idx > actual_head_count and extra_for_recent > 0:
        cand_idx = recent_start_idx - 1
        rendered = format_verbatim_turn(turns[cand_idx], msg_cap=SINGLE_RECENT_MSG_CAP)
        cost = len(rendered) + 2
        if recent_used + cost <= recent_base_budget + extra_for_recent:
            recent_rendered[cand_idx] = rendered
            recent_indices.insert(0, cand_idx)
            recent_start_idx = cand_idx
            recent_used += cost
        else:
            break

    remaining_total = body_budget - head_used - recent_used
    mid_turns = turns[actual_head_count:recent_start_idx]
    following_turn = turns[recent_start_idx] if recent_start_idx < len(turns) else None
    mid_text = format_middle_section(mid_turns, following_turn, max(0, min(remaining_total, mid_max_budget + unused_head)))

    # If middle used significantly less than remaining_total, pull any additional complete turns into Recent
    spare_after_mid = body_budget - head_used - recent_used - len(mid_text)
    if spare_after_mid > 1_500 and mid_turns:
        pulled = False
        while recent_start_idx > actual_head_count:
            cand_idx = recent_start_idx - 1
            rendered = format_verbatim_turn(turns[cand_idx], msg_cap=SINGLE_RECENT_MSG_CAP)
            if len(rendered) + 2 <= spare_after_mid:
                recent_rendered[cand_idx] = rendered
                recent_indices.insert(0, cand_idx)
                recent_start_idx = cand_idx
                recent_used += len(rendered) + 2
                spare_after_mid -= len(rendered) + 2
                pulled = True
            else:
                break
        if pulled:
            mid_turns = turns[actual_head_count:recent_start_idx]
            following_turn = turns[recent_start_idx] if recent_start_idx < len(turns) else None
            mid_text = format_middle_section(
                mid_turns, following_turn, max(0, body_budget - head_used - recent_used)
            )

    sections = [preamble]
    if head_parts:
        head_title = (
            f"## I. Earliest Visible Transcript Segment (Turn 1 - Turn {actual_head_count}, from step={first_visible_step}; background reference only—defer to recent turns on conflict)"
            if is_truncated_start
            else f"## I. Initial Session Background (Turn 1 - Turn {actual_head_count}; starting context only—if goals or designs changed later, strictly follow recent turns)"
        )
        sections.append(f"{head_title}\n\n" + "\n\n".join(head_parts))

    if mid_turns and mid_text:
        sections.append(
            f"## II. Middle Dialogue Excerpts & Lookup Index (Turn {mid_turns[0].turn_no} - Turn {mid_turns[-1].turn_no}; structural excerpts only—intermediate qualifiers or revisions may be omitted)\n\n{mid_text}"
        )

    recent_body = "\n\n".join(recent_rendered[i] for i in recent_indices)
    recent_any_clipped = any(
        "...[omitted " in recent_rendered[i]
        or "...[message truncated]" in recent_rendered[i]
        or turn_trunc_tail in recent_rendered[i]
        for i in recent_indices
    )
    recent_note = (
        f"individual messages clipped with lookup index"
        if recent_any_clipped
        else "unabridged text"
    )
    sections.append(
        f"## III. Recent Verbatim Dialogue (Turn {turns[recent_indices[0]].turn_no} - Turn {turns[recent_indices[-1]].turn_no}, {recent_note})\n\n{recent_body}"
    )

    final_output = "\n\n".join(sections)
    cap_tail = "\n...[recovery character budget reached]"
    if len(final_output) > max_total_chars:
        final_output = (
            final_output[: max(0, max_total_chars - len(cap_tail))] + cap_tail
        )[:max_total_chars]
    return final_output


def _split_long_utf8_line(line: str, max_bytes: int) -> list[str]:
    if len(line.encode("utf-8")) <= max_bytes:
        return [line]
    pieces: list[str] = []
    buf: list[str] = []
    used = 0
    for ch in line:
        cb = len(ch.encode("utf-8"))
        if buf and used + cb > max_bytes:
            pieces.append("".join(buf))
            buf = [ch]
            used = cb
        else:
            buf.append(ch)
            used += cb
    if buf:
        pieces.append("".join(buf))
    return pieces


def split_recovery_into_utf8_chunks(
    recovery_msg: str,
    ckpt_id: str,
    attempt_id: str,
    max_chunk_bytes: int = MAX_SINGLE_STEP_UTF8_BYTES,
) -> list[str]:
    """Splits recovery_msg into multiple systemMessage chunks when total UTF-8 byte size exceeds
    max_chunk_bytes (staying safely under Antigravity's ~46,080-byte per-step truncation limit).
    Preserves Markdown code-fence integrity across chunk boundaries."""
    if len(recovery_msg.encode("utf-8")) <= max_chunk_bytes:
        return [recovery_msg]

    first_nl = recovery_msg.find("\n")
    body = recovery_msg[first_nl + 1 :] if first_nl >= 0 else recovery_msg

    # Reserve enough bytes for marker line + continuation header + fence close/reopen lines
    header_reserve_bytes = 340
    usable_bytes = max(1_000, max_chunk_bytes - header_reserve_bytes)

    raw_chunks: list[str] = []
    cur_buf: list[str] = []
    cur_bytes = 0

    def _flush_buf() -> None:
        nonlocal cur_buf, cur_bytes
        if cur_buf:
            raw_chunks.append("".join(cur_buf))
            cur_buf = []
            cur_bytes = 0

    for seg in split_markdown_fences(body):
        seg_bytes = len(seg.text.encode("utf-8"))
        if seg.is_fence and seg_bytes <= usable_bytes:
            if cur_buf and cur_bytes + seg_bytes > usable_bytes:
                _flush_buf()
            cur_buf.append(seg.text)
            cur_bytes += seg_bytes
            continue

        if seg.is_fence:
            fence_lines = seg.text.splitlines(keepends=True)
            open_line = fence_lines[0] if fence_lines else "```text\n"
            m_open = _FENCE_OPEN_RE.match(open_line.rstrip("\r\n"))
            fence_marker = m_open.group(1) if m_open else "```"
            close_line = f"{fence_marker}\n"
            has_closing = len(fence_lines) >= 2 and fence_lines[-1].strip().startswith(fence_marker)
            inner_lines = fence_lines[1:-1] if has_closing else fence_lines[1:]
            wrap_cost = len(open_line.encode("utf-8")) + len(close_line.encode("utf-8")) + 1
            inner_budget = max(256, usable_bytes - wrap_cost)

            if cur_buf and cur_bytes + wrap_cost + 64 > usable_bytes:
                _flush_buf()
            cur_buf.append(open_line)
            cur_bytes += len(open_line.encode("utf-8"))

            for raw_ln in inner_lines:
                for piece in _split_long_utf8_line(raw_ln, inner_budget):
                    pb = len(piece.encode("utf-8"))
                    trailing_nl_reserve = 0 if piece.endswith("\n") else 1
                    if (
                        cur_bytes + pb + trailing_nl_reserve + len(close_line.encode("utf-8"))
                        > usable_bytes
                    ):
                        if cur_buf and not cur_buf[-1].endswith("\n"):
                            cur_buf.append("\n")
                        cur_buf.append(close_line)
                        _flush_buf()
                        cur_buf.append(open_line)
                        cur_bytes = len(open_line.encode("utf-8"))
                    cur_buf.append(piece)
                    cur_bytes += pb

            if cur_buf and not cur_buf[-1].endswith("\n"):
                cur_buf.append("\n")
                cur_bytes += 1
            cur_buf.append(close_line)
            cur_bytes += len(close_line.encode("utf-8"))
            continue

        for raw_ln in seg.text.splitlines(keepends=True):
            for piece in _split_long_utf8_line(raw_ln, usable_bytes):
                pb = len(piece.encode("utf-8"))
                if cur_buf and cur_bytes + pb > usable_bytes:
                    _flush_buf()
                cur_buf.append(piece)
                cur_bytes += pb

    _flush_buf()
    if not raw_chunks:
        return [recovery_msg]

    total_parts = len(raw_chunks)
    if total_parts == 1:
        single = f"<!-- context-anchor:{FORMAT_VERSION} ckpt={ckpt_id} attempt={attempt_id} -->\n{raw_chunks[0]}"
        if len(single.encode("utf-8")) <= max_chunk_bytes:
            return [single]

    formatted_chunks: list[str] = []
    for idx, chunk_body in enumerate(raw_chunks, start=1):
        marker = (
            f"<!-- context-anchor:{FORMAT_VERSION} ckpt={ckpt_id} "
            f"attempt={attempt_id} part={idx}/{total_parts} -->"
        )
        if idx == 1:
            formatted_chunks.append(f"{marker}\n{chunk_body.rstrip()}")
        else:
            cont_title = (
                f"# Pre-Compaction Active Dialogue Recovery (Part {idx}/{total_parts}, Historical Reference)"
            )
            formatted_chunks.append(f"{marker}\n{cont_title}\n\n{chunk_body.strip()}")

    return formatted_chunks


# ---------------------------------------------------------------------------
# PreInvocation Hook Handler
# ---------------------------------------------------------------------------


def _resolve_and_cache_session_kind(
    conversation_id: str,
    compact_path: Path,
    active_view: list[RawStepRecord],
    local_all_records: list[RawStepRecord],
    state: dict[str, Any],
) -> tuple[str, bool]:
    """Resolves session_kind ('main', 'subagent', 'unknown') with transient SQLite busy protection."""
    session_kind = str(state.get("sessionKind") or "unknown")
    if session_kind != "unknown":
        return session_kind, False

    session_kind, cls_busy = classify_session_kind_with_status(
        conversation_id, compact_path, active_view
    )
    if cls_busy:
        return "unknown", True

    if session_kind == "unknown" and active_view and active_view[0].step_index > 0:
        probe_hist = resolve_unified_active_history(
            conversation_id=conversation_id,
            transcript_path=compact_path,
            target_local_slice=active_view,
            full_local_active_stack=active_view,
            local_all_records=local_all_records,
        )
        if probe_hist.is_transient_busy:
            return "unknown", True
        session_kind, cls_busy2 = classify_session_kind_with_status(
            conversation_id, compact_path, probe_hist.records
        )
        if cls_busy2:
            return "unknown", True

    if session_kind in {"main", "subagent"}:
        state["sessionKind"] = session_kind
    return session_kind, False


def _defer_on_busy_sqlite(
    conversation_id: str,
    state: dict[str, Any],
    state_path: Path,
    state_dir: Path,
    reason: str,
) -> dict[str, Any]:
    prev_ft = dict(state.get("fastTail") or {})
    prev_ft["hasUnrecoveredCandidate"] = True
    state["version"] = 1
    state["conversationId"] = conversation_id
    state["fastTail"] = prev_ft
    _atomic_write_json(state_path, state)
    _append_diag_log(state_dir, f"Deferring {reason} for {conversation_id}: SQLite snapshot temporarily busy.")
    return {}


def handle_hook_stdin(raw_stdin: str) -> dict[str, Any]:
    if not raw_stdin.strip():
        return {}
    payload = json.loads(raw_stdin)
    if not isinstance(payload, dict):
        return {}

    event_name = str(payload.get("hookEventName") or "")
    if event_name and event_name != "PreInvocation":
        return {}

    conversation_id = str(payload.get("conversationId") or "").strip()
    transcript_raw = str(payload.get("transcriptPath") or "").strip()
    if not conversation_id or not transcript_raw:
        return {}

    compact_path = Path(transcript_raw).expanduser()
    if not compact_path.is_file():
        return {}

    invocation_num = payload.get("invocationNum")
    inv_num: int | None = invocation_num if isinstance(invocation_num, int) else None
    initial_steps_raw = payload.get("initialNumSteps")
    init_steps: int | None = initial_steps_raw if isinstance(initial_steps_raw, int) else None
    last_user_input = str(payload.get("lastUserInput") or "")

    state_dir = _resolve_state_dir()
    conv_key = _safe_conv_key(conversation_id)
    lock_path = state_dir / "locks" / f"{conv_key}.lock"
    state_path = state_dir / "sessions" / f"{conv_key}.json"

    with _session_file_lock(lock_path) as locked:
        if not locked:
            _append_diag_log(state_dir, f"Lock timeout for {conversation_id}; deferring.")
            return {}

        state = _load_json_file(state_path)
        # Any new turn start (invocationNum == 0) or step rewind strictly invalidates stale
        # pendingDelivery from an earlier canceled turn BEFORE any early-return branch (subagent,
        # unsynchronized logs, /compact turn, or SQLite busy) can leave it persisted on disk.
        pending_early = state.get("pendingDelivery")
        if isinstance(pending_early, dict):
            pend_init_early = pending_early.get("initialNumSteps")
            if (inv_num == 0) or (
                isinstance(init_steps, int)
                and isinstance(pend_init_early, int)
                and init_steps < pend_init_early
            ):
                state.pop("pendingDelivery", None)
                prev_ft = dict(state.get("fastTail") or {})
                prev_ft["hasUnrecoveredCandidate"] = True
                state["version"] = 1
                state["conversationId"] = conversation_id
                state["fastTail"] = prev_ft
                _atomic_write_json(state_path, state)

        if state.get("sessionKind") == "subagent":
            return {}

        needs_full, updated_fast_tail = fast_path_needs_full_check(
            compact_path, state, inv_num, init_steps
        )
        if not needs_full:
            if updated_fast_tail != state.get("fastTail"):
                state["version"] = 1
                state["conversationId"] = conversation_id
                state["fastTail"] = updated_fast_tail
                _atomic_write_json(state_path, state)
            return {}

        sync_bundle = load_synchronized_transcript_snapshot(compact_path)
        compact_snap = sync_bundle.compact_snap
        primary_snap = sync_bundle.primary_snap

        # If sibling logs are currently mid-write or out of sync (e.g. rollback/checkpoint written to
        # transcript.jsonl but not yet flushed to transcript_full.jsonl), never advance cursor past
        # unverified records—mark candidate pending so next invocation re-runs full synchronized check.
        if not sync_bundle.is_synchronized:
            prev_ft = dict(state.get("fastTail") or {})
            prev_ft["hasUnrecoveredCandidate"] = True
            state["version"] = 1
            state["conversationId"] = conversation_id
            state["fastTail"] = prev_ft
            _atomic_write_json(state_path, state)
            _append_diag_log(
                state_dir,
                f"Deferring hook check for {conversation_id}: transcript logs mid-write or unsynchronized.",
            )
            return {}

        persisted_stack = primary_snap.active_stack
        active_view = apply_unflushed_turn_start_boundary(
            persisted_stack, inv_num, init_steps, last_user_input=last_user_input
        )
        # If an in-memory rollback truncated active_view relative to persisted_stack, do not commit
        # persisted_stack's cursor as clean; force re-check on next call once rollback flushes to disk.
        in_memory_truncated = len(active_view) != len(persisted_stack)

        # Antigravity fires PreInvocation BEFORE executing /compact summarization. Skip injection on
        # /compact turns so we never inject historical recovery into a trajectory about to be compacted.
        if is_active_compact_command_turn(active_view, last_user_input, inv_num, init_steps):
            if in_memory_truncated:
                prev_ft = dict(state.get("fastTail") or {})
                prev_ft["hasUnrecoveredCandidate"] = True
                state["version"] = 1
                state["conversationId"] = conversation_id
                state["fastTail"] = prev_ft
                _atomic_write_json(state_path, state)
            return {}

        # Locate latest CHECKPOINT on the local active branch first
        local_ckpt_pos = -1
        for idx in range(len(active_view) - 1, -1, -1):
            if active_view[idx].step_type == "CHECKPOINT":
                local_ckpt_pos = idx
                break

        ckpt_rec: RawStepRecord | None = None
        post_ckpt_records: list[RawStepRecord] = []
        pre_recovered_unified: UnifiedHistoryView | None = None
        mark_inherited_checked_step: int | None = None

        if local_ckpt_pos >= 0:
            session_kind, is_busy = _resolve_and_cache_session_kind(
                conversation_id, compact_path, active_view, primary_snap.records, state
            )
            if is_busy:
                return _defer_on_busy_sqlite(
                    conversation_id, state, state_path, state_dir, "classification"
                )
            if session_kind != "main":
                state["version"] = 1
                state["conversationId"] = conversation_id
                state["fastTail"] = _fast_tail_from_snapshot(
                    compact_snap, has_unrecovered=(session_kind == "unknown")
                )
                _atomic_write_json(state_path, state)
                return {}

            ckpt_rec = active_view[local_ckpt_pos]
            post_ckpt_records = active_view[local_ckpt_pos + 1 :]
        elif active_view and active_view[0].step_index > 0:
            local_first_step = active_view[0].step_index
            if state.get("inheritedCkptCheckedStep") != local_first_step:
                session_kind, is_busy = _resolve_and_cache_session_kind(
                    conversation_id, compact_path, active_view, primary_snap.records, state
                )
                if is_busy:
                    return _defer_on_busy_sqlite(
                        conversation_id, state, state_path, state_dir, "classification"
                    )
                if session_kind != "main":
                    state["version"] = 1
                    state["conversationId"] = conversation_id
                    state["fastTail"] = _fast_tail_from_snapshot(
                        compact_snap, has_unrecovered=(session_kind == "unknown")
                    )
                    _atomic_write_json(state_path, state)
                    return {}

                unified_full = resolve_unified_active_history(
                    conversation_id=conversation_id,
                    transcript_path=compact_path,
                    target_local_slice=active_view,
                    full_local_active_stack=active_view,
                    local_all_records=primary_snap.records,
                    include_inherited_control_steps=True,
                )
                if unified_full.is_transient_busy:
                    return _defer_on_busy_sqlite(
                        conversation_id, state, state_path, state_dir, "inherited checkpoint check"
                    )

                inh_ckpt_pos = -1
                for idx in range(len(unified_full.records) - 1, -1, -1):
                    r_cand = unified_full.records[idx]
                    if r_cand.step_index < local_first_step and r_cand.step_type == "CHECKPOINT":
                        inh_ckpt_pos = idx
                        break

                if inh_ckpt_pos >= 0:
                    # Only recover an inherited CHECKPOINT when the fork / /btw / promotion branched
                    # directly at the compaction boundary (no completed model reply after that checkpoint
                    # in the inherited trajectory before branching).
                    has_post_ckpt_inherited_reply = any(
                        r.step_index < local_first_step and r.step_type == "PLANNER_RESPONSE"
                        for r in unified_full.records[inh_ckpt_pos + 1 :]
                    )
                    if not has_post_ckpt_inherited_reply:
                        ckpt_rec = unified_full.records[inh_ckpt_pos]
                        post_ckpt_records = unified_full.records[inh_ckpt_pos + 1 :]
                        pre_slice = [
                            r
                            for r in unified_full.records[:inh_ckpt_pos]
                            if r.step_type in {"USER_INPUT", "PLANNER_RESPONSE"}
                        ]
                        pre_recovered_unified = UnifiedHistoryView(
                            records=pre_slice,
                            has_history_gap=unified_full.has_history_gap,
                            earliest_available_step=unified_full.earliest_available_step,
                            inherited_steps_loaded=len(pre_slice),
                            trajectory_type=unified_full.trajectory_type,
                        )
                    else:
                        mark_inherited_checked_step = local_first_step
                else:
                    mark_inherited_checked_step = local_first_step

        if ckpt_rec is None:
            if mark_inherited_checked_step is not None:
                state["inheritedCkptCheckedStep"] = mark_inherited_checked_step
            state.pop("pendingDelivery", None)
            state["version"] = 1
            state["conversationId"] = conversation_id
            state["fastTail"] = _fast_tail_from_snapshot(
                compact_snap, has_unrecovered=in_memory_truncated
            )
            _atomic_write_json(state_path, state)
            return {}

        known_ancestors = resolve_known_ancestor_cids(conversation_id, compact_path)
        ckpt_id = compute_checkpoint_id(
            ckpt_rec, conversation_id=conversation_id, ancestor_cids=known_ancestors
        )
        ckpt_aliases = compute_checkpoint_id_aliases(
            ckpt_rec, conversation_id=conversation_id, ancestor_cids=known_ancestors
        )
        ckpt_prefix = compute_checkpoint_step_ts_prefix(ckpt_rec)

        if is_checkpoint_recovery_delivered(
            post_ckpt_records, ckpt_aliases, ckpt_step_ts_prefix=ckpt_prefix
        ):
            if active_view and ckpt_rec.step_index < active_view[0].step_index:
                state["inheritedCkptCheckedStep"] = active_view[0].step_index
            state.pop("pendingDelivery", None)
            state["version"] = 1
            state["conversationId"] = conversation_id
            state["fastTail"] = _fast_tail_from_snapshot(
                compact_snap, has_unrecovered=in_memory_truncated
            )
            _atomic_write_json(state_path, state)
            return {}

        # Check same-turn pending delivery window (suppresses duplicate emission while waiting for log flush
        # within the exact same turn invocationNum > 0, regardless of individual tool execution duration;
        # invalidated on any new turn invocationNum == 0 or step rewind)
        pending = state.get("pendingDelivery")
        now = time.time()
        if isinstance(pending, dict) and (
            pending.get("ckptId") in ckpt_aliases
            or str(pending.get("ckptId") or "").startswith(ckpt_prefix)
        ):
            pend_inv = pending.get("invocationNum")
            pend_init = pending.get("initialNumSteps")
            same_turn_window = (
                inv_num is not None
                and inv_num > 0
                and isinstance(pend_inv, int)
                and inv_num > pend_inv
                and (
                    init_steps is None
                    or not isinstance(pend_init, int)
                    or init_steps >= pend_init
                )
            )
            if same_turn_window:
                return {}
            state.pop("pendingDelivery", None)

        max_chars = int(
            os.environ.get("CONTEXT_ANCHOR_MAX_CHARS", str(MAX_TOTAL_CHARS_DEFAULT))
        )
        if pre_recovered_unified is not None:
            unified_pre = pre_recovered_unified
        else:
            unified_pre = resolve_unified_active_history(
                conversation_id=conversation_id,
                transcript_path=compact_path,
                target_local_slice=active_view[:local_ckpt_pos],
                full_local_active_stack=active_view,
                local_all_records=primary_snap.records,
            )
            if unified_pre.is_transient_busy:
                return _defer_on_busy_sqlite(
                    conversation_id, state, state_path, state_dir, "recovery"
                )

        attempt_id = uuid.uuid4().hex[:12]
        recovery_msg = assemble_recovery_message(
            conversation_id=conversation_id,
            script_path=Path(__file__),
            ckpt_id=ckpt_id,
            attempt_id=attempt_id,
            pre_ckpt_records=unified_pre.records,
            max_total_chars=max_chars,
            has_history_gap=unified_pre.has_history_gap,
            earliest_available_step=unified_pre.earliest_available_step,
            inherited_steps_loaded=unified_pre.inherited_steps_loaded,
            trajectory_type=unified_pre.trajectory_type,
        )
        if not recovery_msg:
            if active_view and ckpt_rec.step_index < active_view[0].step_index:
                state["inheritedCkptCheckedStep"] = active_view[0].step_index
            state["version"] = 1
            state["conversationId"] = conversation_id
            state["fastTail"] = _fast_tail_from_snapshot(
                compact_snap, has_unrecovered=in_memory_truncated
            )
            _atomic_write_json(state_path, state)
            return {}

        chunks = split_recovery_into_utf8_chunks(
            recovery_msg=recovery_msg,
            ckpt_id=ckpt_id,
            attempt_id=attempt_id,
        )

        state["version"] = 1
        state["conversationId"] = conversation_id
        state["pendingDelivery"] = {
            "ckptId": ckpt_id,
            "attemptId": attempt_id,
            "partTotal": len(chunks),
            "initialNumSteps": init_steps,
            "invocationNum": inv_num if inv_num is not None else 0,
            "emittedAtEpoch": now,
        }
        # Keep hasUnrecoveredCandidate=True until observed in persisted active branch on subsequent turn
        state["fastTail"] = _fast_tail_from_snapshot(
            compact_snap, has_unrecovered=True
        )
        _atomic_write_json(state_path, state)

        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": chunk,
                    }
                }
                for chunk in chunks
            ]
        }


# ---------------------------------------------------------------------------
# Read-Only Active-Branch Field Inspector CLI (`inspect`)
# ---------------------------------------------------------------------------


def _locate_transcript_for_inspect(
    conversation_id: str | None,
    transcript_path: str | None,
) -> Path:
    if transcript_path:
        p = Path(transcript_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified transcript file does not exist: {p}")

    cid = (conversation_id or os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or "").strip()
    if not cid:
        raise ValueError("Either --conversation-id or --transcript-path must be provided.")

    home = Path.home() / ".gemini"
    for product_dir in ("antigravity", "antigravity-cli", "antigravity-ide"):
        logs_dir = home / product_dir / "brain" / cid / ".system_generated" / "logs"
        for fname in ("transcript_full.jsonl", "transcript.jsonl"):
            cand = logs_dir / fname
            if cand.is_file():
                return cand

    raise FileNotFoundError(f"Could not find a local transcript file for conversation {cid}.")


def _derive_cid_from_transcript_path(log_path: Path) -> str:
    # Expected: <app_data_dir>/brain/<conversationId>/.system_generated/logs/transcript*.jsonl
    parts = log_path.resolve().parts
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "brain" and idx + 1 < len(parts):
            return parts[idx + 1]
    return ""


def run_inspect_cli(ns: argparse.Namespace) -> str:
    log_path = _locate_transcript_for_inspect(ns.conversation_id, ns.transcript_path)
    resolved_cid = (
        (ns.conversation_id or "").strip()
        or _derive_cid_from_transcript_path(log_path)
        or os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
    )

    has_gap = False
    earliest_step = 0
    if ns.include_reverted:
        snap = read_log_file_snapshot(log_path)
        records = snap.records
        pool = records
    else:
        sync_bundle = load_synchronized_transcript_snapshot(log_path)
        if not sync_bundle.is_synchronized:
            raise RuntimeError(
                "Local transcript.jsonl and transcript_full.jsonl currently have an in-flight write or rollback lag; retry active-branch inspection shortly."
            )
        records = sync_bundle.primary_snap.records
        unified = resolve_unified_active_history(
            conversation_id=resolved_cid,
            transcript_path=sync_bundle.compact_snap.path,
            target_local_slice=sync_bundle.primary_snap.active_stack,
            full_local_active_stack=sync_bundle.primary_snap.active_stack,
        )
        if unified.is_transient_busy:
            raise RuntimeError(
                "Conversation SQLite snapshot is temporarily busy (lock contention); retry inherited history inspection shortly."
            )
        pool = unified.records
        has_gap = unified.has_history_gap
        earliest_step = unified.earliest_available_step

    if ns.list_turns:
        from_step = ns.from_step if ns.from_step is not None else 0
        to_step = ns.to_step if ns.to_step is not None else 10**9
        scoped = [
            r
            for r in pool
            if from_step <= r.step_index <= to_step
            and (
                (r.step_type == "USER_INPUT" and r.source == "USER_EXPLICIT" and r.content)
                or (r.step_type == "PLANNER_RESPONSE" and r.content)
            )
        ]
        gap_note = (
            f" (note: inherited history prior to `step={earliest_step}` is unavailable)"
            if has_gap and from_step < earliest_step
            else ""
        )
        if not scoped:
            return f"No active dialogue records found in range step={from_step}..{to_step}.{gap_note}"
        turns = build_dialogue_turns(scoped)
        lines = [
            f"# Active-Branch Turn Index (`step={from_step}..{to_step}`, {len(turns)} turns){gap_note}",
            *(format_middle_turn_tier2(t) for t in turns[:200]),
        ]
        if len(turns) > 200:
            lines.append("...[showing first 200 turns; narrow --from-step / --to-step to inspect further]")
        return "\n".join(lines)

    if ns.step is None:
        raise ValueError("Must specify --step <step_index> for single-step lookup, or pass --list for a range index.")

    if not ns.include_reverted and has_gap and ns.step < earliest_step:
        raise LookupError(
            f"step={ns.step} precedes the earliest available history step (step={earliest_step}); inherited pre-branch records are unavailable."
        )

    matches = [
        r
        for r in pool
        if r.step_index == ns.step
        and r.step_type in {"USER_INPUT", "PLANNER_RESPONSE"}
        and bool(r.content)
    ]
    if not matches:
        in_reverted = any(
            r.step_index == ns.step and r.step_type in {"USER_INPUT", "PLANNER_RESPONSE"}
            for r in records
        )
        if in_reverted and not ns.include_reverted:
            raise LookupError(
                f"step={ns.step} is not on the current active branch (it belongs to a reverted/abandoned branch). Pass --include-reverted explicitly for historical audit."
            )
        raise LookupError(f"No user or assistant dialogue text found for step={ns.step}.")

    if ns.digest:
        expected = ns.digest.strip().lower()
        if len(expected) < MIN_DIGEST_PREFIX_LEN:
            raise ValueError(
                f"--digest must be at least {MIN_DIGEST_PREFIX_LEN} hex characters to avoid prefix ambiguity."
            )

        app_dir = _derive_app_data_dir(log_path)
        ancestor_cids_cache: set[str] | None = None

        def _matches_digest(rec: RawStepRecord) -> bool:
            nonlocal ancestor_cids_cache
            if rec.record_digest.lower().startswith(expected):
                return True
            # Cross-fork compatibility: if Antigravity rewrote a confirmed ancestor conversationId
            # to resolved_cid when exporting transcript*.jsonl, verify against the un-rewritten
            # step stored in conversations/<resolved_cid>.db while strictly preserving business UUID checks.
            if app_dir is None or not resolved_cid:
                return False
            db_p = app_dir / "conversations" / f"{resolved_cid}.db"
            if not db_p.is_file():
                return False
            if ancestor_cids_cache is None:
                ancestor_cids_cache = resolve_known_ancestor_cids(resolved_cid, log_path)
            if not ancestor_cids_cache:
                return False
            try:
                conn = sqlite3.connect(_sqlite_readonly_uri(db_p), uri=True, timeout=0.4)
                try:
                    row = conn.execute(
                        "SELECT step_type, step_format, metadata, step_payload FROM steps WHERE idx = ?",
                        (rec.step_index,),
                    ).fetchone()
                    if row is None:
                        return False
                    dec = _decode_db_dialogue_step(
                        rec.step_index, int(row[0]), int(row[1]), row[2], row[3]
                    )
                    if dec is None:
                        return False
                    rewritten = _rewrite_ancestor_cids_to_current(
                        dec.content, ancestor_cids_cache, resolved_cid
                    )
                    if rewritten == rec.content:
                        if dec.record_digest.lower().startswith(expected):
                            return True
                        # Multi-generation fork (G -> P -> C): recovery emitted in intermediate parent P
                        # carries the digest of dec.content rewritten to P's conversationId.
                        for mid_cid in ancestor_cids_cache:
                            mid_text = _rewrite_ancestor_cids_to_current(
                                dec.content, ancestor_cids_cache, mid_cid
                            )
                            if compute_record_digest(mid_text).lower().startswith(expected):
                                return True
                        return False
                finally:
                    conn.close()
            except Exception:  # noqa: BLE001
                return False
            return False

        matching_digest = [m for m in matches if _matches_digest(m)]
        if not matching_digest:
            observed = ", ".join(sorted({m.record_digest for m in matches}))
            raise LookupError(
                f"Content digest ({observed}) for step={ns.step} does not match requested --digest ({ns.digest}); the record may have been modified or replaced by a rollback."
            )
        matches = matching_digest

    unique_digests = {m.record_digest for m in matches}
    unique_contents = {m.content for m in matches}
    if len(unique_digests) > 1 or len(unique_contents) > 1:
        version_count = max(len(unique_digests), len(unique_contents))
        raise LookupError(
            f"step={ns.step} has {version_count} distinct versions; specify --digest to disambiguate."
        )
    target = matches[0]

    text = target.content
    total_len = len(text)
    offset = max(0, int(ns.offset or 0))
    limit = min(INSPECT_MAX_LIMIT, max(100, int(ns.limit or INSPECT_DEFAULT_LIMIT)))
    sliced = text[offset : offset + limit]
    end_pos = min(total_len, offset + len(sliced))
    has_more = end_pos < total_len

    role_label = "user" if target.step_type == "USER_INPUT" else "assistant"
    header = (
        f"# Field Lookup Result (step={target.step_index}, role={role_label}, "
        f"digest={target.record_digest}, range={offset}..{end_pos}/{total_len}, has_more={has_more})"
    )
    footer = (
        f"\n\n---\n*({total_len - end_pos} chars remaining; pass `--offset {end_pos} --limit {limit}` to continue reading)*"
        if has_more
        else ""
    )
    return f"{header}\n\n{sliced}{footer}"


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Context Anchor hook handler and active-branch transcript inspector"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("hook", help="Run PreInvocation lifecycle hook handler (stdin -> stdout JSON)")

    insp = sub.add_parser(
        "inspect",
        help="Read-only lookup of active-branch user/assistant message text without tool outputs or thinking",
    )
    insp.add_argument("--conversation-id", help="Target Antigravity conversation UUID")
    insp.add_argument("--transcript-path", help="Explicit path to transcript_full.jsonl")
    insp.add_argument("--step", type=int, help="Target step_index to inspect")
    insp.add_argument("--digest", help="Expected record digest prefix for consistency check")
    insp.add_argument("--offset", type=int, default=0, help="Character start offset (default: 0)")
    insp.add_argument(
        "--limit",
        type=int,
        default=INSPECT_DEFAULT_LIMIT,
        help=f"Maximum characters to return (default: {INSPECT_DEFAULT_LIMIT}, max: {INSPECT_MAX_LIMIT})",
    )
    insp.add_argument("--list", dest="list_turns", action="store_true", help="List turn index for a step range")
    insp.add_argument("--from-step", type=int, help="Start step_index for --list")
    insp.add_argument("--to-step", type=int, help="End step_index for --list")
    insp.add_argument(
        "--include-reverted",
        action="store_true",
        help="Allow inspecting records from reverted/abandoned branches for manual audit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdio()
    parser = _build_cli_parser()
    ns = parser.parse_args(argv)
    mode = ns.command or "hook"

    if mode == "hook":
        state_dir = _resolve_state_dir()
        try:
            raw_in = sys.stdin.read()
            out_obj = handle_hook_stdin(raw_in)
            sys.stdout.write(json.dumps(out_obj, ensure_ascii=False))
            sys.stdout.flush()
            return 0
        except Exception as exc:  # noqa: BLE001
            _append_diag_log(state_dir, f"Hook error: {type(exc).__name__}: {exc}")
            sys.stdout.write("{}")
            sys.stdout.flush()
            return 0

    if mode == "inspect":
        try:
            result_md = run_inspect_cli(ns)
            sys.stdout.write(result_md + "\n")
            sys.stdout.flush()
            return 0
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[context-anchor inspect error] {exc}\n")
            sys.stderr.flush()
            return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

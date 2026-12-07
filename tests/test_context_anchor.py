#!/usr/bin/env python3
"""Comprehensive unit, state-machine, subprocess, and real-transcript replay tests for Context Anchor."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PLUGIN_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import context_anchor as ca  # noqa: E402


def _make_user_step(step_idx: int, text: str, created_at: str = "2026-12-06T10:00:00Z") -> dict:
    raw = (
        f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-06T18:00:00+08:00.\n</ADDITIONAL_METADATA>\n"
        "<USER_SETTINGS_CHANGE>\nModel changed.\n</USER_SETTINGS_CHANGE>"
    )
    return {
        "step_index": step_idx,
        "source": "USER_EXPLICIT",
        "type": "USER_INPUT",
        "status": "DONE",
        "created_at": created_at,
        "content": raw,
    }


def _make_model_step(
    step_idx: int,
    content: str = "",
    thinking: str = "Initial approach assumes cheaper model...",
    tool_calls: list | None = None,
    created_at: str = "2026-12-06T10:00:05Z",
) -> dict:
    d: dict = {
        "step_index": step_idx,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": created_at,
        "content": content,
        "thinking": thinking,
    }
    if tool_calls is not None:
        d["tool_calls"] = tool_calls
    return d


def _make_generic_step(step_idx: int, output: str = "tool_output " * 500) -> dict:
    return {
        "step_index": step_idx,
        "source": "MODEL",
        "type": "GENERIC",
        "status": "DONE",
        "created_at": "2026-12-06T10:00:06Z",
        "content": output,
    }


def _make_ckpt_step(
    step_idx: int,
    summary: str = "# Resuming from a compaction\nSummary...",
    created_at: str = "2026-12-06T10:05:00Z",
) -> dict:
    return {
        "step_index": step_idx,
        "source": "SYSTEM",
        "type": "CHECKPOINT",
        "status": "DONE",
        "created_at": created_at,
        "content": summary,
    }


def _make_host_wrapped_sysmsg(
    step_idx: int,
    inner_msg: str,
    with_hook_header: bool = True,
) -> dict:
    prefix = (
        "The following system message was injected by a PreInvocation hook:\n"
        if with_hook_header
        else ""
    )
    wrapped = (
        "The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
        "It is provided by the system as important information to pay attention to.\n\n"
        f"<SYSTEM_MESSAGE>\n{prefix}{inner_msg}\n</SYSTEM_MESSAGE>"
    )
    return {
        "step_index": step_idx,
        "source": "SYSTEM_SDK",
        "type": "SYSTEM_MESSAGE",
        "status": "DONE",
        "created_at": "2026-12-06T10:05:02Z",
        "content": wrapped,
    }


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_varint_field(field_no: int, val: int) -> bytes:
    return _encode_varint((field_no << 3) | 0) + _encode_varint(val)


def _pb_bytes_field(field_no: int, data: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(data)) + data


def _make_db_user_row(idx: int, text: str, ts_sec: int = 1796293856) -> tuple:
    ts_msg = _pb_varint_field(1, ts_sec)
    meta = _pb_bytes_field(1, ts_msg) + _pb_varint_field(3, 4)  # source=4 (USER_EXPLICIT)
    user_sub = _pb_bytes_field(2, text.encode("utf-8"))
    payload = _pb_varint_field(1, 14) + _pb_bytes_field(5, meta) + _pb_bytes_field(19, user_sub)
    return (idx, 14, 0, meta, payload)


def _make_db_model_row(idx: int, response_text: str, thinking: str = "Summary...", ts_sec: int = 1796293857) -> tuple:
    ts_msg = _pb_varint_field(1, ts_sec)
    meta = _pb_bytes_field(1, ts_msg) + _pb_varint_field(3, 2)  # source=2 (MODEL)
    plan_sub = _pb_bytes_field(1, response_text.encode("utf-8")) + _pb_bytes_field(3, thinking.encode("utf-8"))
    payload = _pb_varint_field(1, 15) + _pb_bytes_field(5, meta) + _pb_bytes_field(20, plan_sub)
    return (idx, 15, 0, meta, payload)


def _write_conv_db(
    db_path: Path,
    rows: list[tuple],
    parent_cids: list[str] | None = None,
    trajectory_type: int | None = None,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("DROP TABLE IF EXISTS steps")
        conn.execute(
            "CREATE TABLE steps ("
            "idx INTEGER PRIMARY KEY, step_type INTEGER, step_format INTEGER, metadata BLOB, step_payload BLOB)"
        )
        conn.executemany("INSERT INTO steps VALUES (?, ?, ?, ?, ?)", rows)
        if parent_cids is not None:
            conn.execute("DROP TABLE IF EXISTS parent_references")
            conn.execute("CREATE TABLE parent_references (idx INTEGER PRIMARY KEY, data BLOB)")
            pr_rows = [
                (idx, _pb_bytes_field(6, pcid.encode("utf-8")))
                for idx, pcid in enumerate(parent_cids)
            ]
            conn.executemany("INSERT INTO parent_references VALUES (?, ?)", pr_rows)
        if trajectory_type is not None:
            conn.execute("DROP TABLE IF EXISTS trajectory_meta")
            conn.execute("CREATE TABLE trajectory_meta (trajectory_type INTEGER)")
            conn.execute("INSERT INTO trajectory_meta VALUES (?)", (trajectory_type,))
        conn.commit()
    finally:
        conn.close()


def _write_logs(logs_dir: Path, steps: list[dict]) -> tuple[Path, Path]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    compact_p = logs_dir / "transcript.jsonl"
    full_p = logs_dir / "transcript_full.jsonl"
    lines = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in steps)
    compact_p.write_text(lines, encoding="utf-8")
    full_p.write_text(lines, encoding="utf-8")
    return compact_p, full_p


class ContextAnchorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state_dir = self.root / "plugin_data"
        os.environ["CONTEXT_ANCHOR_STATE_DIR"] = str(self.state_dir)

    def tearDown(self) -> None:
        os.environ.pop("CONTEXT_ANCHOR_STATE_DIR", None)
        os.environ.pop("CONTEXT_ANCHOR_MAX_CHARS", None)
        self.tmp.cleanup()

    def _call_hook(
        self,
        cid: str,
        compact_path: Path,
        invocation_num: int = 0,
        initial_num_steps: int | None = None,
        last_user_input: str | None = None,
    ) -> dict:
        payload: dict = {
            "hookEventName": "PreInvocation",
            "conversationId": cid,
            "transcriptPath": str(compact_path),
            "invocationNum": invocation_num,
        }
        if initial_num_steps is not None:
            payload["initialNumSteps"] = initial_num_steps
        if last_user_input is not None:
            payload["lastUserInput"] = last_user_input
        return ca.handle_hook_stdin(json.dumps(payload, ensure_ascii=False))

    def test_lifecycle_fast_path_injection_and_dedup(self) -> None:
        cid = "conv-lifecycle-001"
        logs_dir = self.root / "brain" / cid / ".system_generated" / "logs"
        steps = [
            _make_user_step(0, "我们需要讨论缓存一致性方案，包含 <tag>保留内部XML</tag>。"),
            _make_model_step(
                1,
                content="",
                thinking="SECRET_THINKING_SHOULD_NEVER_APPEAR",
                tool_calls=[{"name": "read_file", "args": {"Path": "big_secret_arg" * 50}}],
            ),
            _make_generic_step(2, "GIANT_TOOL_OUTPUT_NOISE_" * 200),
            _make_model_step(
                3,
                content="### 方案对比\n1. **方案一**：读写锁。\n2. **方案二**：多版本快照。",
                thinking="ANOTHER_THINKING_SUMMARY",
            ),
        ]
        compact_p, full_p = _write_logs(logs_dir, steps)

        # Before compaction: returns {}
        res1 = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=4)
        self.assertEqual(res1, {})

        # Append another non-checkpoint step -> fast path returns {}
        steps.append(_make_user_step(4, "我倾向方案二，详细说说边界。"))
        _write_logs(logs_dir, steps)
        res2 = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=5)
        self.assertEqual(res2, {})

        # Append CHECKPOINT -> hook injects recovery message
        steps.append(_make_ckpt_step(5))
        _write_logs(logs_dir, steps)
        res3 = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=5)
        self.assertIn("injectSteps", res3)
        injected_text = res3["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("<tag>保留内部XML</tag>", injected_text)
        self.assertIn("多版本快照", injected_text)
        self.assertNotIn("ADDITIONAL_METADATA", injected_text)
        self.assertNotIn("SECRET_THINKING_SHOULD_NEVER_APPEAR", injected_text)
        self.assertNotIn("ANOTHER_THINKING_SUMMARY", injected_text)
        self.assertNotIn("GIANT_TOOL_OUTPUT_NOISE_", injected_text)
        self.assertNotIn("big_secret_arg", injected_text)

        # Back-to-back invocationNum=1 in same turn BEFORE disk flush -> suppressed by pendingDelivery
        res_same_turn = self._call_hook(cid, compact_p, invocation_num=1, initial_num_steps=5)
        self.assertEqual(res_same_turn, {})

        # Simulate user CANCELLING before host persisted the injected message, then starting a new turn invocationNum=0
        res_after_cancel = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=6)
        self.assertIn("injectSteps", res_after_cancel)
        injected_text_2 = res_after_cancel["injectSteps"][0]["systemMessage"]["systemMessage"]

        # Now host persists the wrapped SYSTEM_MESSAGE into logs
        steps.append(_make_host_wrapped_sysmsg(6, injected_text_2))
        steps.append(_make_model_step(7, content="继续讨论方案二的快照回收边界。"))
        _write_logs(logs_dir, steps)

        # Subsequent turn -> sees in-trajectory marker inside <SYSTEM_MESSAGE>, returns {}
        res_delivered = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=8)
        self.assertEqual(res_delivered, {})

    def test_all_rollback_and_reedit_positions(self) -> None:
        cid = "conv-rollback-002"
        logs_dir = self.root / "brain" / cid / ".system_generated" / "logs"
        steps = [
            _make_user_step(0, "初始议题：设计分布式锁。"),
            _make_model_step(1, content="已提供 Redis 与 Etcd 两种方案。"),
            _make_user_step(2, "旧分支提问：采用 Redis Redlock。", created_at="2026-12-06T11:00:00Z"),
            _make_ckpt_step(3, summary="Old checkpoint", created_at="2026-12-06T11:00:01Z"),
        ]
        compact_p, _ = _write_logs(logs_dir, steps)
        res_init = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=4)
        self.assertIn("injectSteps", res_init)
        old_injected = res_init["injectSteps"][0]["systemMessage"]["systemMessage"]

        steps.append(_make_host_wrapped_sysmsg(4, old_injected))
        steps.append(_make_model_step(5, content="旧分支回答：Redlock 细节。"))
        _write_logs(logs_dir, steps)

        # Case 1A: Un-flushed in-memory rollback BEFORE checkpoint (initialNumSteps=2 while disk still has 0..5)
        res_unflushed_rb = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=2)
        self.assertEqual(res_unflushed_rb, {})

        # Case 3: Rollback AFTER checkpoint (3), dropping recovery (4): user re-edits step 4 user prompt
        steps_rb_mid = list(steps) + [
            _make_user_step(4, "压缩后重编辑首条提问", created_at="2026-12-06T11:02:00Z")
        ]
        _write_logs(logs_dir, steps_rb_mid)
        res_rb_mid = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=5)
        self.assertIn("injectSteps", res_rb_mid)

        # Case 1B: Flushed rollback BEFORE checkpoint (step 2 re-edited -> new step 3 CHECKPOINT at same step_index=3!)
        steps_rb_pre = list(steps) + [
            _make_user_step(2, "新分支提问：改用 Etcd Lease 方案。", created_at="2026-12-06T11:05:00Z"),
            _make_ckpt_step(3, summary="New checkpoint after edit", created_at="2026-12-06T11:05:01Z"),
        ]
        _write_logs(logs_dir, steps_rb_pre)
        res_rb_pre = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=4)
        self.assertIn("injectSteps", res_rb_pre)
        new_injected = res_rb_pre["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("改用 Etcd Lease 方案", new_injected)
        self.assertNotIn("旧分支提问：采用 Redis Redlock", new_injected)
        self.assertNotIn("旧分支回答：Redlock 细节", new_injected)

        # Test inspect rejects reverted branch record from step 5
        parser = ca._build_cli_parser()
        ns_rev = parser.parse_args(
            ["inspect", "--transcript-path", str(logs_dir / "transcript_full.jsonl"), "--step", "5"]
        )
        with self.assertRaises(LookupError):
            ca.run_inspect_cli(ns_rev)

        # With --include-reverted, audit lookup succeeds
        ns_audit = parser.parse_args(
            [
                "inspect",
                "--transcript-path",
                str(logs_dir / "transcript_full.jsonl"),
                "--step",
                "5",
                "--include-reverted",
            ]
        )
        audit_out = ca.run_inspect_cli(ns_audit)
        self.assertIn("Redlock 细节", audit_out)

    def test_subagent_excluded_and_forked_main_supported(self) -> None:
        # 1. Subagent via SQLite conversation_summaries.db
        brain_parent = self.root / "agy_app"
        db_p = brain_parent / "conversation_summaries.db"
        brain_parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_p))
        conn.execute(
            "CREATE TABLE conversation_summaries ("
            "conversation_id TEXT PRIMARY KEY, nesting_depth INTEGER, agent_name TEXT, parent_conversation_id TEXT)"
        )
        conn.execute(
            "INSERT INTO conversation_summaries VALUES ('sub-001', 1, 'browser', 'main-001')"
        )
        conn.commit()
        conn.close()

        sub_logs = brain_parent / "brain" / "sub-001" / ".system_generated" / "logs"
        sub_steps = [
            _make_host_wrapped_sysmsg(0, "[Message] sender=main-001 content=Subagent task"),
            _make_model_step(1, content="Subagent working"),
            _make_ckpt_step(2),
        ]
        sub_compact, _ = _write_logs(sub_logs, sub_steps)
        self.assertEqual(self._call_hook("sub-001", sub_compact, invocation_num=0, initial_num_steps=3), {})

        # 2. Forked main session starting at step=512 with USER_EXPLICIT
        fork_logs = brain_parent / "brain" / "fork-512" / ".system_generated" / "logs"
        fork_steps = [
            _make_user_step(512, "从旧会话分叉后继续讨论架构。"),
            _make_model_step(513, content="好的，基于分叉点继续。"),
            _make_ckpt_step(514),
        ]
        fork_compact, _ = _write_logs(fork_logs, fork_steps)
        fork_res = self._call_hook("fork-512", fork_compact, invocation_num=0, initial_num_steps=515)
        self.assertIn("injectSteps", fork_res)
        fork_msg = fork_res["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("step=512", fork_msg)

    def test_three_zone_budget_fence_parsing_and_archive(self) -> None:
        os.environ["CONTEXT_ANCHOR_MAX_CHARS"] = "28000"
        cid = "conv-budget-003"
        logs_dir = self.root / "brain" / cid / ".system_generated" / "logs"
        steps: list[dict] = []
        step_no = 0
        for turn_idx in range(1, 160):
            u_txt = (
                "采用第二种方案，但去掉自动续答。"
                if turn_idx == 60
                else f"第 {turn_idx} 轮讨论：评估模块 {turn_idx} 的吞吐与状态同步约束。"
            )
            steps.append(_make_user_step(step_no, u_txt))
            step_no += 1
            a_txt = (
                f"## 第 {turn_idx} 轮分析标题\n\n"
                f"首段概述第 {turn_idx} 轮前提。\n\n"
                f"1. **候选方案一**：同步复制，延迟较高。\n"
                f"2. **候选方案二**：异步日志加本地校验。\n\n"
                "```python\n"
                f"# Turn_{turn_idx}_代码注释假标题\n"
                f"1. Turn_{turn_idx}_代码假列表\n"
                "def run(): pass\n"
                "```\n\n"
                + ("展开推导细节文本。" * 60)
                + f"\n\n第 {turn_idx} 轮结尾段落。"
            )
            steps.append(_make_model_step(step_no, content=a_txt))
            step_no += 1

        # Add one huge recent message exceeding single message cap
        steps.append(_make_user_step(step_no, "超长近期提问前缀_" + ("X" * 30000) + "_超长近期提问后缀"))
        step_no += 1
        steps.append(_make_model_step(step_no, content="针对超长提问的最新结论回复。"))
        step_no += 1
        steps.append(_make_ckpt_step(step_no))

        compact_p, full_p = _write_logs(logs_dir, steps)
        res = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=step_no + 1)
        self.assertIn("injectSteps", res)
        chunks = [s["systemMessage"]["systemMessage"] for s in res["injectSteps"]]
        for ch in chunks:
            self.assertLessEqual(len(ch.encode("utf-8")), ca.MAX_SINGLE_STEP_UTF8_BYTES)
        joined_msg = "\n".join(chunks)
        # Single unsplit assembled message obeys 28,000-char cap; multi-part adds only small continuation headers
        self.assertLessEqual(len(joined_msg), 28000 + 400 * len(chunks))
        self.assertNotIn("Turn_60_代码注释假标题", joined_msg)
        self.assertNotIn("Turn_60_代码假列表", joined_msg)
        self.assertIn("针对超长提问的最新结论回复。", joined_msg)
        self.assertIn("Range Archive", joined_msg)

        # Verify partial vs complete multi-chunk persistence detection
        if len(chunks) >= 2:
            partial_steps = list(steps) + [_make_host_wrapped_sysmsg(step_no + 1, chunks[0])]
            _write_logs(logs_dir, partial_steps)
            res_partial_chunk = self._call_hook(
                cid, compact_p, invocation_num=0, initial_num_steps=step_no + 2
            )
            self.assertIn("injectSteps", res_partial_chunk)

            complete_steps = list(steps) + [
                _make_host_wrapped_sysmsg(step_no + 1 + idx, ch)
                for idx, ch in enumerate(chunks)
            ]
            _write_logs(logs_dir, complete_steps)
            res_complete_chunk = self._call_hook(
                cid, compact_p, invocation_num=0, initial_num_steps=step_no + 1 + len(chunks)
            )
            self.assertEqual(res_complete_chunk, {})

        # Also test Tier 1 middle excerpt mode (22 turns ~19k chars with 16k budget -> Tier 1 fits)
        os.environ["CONTEXT_ANCHOR_MAX_CHARS"] = "16000"
        cid_t1 = "conv-budget-tier1"
        logs_t1 = self.root / "brain" / cid_t1 / ".system_generated" / "logs"
        steps_t1 = steps[:44] + [_make_ckpt_step(44)]
        cp_t1, _ = _write_logs(logs_t1, steps_t1)
        res_t1 = self._call_hook(cid_t1, cp_t1, invocation_num=0, initial_num_steps=45)
        msg_t1 = res_t1["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertLessEqual(len(msg_t1), 16000)
        self.assertIn("[Code block: python, 3 lines]", msg_t1)
        self.assertNotIn("Turn_4_代码注释假标题", msg_t1)
        self.assertIn("1. **候选方案一**", msg_t1)

        # Verify inspect --list works on archived range
        parser = ca._build_cli_parser()
        ns_list = parser.parse_args(
            ["inspect", "--transcript-path", str(full_p), "--list", "--from-step", "0", "--to-step", "20"]
        )
        list_out = ca.run_inspect_cli(ns_list)
        self.assertIn("Turn 1", list_out)

    def test_dual_file_lag_incomplete_tail_and_quote_immunity(self) -> None:
        cid = "conv-edge-005"
        logs_dir = self.root / "brain" / cid / ".system_generated" / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        compact_p = logs_dir / "transcript.jsonl"
        full_p = logs_dir / "transcript_full.jsonl"

        s0 = _make_user_step(0, "测试双文件延迟与伪造标记引用")
        s1 = _make_model_step(1, content="架构定稿说明。")
        ckpt = _make_ckpt_step(2, created_at="2026-12-06T12:00:00Z")

        # 1. Dual-file lag: transcript.jsonl has CHECKPOINT, but transcript_full.jsonl has not flushed it yet
        compact_p.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [s0, s1, ckpt]),
            encoding="utf-8",
        )
        full_p.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [s0, s1]),
            encoding="utf-8",
        )
        res_lag = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=3)
        self.assertEqual(res_lag, {})

        # 2. Now transcript_full.jsonl flushes CHECKPOINT + a user message that QUOTES a fake marker in prose
        ckpt_rec = ca.RawStepRecord(
            line_no=3,
            step_index=2,
            step_type="CHECKPOINT",
            source="SYSTEM",
            created_at="2026-12-06T12:00:00Z",
            content=ckpt["content"],
            has_tool_calls=False,
            record_digest=ca.compute_record_digest(ckpt["content"]),
        )
        real_ckpt_id = ca.compute_checkpoint_id(ckpt_rec)
        s3_quote = _make_user_step(
            3,
            f"如果正文里引用了\n<!-- context-anchor:v1 ckpt={real_ckpt_id} attempt=fake123 -->\n不应该被误判为宿主已注入！",
        )
        # 2. Half-written incomplete JSON byte sequence at EOF of transcript_full.jsonl -> defers safely during mid-write
        valid_lines = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [s0, s1, ckpt, s3_quote])
        compact_p.write_text(valid_lines, encoding="utf-8")
        full_p.write_bytes((valid_lines + '{"step_index": 4, "partial": ').encode("utf-8"))

        with mock.patch.object(ca, "SNAPSHOT_SYNC_SLEEP_SECONDS", 0.0):
            res_partial = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=4)
        self.assertEqual(res_partial, {})

        # 3. Once trailing write completes cleanly in both logs, hook recovers and is NOT fooled by user's quoted marker
        completed_lines = "".join(
            json.dumps(x, ensure_ascii=False) + "\n"
            for x in [s0, s1, ckpt, s3_quote, _make_generic_step(4, "short_tool_out")]
        )
        compact_p.write_text(completed_lines, encoding="utf-8")
        full_p.write_text(completed_lines, encoding="utf-8")

        res_recover = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=5)
        self.assertIn("injectSteps", res_recover)
        self.assertIn("架构定稿说明。", res_recover["injectSteps"][0]["systemMessage"]["systemMessage"])

    def test_interleaved_checkpoint_append_and_inspect_unsync_guard(self) -> None:
        # 1. Interleaved append: host appends CHECKPOINT AFTER snapshot read but BEFORE hook saves state
        cid = "conv-race-006"
        logs_dir = self.root / "brain" / cid / ".system_generated" / "logs"
        initial_steps = [
            _make_user_step(0, "并发交错测试：初始讨论消息"),
            _make_model_step(1, content="并发交错测试：模型第一轮正式结论"),
        ]
        compact_p, full_p = _write_logs(logs_dir, initial_steps)
        initial_byte_size = compact_p.stat().st_size

        orig_loader = ca.load_synchronized_transcript_snapshot

        def _interleaving_loader(entry_path: Path, *args, **kwargs):
            snap = orig_loader(entry_path, *args, **kwargs)
            # Simulate host appending CHECKPOINT concurrently before state save
            appended = initial_steps + [_make_ckpt_step(2, created_at="2026-12-06T13:00:00Z")]
            _write_logs(logs_dir, appended)
            return snap

        with mock.patch.object(ca, "load_synchronized_transcript_snapshot", side_effect=_interleaving_loader):
            res_first = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=2)
        self.assertEqual(res_first, {})

        # Verify saved cursor did NOT jump past initial_byte_size (did not skip the concurrently appended CHECKPOINT)
        conv_key = ca._safe_conv_key(cid)
        saved_state = json.loads((self.state_dir / "sessions" / f"{conv_key}.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_state["fastTail"]["compactFileSize"], initial_byte_size)

        # Next normal invocation MUST detect the appended CHECKPOINT via fast-path delta and inject recovery
        res_second = self._call_hook(cid, compact_p, invocation_num=1, initial_num_steps=2)
        self.assertIn("injectSteps", res_second)
        self.assertIn(
            "并发交错测试：模型第一轮正式结论",
            res_second["injectSteps"][0]["systemMessage"]["systemMessage"],
        )

        # 2. Unsynchronized rollback in inspect: transcript.jsonl already reverted step 1 & added CHECKPOINT,
        # while transcript_full.jsonl still holds stale reverted step 1 response
        cid2 = "conv-inspect-unsync-007"
        logs_dir2 = self.root / "brain" / cid2 / ".system_generated" / "logs"
        old_branch = [
            _make_user_step(0, "第一轮"),
            _make_user_step(1, "旧分支提问", created_at="2026-12-06T13:10:00Z"),
            _make_model_step(2, content="已被撤销的旧分支模型回复", created_at="2026-12-06T13:10:05Z"),
        ]
        cp2, fp2 = _write_logs(logs_dir2, old_branch)
        old_digest = ca.compute_record_digest("已被撤销的旧分支模型回复")

        # Update ONLY transcript.jsonl with rollback at step 1 + new CHECKPOINT at step 2
        reverted_compact = old_branch + [
            _make_user_step(1, "重编辑后的新提问", created_at="2026-12-06T13:12:00Z"),
            _make_ckpt_step(2, created_at="2026-12-06T13:12:01Z"),
        ]
        cp2.write_text(
            "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in reverted_compact),
            encoding="utf-8",
        )

        parser = ca._build_cli_parser()
        ns_unsync = parser.parse_args(
            ["inspect", "--transcript-path", str(fp2), "--step", "2", "--digest", old_digest]
        )
        with mock.patch.object(ca, "SNAPSHOT_SYNC_SLEEP_SECONDS", 0.0):
            with self.assertRaises(RuntimeError):
                ca.run_inspect_cli(ns_unsync)

    def test_hermetic_multi_compaction_fixture_replay(self) -> None:
        """Self-contained multi-checkpoint + rollback replay test independent of host ~/.gemini files."""
        cid = "conv-hermetic-replay-008"
        logs_dir = self.root / "brain" / cid / ".system_generated" / "logs"
        steps: list[dict] = []
        s = 0
        for i in range(1, 8):
            steps.append(_make_user_step(s, f"阶段一第 {i} 轮设计约束与边界条件。"))
            s += 1
            steps.append(_make_model_step(s, content=f"### 阶段一第 {i} 轮结论\n采用确定性快照游标。"))
            s += 1
        ckpt1 = _make_ckpt_step(s, summary="Checkpoint #1", created_at="2026-12-06T14:00:00Z")
        steps.append(ckpt1)
        s += 1
        # Simulate first recovery message persisted, then a reverted branch, then Checkpoint #2
        steps.append(_make_host_wrapped_sysmsg(s, "<!-- context-anchor:v1 ckpt=old attempt=a1 -->\nOld recovery"))
        s += 1
        abandoned_step = s
        steps.append(_make_user_step(s, "将被撤销的误操作分支", created_at="2026-12-06T14:05:00Z"))
        s += 1
        steps.append(_make_model_step(s, content="将被撤销的旧回复", created_at="2026-12-06T14:05:05Z"))
        # Rollback to abandoned_step
        s = abandoned_step
        steps.append(_make_user_step(s, "阶段二正式推进：验证多次压缩不累加历史恢复包。", created_at="2026-12-06T14:06:00Z"))
        s += 1
        steps.append(_make_model_step(s, content="阶段二确认：历史 SYSTEM_MESSAGE 自动排除。"))
        s += 1
        steps.append(_make_ckpt_step(s, summary="Checkpoint #2", created_at="2026-12-06T14:10:00Z"))

        compact_p, _ = _write_logs(logs_dir, steps)
        res = self._call_hook(cid, compact_p, invocation_num=0, initial_num_steps=s + 1)
        self.assertIn("injectSteps", res)
        msg = res["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("阶段一第 1 轮设计约束", msg)
        self.assertIn("阶段二确认：历史 SYSTEM_MESSAGE 自动排除", msg)
        self.assertNotIn("将被撤销的误操作分支", msg)
        self.assertNotIn("Old recovery", msg)
        self.assertLessEqual(len(msg), ca.MAX_TOTAL_CHARS_DEFAULT)

    def test_fork_inherited_db_snapshot_rollback_and_fallback(self) -> None:
        app_root = self.root / "fork_app"
        cid = "fork-child-009"
        db_path = app_root / "conversations" / f"{cid}.db"
        logs_dir = app_root / "brain" / cid / ".system_generated" / "logs"

        # Build conversations/<cid>.db with inherited steps 0..3, boundary step 4 (type 101), and overlap steps 5..6
        db_rows = [
            _make_db_user_row(0, "第一代根会话提问：确立系统总体一致性边界。"),
            _make_db_model_row(1, "第一代根会话回复：采用单写者状态机。", thinking="DB_THINKING_MUST_NOT_LEAK"),
            _make_db_user_row(2, "第二代分叉前提问：补充快照校验规则。"),
            _make_db_model_row(3, "第二代分叉前回复：重叠区间精确比对。"),
            (4, 101, 0, b"", b""),  # fork / side-question structural boundary step
            _make_db_user_row(5, "分叉后首条提问：验证多代继承拼接。"),
            _make_db_model_row(6, "分叉后首条回复：已完成多代拼接。"),
        ]
        _write_conv_db(db_path, db_rows)

        # 1. Normal forked session hitting CHECKPOINT at step 7
        local_steps = [
            _make_user_step(5, "分叉后首条提问：验证多代继承拼接。"),
            _make_model_step(6, content="分叉后首条回复：已完成多代拼接。"),
            _make_ckpt_step(7, created_at="2026-12-07T02:00:00Z"),
        ]
        cp, fp = _write_logs(logs_dir, local_steps)
        res = self._call_hook(cid, cp, invocation_num=0, initial_num_steps=8)
        self.assertIn("injectSteps", res)
        msg = res["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("第一代根会话提问：确立系统总体一致性边界。", msg)
        self.assertIn("第二代分叉前回复：重叠区间精确比对。", msg)
        self.assertIn("分叉后首条回复：已完成多代拼接。", msg)
        self.assertIn("Inherited lineage note", msg)
        self.assertNotIn("earlier history is unavailable", msg)
        self.assertNotIn("DB_THINKING_MUST_NOT_LEAK", msg)

        # 2. Cross-fork inspect lookup on inherited step=0 & short digest rejection
        parser = ca._build_cli_parser()
        d0 = ca.compute_record_digest("第一代根会话提问：确立系统总体一致性边界。")
        ns_ok = parser.parse_args(
            ["inspect", "--transcript-path", str(fp), "--conversation-id", cid, "--step", "0", "--digest", d0]
        )
        insp_out = ca.run_inspect_cli(ns_ok)
        self.assertIn("确立系统总体一致性边界", insp_out)

        ns_short = parser.parse_args(
            ["inspect", "--transcript-path", str(fp), "--conversation-id", cid, "--step", "0", "--digest", "ab"]
        )
        with self.assertRaises(ValueError):
            ca.run_inspect_cli(ns_short)

        # 3. Immediate /compact right after /fork (L1 is CHECKPOINT at step=5, zero local pre-ckpt steps!)
        cid_imm = "fork-imm-010"
        _write_conv_db(app_root / "conversations" / f"{cid_imm}.db", db_rows[:5])
        imm_logs = app_root / "brain" / cid_imm / ".system_generated" / "logs"
        imm_cp, _ = _write_logs(
            imm_logs,
            [
                _make_ckpt_step(5, created_at="2026-12-07T02:05:00Z"),
                _make_user_step(6, "刚分叉先压缩再提问"),
            ],
        )
        res_imm = self._call_hook(cid_imm, imm_cp, invocation_num=0, initial_num_steps=7)
        self.assertIn("injectSteps", res_imm)
        self.assertIn(
            "第二代分叉前回复：重叠区间精确比对。",
            res_imm["injectSteps"][0]["systemMessage"]["systemMessage"],
        )

        # 4. Child rolls back INTO inherited range (re-editing step=2 inside forked child!)
        rb_into_inh = local_steps + [
            _make_user_step(2, "子会话回退重编辑继承区的第2步", created_at="2026-12-07T02:10:00Z"),
            _make_ckpt_step(3, created_at="2026-12-07T02:10:01Z"),
        ]
        # Update step=2 in db to match host rollback behavior as well
        db_rows_rb = [
            db_rows[0],
            db_rows[1],
            _make_db_user_row(2, "子会话回退重编辑继承区的第2步"),
        ]
        _write_conv_db(db_path, db_rows_rb)
        _write_logs(logs_dir, rb_into_inh)
        res_rb_inh = self._call_hook(cid, cp, invocation_num=0, initial_num_steps=4)
        msg_rb_inh = res_rb_inh["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("第一代根会话提问", msg_rb_inh)
        self.assertIn("子会话回退重编辑继承区的第2步", msg_rb_inh)
        self.assertNotIn("第二代分叉前提问：补充快照校验规则", msg_rb_inh)
        self.assertNotIn("分叉后首条提问", msg_rb_inh)

        # 5. Overlap mismatch / incompatible db format -> falls back safely to local log with explicit gap notice
        cid_bad = "fork-bad-db-011"
        bad_db = app_root / "conversations" / f"{cid_bad}.db"
        _write_conv_db(
            bad_db,
            [
                _make_db_user_row(0, "不可信的外部篡改记录"),
                _make_db_user_row(5, "与本地日志不一致的重叠内容"),
            ],
        )
        bad_logs = app_root / "brain" / cid_bad / ".system_generated" / "logs"
        bad_cp, bad_fp = _write_logs(bad_logs, local_steps)
        res_bad = self._call_hook(cid_bad, bad_cp, invocation_num=0, initial_num_steps=8)
        msg_bad = res_bad["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertNotIn("不可信的外部篡改记录", msg_bad)
        self.assertIn("earlier history is unavailable", msg_bad)
        ns_gap = parser.parse_args(
            ["inspect", "--transcript-path", str(bad_fp), "--conversation-id", cid_bad, "--step", "0"]
        )
        with self.assertRaises(LookupError):
            ca.run_inspect_cli(ns_gap)

        # 6. Special URI characters (# and %) in app_data_dir + transient busy during classification probe + WAL snapshot isolation
        special_root = self.root / "app#hash%25pct dir"
        cid_busy = "fork-busy-probe-012"
        busy_db = special_root / "conversations" / f"{cid_busy}.db"
        _write_conv_db(busy_db, db_rows[:5])
        # Enable WAL mode so we can also test repeatable-read snapshot isolation
        wconn = sqlite3.connect(str(busy_db))
        try:
            wconn.execute("PRAGMA journal_mode=WAL")
            wconn.commit()
        finally:
            wconn.close()

        busy_logs = special_root / "brain" / cid_busy / ".system_generated" / "logs"
        # Only CHECKPOINT at step=5 (no local USER_EXPLICIT yet -> classification must probe inherited db!)
        busy_cp, _ = _write_logs(busy_logs, [_make_ckpt_step(5, created_at="2026-12-07T02:20:00Z")])

        busy_view = ca.UnifiedHistoryView(
            records=[],
            has_history_gap=True,
            earliest_available_step=5,
            inherited_steps_loaded=0,
            is_transient_busy=True,
        )
        with mock.patch.object(ca, "resolve_unified_active_history", return_value=busy_view):
            res_busy = self._call_hook(cid_busy, busy_cp, invocation_num=0, initial_num_steps=6)
        self.assertEqual(res_busy, {})

        # Next invocation with NO log changes must NOT skip recovery via fast-path; once busy clears, it recovers!
        res_unblocked = self._call_hook(cid_busy, busy_cp, invocation_num=1, initial_num_steps=6)
        self.assertIn("injectSteps", res_unblocked)
        self.assertIn(
            "第一代根会话提问：确立系统总体一致性边界。",
            res_unblocked["injectSteps"][0]["systemMessage"]["systemMessage"],
        )

        # 7. WAL repeatable-read transaction isolation: concurrent writer mutates inherited + overlap rows mid-read
        cid_wal = "fork-wal-snap-013"
        wal_db = special_root / "conversations" / f"{cid_wal}.db"
        _write_conv_db(wal_db, db_rows)
        w_init = sqlite3.connect(str(wal_db))
        try:
            w_init.execute("PRAGMA journal_mode=WAL")
            w_init.commit()
        finally:
            w_init.close()
        wal_logs = special_root / "brain" / cid_wal / ".system_generated" / "logs"
        wal_cp, _ = _write_logs(wal_logs, local_steps)
        local_snap = ca.read_log_file_snapshot(wal_logs / "transcript_full.jsonl")

        orig_decode = ca._decode_db_dialogue_step
        mutated_once = {"done": False}

        def _mutating_decode(idx: int, *args, **kwargs):
            res_dec = orig_decode(idx, *args, **kwargs)
            # Right after overlap check on idx=5 succeeds, concurrent writer commits new branch to WAL
            if idx == 5 and not mutated_once["done"]:
                mutated_once["done"] = True
                wc = sqlite3.connect(str(wal_db))
                try:
                    new_r0 = _make_db_user_row(0, "并发新事务篡改后的第0步文本")
                    new_r5 = _make_db_user_row(5, "并发新事务篡改后的第5步文本")
                    wc.execute(
                        "UPDATE steps SET metadata=?, step_payload=? WHERE idx=0",
                        (new_r0[3], new_r0[4]),
                    )
                    wc.execute(
                        "UPDATE steps SET metadata=?, step_payload=? WHERE idx=5",
                        (new_r5[3], new_r5[4]),
                    )
                    wc.commit()
                finally:
                    wc.close()
            return res_dec

        with mock.patch.object(ca, "_decode_db_dialogue_step", side_effect=_mutating_decode):
            unified_wal = ca.resolve_unified_active_history(
                conversation_id=cid_wal,
                transcript_path=wal_cp,
                target_local_slice=local_snap.active_stack[:2],
                full_local_active_stack=local_snap.active_stack,
            )
        self.assertTrue(mutated_once["done"])
        self.assertFalse(unified_wal.has_history_gap)
        # Pinned BEGIN read transaction must still return the consistent pre-mutation idx=0 text!
        self.assertEqual(unified_wal.records[0].content, "第一代根会话提问：确立系统总体一致性边界。")

    def test_host_hook_header_fork_uuid_rewrite_and_compact_turn_skip(self) -> None:
        """Regression test covering:
        1. Same-turn pendingDelivery deduplication beyond 90s + host PreInvocation attribution header;
        2. Host /fork global parent->child UUID substitution inside <summary>, overlap steps, and legacy markers;
        3. Skipping recovery injection on /compact command turns (both flushed and unflushed) + excluding /compact from turns;
        4. Unflushed turn-start rollback across /compact-only and SYSTEM_MESSAGE-only interrupted turns."""
        import hashlib

        app_root = self.root / "fork_uuid_app"
        parent_cid = "aaaaaaaa-1111-4111-8111-111111111111"
        child_cid = "bbbbbbbb-2222-4222-8222-222222222222"

        parent_logs = app_root / "brain" / parent_cid / ".system_generated" / "logs"
        parent_summary = (
            "# Resuming from a compaction\n\n"
            "<summary>\n"
            "## 1. Task Overview\n"
            f"- **Current Conversation ID**: `{parent_cid}`\n"
            f"- **Artifact**: `file:///C:/Users/test/brain/{parent_cid}/plan.md`\n"
            "</summary>\n"
        )
        reply_with_uuid = f"方案文档已写入 [plan.md](file:///C:/Users/test/brain/{parent_cid}/plan.md)。"
        legacy_raw_reply_digest = hashlib.sha256(reply_with_uuid.encode("utf-8")).hexdigest()[:12]

        parent_steps = [
            _make_user_step(0, "初始架构议题：验证跨分叉压缩恢复一致性。"),
            _make_model_step(1, content=reply_with_uuid),
            _make_user_step(2, "/compact ", created_at="2026-12-07T09:59:36Z"),
            _make_ckpt_step(3, summary=parent_summary, created_at="2026-12-07T09:59:36Z"),
            _make_user_step(4, "压缩后第一轮正常提问。"),
        ]
        p_cp, _ = _write_logs(parent_logs, parent_steps)

        # 1. Parent recovers step=3; same-turn invocationNum=1 even 400s later (>90s) must NOT re-inject
        res_p = self._call_hook(
            parent_cid, p_cp, invocation_num=0, initial_num_steps=5, last_user_input="压缩后第一轮正常提问。"
        )
        self.assertIn("injectSteps", res_p)
        p_injected = "\n".join(s["systemMessage"]["systemMessage"] for s in res_p["injectSteps"])
        self.assertIn("初始架构议题", p_injected)
        # /compact command must NOT appear as a recovered dialogue turn
        self.assertNotIn("/compact", p_injected)

        real_time = time.time()
        with mock.patch.object(ca.time, "time", return_value=real_time + 400.0):
            res_p_long_tool = self._call_hook(
                parent_cid, p_cp, invocation_num=1, initial_num_steps=5, last_user_input="压缩后第一轮正常提问。"
            )
        self.assertEqual(res_p_long_tool, {})

        # Simulate legacy pre-UUID-normalization marker persisted in parent trajectory before /fork
        legacy_full_hash = hashlib.sha256(parent_summary.encode("utf-8")).hexdigest()[:16]
        legacy_marker_msg = (
            f"<!-- context-anchor:v1 ckpt=3:2026-12-07T09:59:36Z:{legacy_full_hash} attempt=leg123456789 -->\n"
            "# Pre-Compaction Active Dialogue Recovery (Historical Reference)\nLegacy content"
        )
        parent_steps.append(_make_host_wrapped_sysmsg(5, legacy_marker_msg, with_hook_header=True))
        parent_steps.append(_make_model_step(6, content=f"已完成梳理，详见 conversation://{parent_cid}。"))
        _write_logs(parent_logs, parent_steps)

        # 2. Simulate host /fork: SQLite DB keeps parent_cid verbatim + records parent_references,
        # while exported JSONL replaces parent_cid -> child_cid
        child_db = app_root / "conversations" / f"{child_cid}.db"
        _write_conv_db(
            child_db,
            [
                _make_db_user_row(0, "初始架构议题：验证跨分叉压缩恢复一致性。"),
                _make_db_model_row(1, reply_with_uuid),
                _make_db_user_row(4, "压缩后第一轮正常提问。"),
                _make_db_model_row(6, f"已完成梳理，详见 conversation://{parent_cid}。"),
            ],
            parent_cids=[parent_cid],
        )
        child_logs = app_root / "brain" / child_cid / ".system_generated" / "logs"
        child_logs.mkdir(parents=True, exist_ok=True)
        raw_parent_jsonl = (parent_logs / "transcript_full.jsonl").read_text(encoding="utf-8")
        rewritten_child_jsonl = raw_parent_jsonl.replace(parent_cid, child_cid)
        c_cp = child_logs / "transcript.jsonl"
        c_fp = child_logs / "transcript_full.jsonl"
        c_cp.write_text(rewritten_child_jsonl, encoding="utf-8")
        c_fp.write_text(rewritten_child_jsonl, encoding="utf-8")

        # Verify canonical compute_checkpoint_id is invariant across parent vs child conversationId rewrite,
        # while arbitrary business UUIDs remain strictly differentiated
        p_snap = ca.read_log_file_snapshot(parent_logs / "transcript_full.jsonl")
        c_snap = ca.read_log_file_snapshot(c_fp)
        self.assertEqual(
            ca.compute_checkpoint_id(p_snap.active_stack[3], conversation_id=parent_cid),
            ca.compute_checkpoint_id(c_snap.active_stack[3], conversation_id=child_cid),
        )

        # Normal question in forked child must recognize inherited step=5 recovery (even with legacy hash!) -> no duplicate injection
        child_steps_normal = [json.loads(ln) for ln in rewritten_child_jsonl.splitlines()] + [
            _make_user_step(8, "分叉后继续正常讨论新功能。")
        ]
        _write_logs(child_logs, child_steps_normal)
        res_child_normal = self._call_hook(
            child_cid, c_cp, invocation_num=0, initial_num_steps=9, last_user_input="分叉后继续正常讨论新功能。"
        )
        self.assertEqual(res_child_normal, {})

        # 3. In forked child, user submits `/compact ` (even if step=3 had NOT been recovered yet!) -> MUST return {} before compaction
        unrecovered_child_steps = [
            s for s in [json.loads(ln) for ln in rewritten_child_jsonl.splitlines()] if s["step_index"] <= 3
        ] + [_make_user_step(4, "/compact ")]
        _write_logs(child_logs, unrecovered_child_steps)
        res_compact_turn = self._call_hook(
            child_cid, c_cp, invocation_num=0, initial_num_steps=5, last_user_input="/compact "
        )
        self.assertEqual(res_compact_turn, {})

        # Once host finishes /compact and appends new CHECKPOINT (step=5), next normal prompt recovers cleanly
        unrecovered_child_steps.append(_make_ckpt_step(5, created_at="2026-12-07T10:25:00Z"))
        unrecovered_child_steps.append(_make_user_step(6, "压缩完成后的正式指令。"))
        _write_logs(child_logs, unrecovered_child_steps)
        res_after_compact = self._call_hook(
            child_cid, c_cp, invocation_num=0, initial_num_steps=7, last_user_input="压缩完成后的正式指令。"
        )
        self.assertIn("injectSteps", res_after_compact)
        recovered_after_compact = "\n".join(
            s["systemMessage"]["systemMessage"] for s in res_after_compact["injectSteps"]
        )
        self.assertIn("初始架构议题", recovered_after_compact)
        self.assertNotIn("/compact", recovered_after_compact)

        # Cross-fork overlap check (when local JSONL starts at step=4 with rewritten child_cid while DB has parent_cid)
        partial_local = [
            json.loads(json.dumps(_make_user_step(4, "压缩后第一轮正常提问。"))),
            json.loads(json.dumps(_make_model_step(6, content=f"已完成梳理，详见 conversation://{child_cid}。"))),
        ]
        partial_cp, partial_fp = _write_logs(child_logs, partial_local)
        partial_snap = ca.read_log_file_snapshot(partial_fp)
        unified_cross_uuid = ca.resolve_unified_active_history(
            conversation_id=child_cid,
            transcript_path=partial_cp,
            target_local_slice=partial_snap.active_stack,
            full_local_active_stack=partial_snap.active_stack,
        )
        self.assertFalse(unified_cross_uuid.has_history_gap)
        self.assertEqual(unified_cross_uuid.inherited_steps_loaded, 2)

        # Cross-fork inspect with legacy pre-fork digest on UUID-rewritten step=1
        _write_logs(child_logs, child_steps_normal)
        parser = ca._build_cli_parser()
        ns_leg = parser.parse_args(
            [
                "inspect",
                "--transcript-path",
                str(c_fp),
                "--conversation-id",
                child_cid,
                "--step",
                "1",
                "--digest",
                legacy_raw_reply_digest,
            ]
        )
        insp_leg_out = ca.run_inspect_cli(ns_leg)
        self.assertIn("plan.md", insp_leg_out)

        # Multi-generation fork (G -> P -> C): inspect in C using digest emitted by intermediate parent P
        grandchild_cid = "33333333-4444-5555-6666-777777777777"
        grandchild_db = app_root / "conversations" / f"{grandchild_cid}.db"
        _write_conv_db(
            grandchild_db,
            [
                _make_db_user_row(0, "初始架构议题：验证跨分叉压缩恢复一致性。"),
                _make_db_model_row(1, reply_with_uuid),  # DB still holds root G (parent_cid) bytes
            ],
            parent_cids=[parent_cid, child_cid],
        )
        gc_logs = app_root / "brain" / grandchild_cid / ".system_generated" / "logs"
        gc_logs.mkdir(parents=True, exist_ok=True)
        gc_jsonl = rewritten_child_jsonl.replace(child_cid, grandchild_cid)
        (gc_logs / "transcript.jsonl").write_text(gc_jsonl, encoding="utf-8")
        gc_fp = gc_logs / "transcript_full.jsonl"
        gc_fp.write_text(gc_jsonl, encoding="utf-8")

        intermediate_p_text = reply_with_uuid.replace(parent_cid, child_cid)
        intermediate_p_digest = ca.compute_record_digest(intermediate_p_text)
        ns_gc = parser.parse_args(
            [
                "inspect",
                "--transcript-path",
                str(gc_fp),
                "--conversation-id",
                grandchild_cid,
                "--step",
                "1",
                "--digest",
                intermediate_p_digest,
            ]
        )
        gc_out = ca.run_inspect_cli(ns_gc)
        self.assertIn("plan.md", gc_out)
        self.assertIn(grandchild_cid, gc_out)

        # 4. Unflushed turn-start rollback over a /compact+CHECKPOINT turn (no PLANNER_RESPONSE in tail_beyond)
        cid_rb_ckpt = "rb-ckpt-only-014"
        rb_logs = app_root / "brain" / cid_rb_ckpt / ".system_generated" / "logs"
        rb_cp, _ = _write_logs(
            rb_logs,
            [
                _make_user_step(0, "第一轮普通讨论"),
                _make_model_step(1, content="第一轮普通回复"),
                _make_user_step(2, "/compact "),
                _make_ckpt_step(3, created_at="2026-12-07T10:30:00Z"),
            ],
        )
        # User reverts step=2 (/compact) in UI and sends a new normal message at step=2 (initialNumSteps=3) before flush
        res_rb_compact = self._call_hook(
            cid_rb_ckpt,
            rb_cp,
            invocation_num=0,
            initial_num_steps=3,
            last_user_input="撤销压缩后改为直接追问。",
        )
        self.assertEqual(res_rb_compact, {})

        # 5. Business resource UUID disambiguation across rollback & --include-reverted (must NEVER collide)
        cid_biz = "biz-uuid-disambig-015"
        biz_logs = app_root / "brain" / cid_biz / ".system_generated" / "logs"
        old_biz_uuid = "11111111-1111-1111-1111-111111111111"
        new_biz_uuid = "22222222-2222-2222-2222-222222222222"
        old_biz_text = f"请查询订单资源 `{old_biz_uuid}` 的结算流水。"
        new_biz_text = f"请查询订单资源 `{new_biz_uuid}` 的结算流水。"
        old_biz_digest = ca.compute_record_digest(old_biz_text)
        new_biz_digest = ca.compute_record_digest(new_biz_text)
        self.assertNotEqual(old_biz_digest, new_biz_digest)

        _, biz_fp = _write_logs(
            biz_logs,
            [
                _make_user_step(0, old_biz_text, created_at="2026-12-07T10:31:00Z"),
                _make_model_step(1, content="旧订单查询结果", created_at="2026-12-07T10:31:02Z"),
                # Rollback step=0 changing ONLY the business UUID
                _make_user_step(0, new_biz_text, created_at="2026-12-07T10:32:00Z"),
                _make_model_step(1, content="新订单查询结果", created_at="2026-12-07T10:32:02Z"),
            ],
        )
        # Active-branch inspect MUST reject stale old_biz_digest
        ns_biz_stale = parser.parse_args(
            ["inspect", "--transcript-path", str(biz_fp), "--conversation-id", cid_biz, "--step", "0", "--digest", old_biz_digest]
        )
        with self.assertRaises(LookupError):
            ca.run_inspect_cli(ns_biz_stale)

        # --include-reverted without --digest MUST report ambiguity across the two versions
        ns_biz_ambig = parser.parse_args(
            ["inspect", "--transcript-path", str(biz_fp), "--conversation-id", cid_biz, "--step", "0", "--include-reverted"]
        )
        with self.assertRaises(LookupError):
            ca.run_inspect_cli(ns_biz_ambig)

        # --include-reverted WITH new_biz_digest MUST return new_biz_text (not matches[0]!)
        ns_biz_new = parser.parse_args(
            [
                "inspect",
                "--transcript-path",
                str(biz_fp),
                "--conversation-id",
                cid_biz,
                "--step",
                "0",
                "--digest",
                new_biz_digest,
                "--include-reverted",
            ]
        )
        biz_new_out = ca.run_inspect_cli(ns_biz_new)
        self.assertIn(new_biz_uuid, biz_new_out)
        self.assertNotIn(old_biz_uuid, biz_new_out)

        # 6. Canceled delivery before flush -> new turn invocationNum=0 early-returns on unsynchronized logs ->
        # subsequent invocationNum=1 in that new turn (once logs sync) MUST deliver recovery (not suppressed!)
        cid_cancel_unsync = "cancel-unsync-016"
        cu_logs = app_root / "brain" / cid_cancel_unsync / ".system_generated" / "logs"
        cu_base_steps = [
            _make_user_step(0, "测试取消后未同步新回合的 pendingDelivery 失效持久化。"),
            _make_model_step(1, content="关键结论：invocationNum=0 提前返回前必须持久化清除旧 pendingDelivery。"),
            _make_ckpt_step(2, created_at="2026-12-07T10:35:00Z"),
        ]
        cu_cp, cu_fp = _write_logs(cu_logs, cu_base_steps)

        # Turn 1 emits recovery at invocationNum=0, initialNumSteps=3, then user cancels before host persists
        res_cu_t1 = self._call_hook(cid_cancel_unsync, cu_cp, invocation_num=0, initial_num_steps=3)
        self.assertIn("injectSteps", res_cu_t1)

        # Turn 2 starts (invocationNum=0, initialNumSteps=4): transcript.jsonl has new step 3, transcript_full.jsonl lags
        cu_new_turn_steps = cu_base_steps + [_make_user_step(3, "新回合提问")]
        cu_cp.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cu_new_turn_steps),
            encoding="utf-8",
        )
        with mock.patch.object(ca, "SNAPSHOT_SYNC_SLEEP_SECONDS", 0.0):
            res_cu_t2_inv0 = self._call_hook(
                cid_cancel_unsync, cu_cp, invocation_num=0, initial_num_steps=4, last_user_input="新回合提问"
            )
        self.assertEqual(res_cu_t2_inv0, {})

        # Logs finish syncing; Turn 2 reaches invocationNum=1 (even 500s later) -> MUST emit recovery!
        cu_fp.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cu_new_turn_steps),
            encoding="utf-8",
        )
        with mock.patch.object(ca.time, "time", return_value=real_time + 500.0):
            res_cu_t2_inv1 = self._call_hook(
                cid_cancel_unsync, cu_cp, invocation_num=1, initial_num_steps=4, last_user_input="新回合提问"
            )
        self.assertIn("injectSteps", res_cu_t2_inv1)

        # Turn 2 invocationNum=2 (another 400s later, still same turn) -> deduplicated cleanly
        with mock.patch.object(ca.time, "time", return_value=real_time + 900.0):
            res_cu_t2_inv2 = self._call_hook(
                cid_cancel_unsync, cu_cp, invocation_num=2, initial_num_steps=4, last_user_input="新回合提问"
            )
        self.assertEqual(res_cu_t2_inv2, {})

    def test_windows_cmd_c_subprocess_execution(self) -> None:
        cid = "conv-subproc-004"
        logs_dir = self.root / "brain" / cid / ".system_generated" / "logs"
        steps = [
            _make_user_step(0, "测试 Windows cmd /c 下 UTF-8 中文与特殊符号：α β γ 🚀"),
            _make_model_step(1, content="收到：α β γ 🚀 正常解析。"),
            _make_ckpt_step(2),
        ]
        compact_p, _ = _write_logs(logs_dir, steps)
        hook_cfg = json.loads((PLUGIN_ROOT / "hooks.json").read_text(encoding="utf-8"))
        hook_cmd = hook_cfg["context-anchor-recovery"]["PreInvocation"][0]["command"]

        stdin_json = json.dumps(
            {
                "hookEventName": "PreInvocation",
                "conversationId": cid,
                "transcriptPath": str(compact_p),
                "invocationNum": 0,
                "initialNumSteps": 3,
            },
            ensure_ascii=False,
        )
        shell_cmd = ["cmd", "/c", hook_cmd] if os.name == "nt" else ["sh", "-c", hook_cmd]
        t0 = time.perf_counter()
        proc = subprocess.run(
            shell_cmd,
            cwd=str(PLUGIN_ROOT),
            input=stdin_json.encode("utf-8"),
            capture_output=True,
            timeout=15,
            check=True,
        )
        cold_ms = (time.perf_counter() - t0) * 1000
        out = json.loads(proc.stdout.decode("utf-8", errors="strict"))
        self.assertIn("injectSteps", out)
        self.assertIn("α β γ 🚀", out["injectSteps"][0]["systemMessage"]["systemMessage"])
        print(f"\n[Subprocess] Cold recovery execution took {cold_ms:.1f} ms")

    def test_btw_side_question_subagent_exclusion_and_promotion(self) -> None:
        app_root = self.root / "btw_app"
        sum_db = app_root / "conversation_summaries.db"
        app_root.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(sum_db))
        try:
            conn.execute(
                "CREATE TABLE conversation_summaries ("
                "conversation_id TEXT PRIMARY KEY, nesting_depth INTEGER, agent_name TEXT, parent_conversation_id TEXT)"
            )
            conn.execute(
                "CREATE TABLE conversation_parents (conversation_id TEXT PRIMARY KEY, parent_id TEXT)"
            )
            # Top-level main conversation + subagent conversation + promoted /btw conversation
            conn.execute("INSERT INTO conversation_summaries VALUES ('main-top', 0, '', '')")
            conn.execute("INSERT INTO conversation_summaries VALUES ('sub-worker', 1, 'browser', 'main-top')")
            conn.execute("INSERT INTO conversation_summaries VALUES ('promoted-main', 0, '', '')")
            # /btw spawned inside sub-worker vs /btw spawned from main-top
            conn.execute("INSERT INTO conversation_parents VALUES ('btw-in-sub', 'sub-worker')")
            conn.execute("INSERT INTO conversation_parents VALUES ('btw-in-main', 'main-top')")
            conn.commit()
        finally:
            conn.close()

        # 1. /btw spawned inside a subagent MUST be excluded even though L1 is USER_EXPLICIT
        btw_sub_logs = app_root / "brain" / "btw-in-sub" / ".system_generated" / "logs"
        btw_sub_cp, _ = _write_logs(
            btw_sub_logs,
            [
                _make_user_step(10, "Side question inside subagent"),
                _make_model_step(11, content="Subagent side answer"),
                _make_ckpt_step(12, created_at="2026-12-07T12:00:00Z"),
            ],
        )
        self.assertEqual(self._call_hook("btw-in-sub", btw_sub_cp, invocation_num=0, initial_num_steps=13), {})

        # 2. Multi-turn /btw spawned from top-level main conversation hitting compaction -> recovers with side-question note
        _write_conv_db(
            app_root / "conversations" / "btw-in-main.db",
            [
                _make_db_user_row(0, "Main session root question"),
                _make_db_model_row(1, "Main session root decision"),
            ],
            parent_cids=["main-top"],
            trajectory_type=22,
        )
        btw_main_logs = app_root / "brain" / "btw-in-main" / ".system_generated" / "logs"
        btw_main_cp, _ = _write_logs(
            btw_main_logs,
            [
                _make_user_step(2, "@[Quote] Clarify main decision boundary"),
                _make_model_step(3, content="Side-question boundary clarification"),
                _make_ckpt_step(4, created_at="2026-12-07T12:05:00Z"),
            ],
        )
        res_btw = self._call_hook("btw-in-main", btw_main_cp, invocation_num=0, initial_num_steps=5)
        self.assertIn("injectSteps", res_btw)
        msg_btw = res_btw["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("Side-question lineage note", msg_btw)
        self.assertIn("Main session root question", msg_btw)
        self.assertIn("Side-question boundary clarification", msg_btw)

        # 3. Promoted /btw (trajectory_type=4) merges main + /btw + post-promotion turns seamlessly
        _write_conv_db(
            app_root / "conversations" / "promoted-main.db",
            [
                _make_db_user_row(0, "Main session root question"),
                _make_db_model_row(1, "Main session root decision"),
                _make_db_user_row(2, "@[Quote] Clarify main decision boundary"),
                _make_db_model_row(3, "Side-question boundary clarification"),
            ],
            parent_cids=["main-top", "btw-in-main"],
            trajectory_type=4,
        )
        prom_logs = app_root / "brain" / "promoted-main" / ".system_generated" / "logs"
        prom_cp, _ = _write_logs(
            prom_logs,
            [
                _make_user_step(4, "Post-promotion implementation prompt"),
                _make_model_step(5, content="Post-promotion implementation complete"),
                _make_ckpt_step(6, created_at="2026-12-07T12:10:00Z"),
            ],
        )
        res_prom = self._call_hook("promoted-main", prom_cp, invocation_num=0, initial_num_steps=7)
        self.assertIn("injectSteps", res_prom)
        msg_prom = res_prom["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("Inherited lineage note", msg_prom)
        self.assertIn("Main session root question", msg_prom)
        self.assertIn("Side-question boundary clarification", msg_prom)
        self.assertIn("Post-promotion implementation complete", msg_prom)

    def test_installer_bundle_sync_check_and_uninstall(self) -> None:
        import install as inst

        fake_repo = self.root / "fake_repo"
        for rel in inst.RUNTIME_FILES:
            p = fake_repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"sample content for {rel}\n", encoding="utf-8")
        # Non-runtime directories that must never be copied to target
        (fake_repo / "tests").mkdir(parents=True, exist_ok=True)
        (fake_repo / "tests" / "dummy_test.py").write_text("# test", encoding="utf-8")

        target_dir = self.root / "installed_plugin"
        inst.install_bundle(fake_repo, target_dir)
        ok, diffs = inst.check_bundle(fake_repo, target_dir)
        self.assertTrue(ok, f"Unexpected bundle diffs: {diffs}")
        self.assertFalse((target_dir / "tests").exists())

        # Mutate installed file -> check_bundle detects drift
        (target_dir / "plugin.json").write_text("{}", encoding="utf-8")
        ok2, diffs2 = inst.check_bundle(fake_repo, target_dir)
        self.assertFalse(ok2)
        self.assertTrue(any("plugin.json" in d for d in diffs2))

    def test_long_single_line_fence_split_unclipped_budget_and_py_launcher_hint(self) -> None:
        # 1. 45,000-char single-line fenced code block must close fences on their own line in every UTF-8 chunk
        long_code_msg = (
            "<!-- context-anchor:v1 ckpt=1:2026-12-07T00:00:00Z:abcd attempt=a1 -->\n"
            "# Pre-Compaction Active Dialogue Recovery (Historical Reference)\n\n"
            "```python\n"
            + ("x" * 45_000)
            + "\n```\n"
        )
        chunks = ca.split_recovery_into_utf8_chunks(long_code_msg, ckpt_id="1:ts:abcd", attempt_id="a1")
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(len(ch.encode("utf-8")), ca.MAX_SINGLE_STEP_UTF8_BYTES)
            segs = ca.split_markdown_fences(ch)
            fences = [s for s in segs if s.is_fence]
            self.assertEqual(len(fences), 1)
            fence_lines = fences[0].text.splitlines()
            self.assertEqual(fence_lines[0], "```python")
            self.assertEqual(fence_lines[-1], "```")

        # 2. Single 60,000-char message well below 180,000 total budget is retained truly unclipped;
        # when max_total_chars is tightened to 70,000, single-message 48k cap applies and header discloses clipping
        rec_u = ca.RawStepRecord(1, 0, "USER_INPUT", "USER_EXPLICIT", "2026-12-07T00:00:00Z", "Y" * 60_010, False, "d11111111111")
        msg_unclipped = ca.assemble_recovery_message("cid-1", SCRIPTS_DIR / "context_anchor.py", "1:ts:h", "att1", [rec_u], max_total_chars=180_000)
        assert msg_unclipped is not None
        self.assertIn("retained verbatim)", msg_unclipped)
        self.assertNotIn("...[omitted ", msg_unclipped)
        self.assertIn("Y" * 60_010, msg_unclipped)

        msg_capped = ca.assemble_recovery_message("cid-1", SCRIPTS_DIR / "context_anchor.py", "1:ts:h", "att2", [rec_u], max_total_chars=55_000)
        assert msg_capped is not None
        self.assertNotIn("retained verbatim)", msg_capped)
        self.assertIn("clipped with lookup index", msg_capped)

        # 3. Windows py.exe-only environment (where python resolves to WindowsApps stub) emits `py -3 -X utf8`
        def _fake_which(cmd: str) -> str | None:
            if cmd == "python":
                return r"C:\Users\demo\AppData\Local\Microsoft\WindowsApps\python.exe"
            if cmd == "py":
                return r"C:\Windows\py.exe"
            return None

        with mock.patch.object(ca.os, "name", "nt"), mock.patch.object(ca.shutil, "which", side_effect=_fake_which):
            self.assertEqual(ca._resolve_inspect_python_cmd(), "py -3")

    def test_real_local_compacted_transcripts_readonly_replay(self) -> None:
        if os.environ.get("CONTEXT_ANCHOR_RUN_LOCAL_REPLAY") != "1":
            self.skipTest("Set CONTEXT_ANCHOR_RUN_LOCAL_REPLAY=1 to run local ~/.gemini replay check.")
        pattern = str(
            Path.home()
            / ".gemini"
            / "antigravity"
            / "brain"
            / "*"
            / ".system_generated"
            / "logs"
            / "transcript_full.jsonl"
        )
        files = glob.glob(pattern)
        replayed = 0
        for fpath in files:
            p = Path(fpath)
            records, _, _ = ca.read_complete_jsonl_records(p)
            active = ca.reconstruct_persisted_branch(records)
            ckpts = [i for i, r in enumerate(active) if r.step_type == "CHECKPOINT"]
            if not ckpts:
                continue
            cid = p.parents[2].name
            kind = ca.classify_session_kind(cid, p.with_name("transcript.jsonl"), active)
            if kind == "subagent":
                continue
            last_ckpt_pos = ckpts[-1]
            if kind == "main":
                unified = ca.resolve_unified_active_history(
                    conversation_id=cid,
                    transcript_path=p.with_name("transcript.jsonl"),
                    target_local_slice=active[:last_ckpt_pos],
                    full_local_active_stack=active,
                )
                msg = ca.assemble_recovery_message(
                    conversation_id=cid,
                    script_path=SCRIPTS_DIR / "context_anchor.py",
                    ckpt_id=ca.compute_checkpoint_id(active[last_ckpt_pos]),
                    attempt_id="replaytest01",
                    pre_ckpt_records=unified.records,
                    max_total_chars=ca.MAX_TOTAL_CHARS_DEFAULT,
                    has_history_gap=unified.has_history_gap,
                    earliest_available_step=unified.earliest_available_step,
                    inherited_steps_loaded=unified.inherited_steps_loaded,
                )
                if msg is not None:
                    self.assertLessEqual(len(msg), ca.MAX_TOTAL_CHARS_DEFAULT)
                    replayed += 1
        print(f"[Replay] Successfully replayed {replayed} real main compacted sessions within 180,000-char cap.")
        self.assertGreaterEqual(replayed, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

# Context Anchor (`agy-context-anchor`)

English | [简体中文](./README.zh-CN.md)

**Context Anchor** is a local lifecycle plugin for **Google Antigravity** (App, CLI, and IDE) that automatically restores active-branch user and assistant dialogue after `/compact` or automatic context-window compaction, without writing handoff files into project workspaces.

---

## Background & Problem Statement

When a Google Antigravity conversation reaches the ~500,000-token context limit (or when the user runs `/compact`), the host replaces prior history with a single `CHECKPOINT` summary (~4,000–7,000 tokens) structured around execution progress and recent tool errors.

Empirical inspection of compacted local transcripts (`transcript_full.jsonl`) shows a consistent structural asymmetry:
- Over 90% of pre-compaction token volume typically consists of intermediate `tool_calls` arguments and `GENERIC` tool outputs (file reads, terminal logs, search results).
- The actual human-agent dialogue (`USER_INPUT` and `PLANNER_RESPONSE.content`) usually accounts for only 1,000–60,000 tokens across dozens of turns, yet single-pass summarization compresses unresolved design trade-offs, rejected alternatives, and earlier constraints together with tool noise.

Because Antigravity preserves the full append-only transcript and conversation snapshot on local disk across compactions, **Context Anchor** complements the built-in `CHECKPOINT` summary by extracting clean active-branch dialogue directly from local storage and re-injecting it via a `PreInvocation` `systemMessage`.

---

## Core Mechanisms

1. **Incremental Tail Detection & Single-Delivery Deduplication**
   - Registers a single `PreInvocation` command hook (`hooks.json`). On routine invocations without new compaction events, the script inspects only newly appended trailing bytes of `transcript.jsonl` and returns `{}` within milliseconds.
   - Identifies each compaction checkpoint by `(step_index, normalized_utc_timestamp, normalized_core_summary_hash)` and verifies delivery directly against `<SYSTEM_MESSAGE>` markers on the reconstructed active branch (handling Antigravity's `PreInvocation` hook attribution header and mutating intra-turn `initialNumSteps`).
   - Suppresses recovery injection during an in-flight `/compact` command turn so historical dialogue is injected after—not before—summarization.

2. **Noise Filtering & Fence-Safe Multi-Chunk Injection**
   - Extracts only explicit user prompts (`USER_INPUT` with `source == "USER_EXPLICIT"`, unwrapping `<USER_REQUEST>` / `<ADDITIONAL_METADATA>` envelopes while preserving user-authored XML) and assistant prose responses (`PLANNER_RESPONSE.content`).
   - Excludes `GENERIC` tool outputs, `tool_calls` payloads, `/compact` slash commands, prior `SYSTEM_MESSAGE` injections (preventing cumulative growth across multiple compactions), and server-side `thinking` summaries.
   - Splits large recovery payloads exceeding `40,000` UTF-8 bytes into multiple `injectSteps` (`part=1/N .. N/N`) while closing and reopening active Markdown code fences across chunk boundaries, avoiding Antigravity's ~46,080-byte per-step `SYSTEM_MESSAGE` truncation threshold.

3. **Three-Zone Deterministic Budget Allocation (`180,000` Characters Default)**
   - When total active dialogue fits within `180,000` characters, all turns are retained verbatim without clipping (if total unclipped dialogue exceeds the budget solely due to single oversized pasted blocks over `48,000` characters, individual oversized messages are clipped with an `inspect` lookup offset while keeping all turns).
   - When ultra-long multi-compaction sessions still exceed the budget, characters are allocated deterministically without calling an external model:
     1. **Recent Verbatim Window (~72% + unused Head/Middle quota)**: Retains recent turns in full from the checkpoint backward.
     2. **Initial Session Background (up to Turns 1–2, max 8% / 14,000 chars)**: Preserves the opening context, explicitly labeled as historical background subordinate to recent instructions.
     3. **Middle Structural Excerpts & Range Archives (~20%)**: Folds fenced code blocks into `[Code block: <lang>, <N> lines]`, extracts Markdown headings, numbered/bulleted option leads, and opening/closing paragraphs (allocating a larger cap when followed by a short anaphoric user reply), and folds excess early history into `[Turn A - Turn B Range Archive]` index lines.

4. **Read-Only Active-Branch Field Inspector (`context-anchor-inspect`)**
   - Ships a bundled skill (`skills/context-anchor-inspect/SKILL.md`) and CLI subcommand (`context_anchor.py inspect`) that returns paginated character slices (`--step`, `--digest`, `--offset`, `--limit`) or turn directories (`--list --from-step --to-step`) strictly from the synchronized active branch, avoiding `read_file` calls on raw JSONL lines containing large tool payloads or reverted branches.

5. **Branching, Rollback & Session Lineage Support**
   - **`/rewind` & UI Revert / Edit**: Reconstructs the active step stack from append-only logs (and `initialNumSteps` at turn start `invocationNum == 0` before disk flush). Reverting before a checkpoint suppresses obsolete recovery; reverting after recovery deduplicates; re-editing the first post-compaction prompt re-injects automatically.
   - **Multi-Generation `/fork`, `/btw`, and Promoted `/btw` (`Continue as a New Conversation`)**: Reads pre-branch dialogue from the conversation's own isolated SQLite snapshot (`conversations/<conversationId>.db`) inside an explicit `BEGIN` read-only transaction, self-verifying Protobuf schema compatibility against overlapping local transcript steps and normalizing confirmed ancestor `conversationId` rewrites without altering business UUIDs. Modifications, rollbacks, or deletion of parent conversations do not corrupt child recovery.
   - **Subagent Isolation**: Queries `conversation_summaries.db` (`conversation_summaries` and `conversation_parents`) in read-only mode to exclude subagent executions and `/btw` side questions spawned inside subagents.

---

## Requirements

- **Google Antigravity** (App `v2.32+` / `v2.36+`, CLI `v1.5+`, or IDE)
- **Python 3.10+** (uses Python standard library only; works on **macOS**, **Linux**, and **Windows**)

---

## Installation

### Option A: Clone Directly into Antigravity Plugins Directory

**macOS / Linux:**

```bash
git clone https://github.com/Aice-Chen/agy-context-anchor.git ~/.gemini/config/plugins/context-anchor
```

**Windows (`PowerShell`):**

```powershell
git clone https://github.com/Aice-Chen/agy-context-anchor.git "$HOME/.gemini/config/plugins/context-anchor"
```

### Option B: Clone Standalone Repository & Install Clean Runtime Bundle

If you prefer keeping the Git repository separate (so `.git/`, `tests/`, and `.github/` are excluded from `~/.gemini/config/plugins/context-anchor`):

```bash
git clone https://github.com/Aice-Chen/agy-context-anchor.git
cd agy-context-anchor
python3 scripts/install.py          # Windows PowerShell: python scripts/install.py
```

Verify or uninstall the runtime bundle at any time:

```bash
python3 scripts/install.py --check
python3 scripts/install.py --uninstall
```

Antigravity discovers plugins under `~/.gemini/config/plugins/` automatically; the hook and `context-anchor-inspect` skill take effect on the next model invocation without restarting the client. You can toggle the plugin live in **Customizations → Installed → Context Anchor** (`customization://context-anchor`).

---

## Configuration & CLI Inspection

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CONTEXT_ANCHOR_MAX_CHARS` | `180000` | Maximum total character budget for a single assembled recovery payload (including headers and lookup hints). |
| `PLUGIN_DATA` | *(Set by Antigravity)* | Host-managed persistent plugin data directory used for per-session cursors, file locks, and `logs/diagnostics.log`. |
| `CONTEXT_ANCHOR_STATE_DIR` | `~/.gemini/config/plugin-data/context-anchor` | Fallback / override directory for session cursor state when `PLUGIN_DATA` is unset (e.g., during standalone CLI testing). |

### Manual Read-Only Field Inspection

```bash
# Read a specific active-branch message slice without tool outputs or thinking
python3 -X utf8 ~/.gemini/config/plugins/context-anchor/scripts/context_anchor.py inspect \
  --conversation-id "<CONVERSATION_UUID>" \
  --step 42 \
  --digest "<12_CHAR_DIGEST>" \
  --offset 0 \
  --limit 12000

# List active-branch turn headings across an archived step range
python3 -X utf8 ~/.gemini/config/plugins/context-anchor/scripts/context_anchor.py inspect \
  --conversation-id "<CONVERSATION_UUID>" \
  --list \
  --from-step 0 \
  --to-step 120
```

---

## Known Host Boundaries & Compatibility Notes

1. **Manual `/compact` vs. Automatic Mid-Turn Compaction Timing**:
   - After a manual `/compact`, the `CHECKPOINT` record is already persisted before the next user prompt starts, so `PreInvocation(invocationNum=0)` injects recovered dialogue before the model's first post-compaction reasoning step.
   - When an automatic ~500k-token compaction triggers mid-turn, Antigravity runs `PreInvocation(invocationNum=0)` *before* generating the automatic `CHECKPOINT` and immediately executes the initial post-checkpoint step. If that step invokes any tool (the common path in engineering tasks), `PreInvocation(invocationNum=1)` injects the full recovery payload before the model writes its final response for that same turn. If the model answers directly in a single step without tool calls, recovery is injected at `invocationNum=0` of the following user prompt.
2. **UI Representation**:
   - Injected `systemMessage` chunks omit `metadata.user_markdown` banners, so no expanded status card is rendered in chat; the host displays them as collapsed `System Message` lines in the step stream. No files are created inside user workspaces or `.system_generated/` log folders.
3. **Internal SQLite Lineage Format**:
   - Pre-branch history loading for `/fork` and `/btw` reads `conversations/<id>.db` (`steps` and `parent_references`) and `conversation_summaries.db`. These SQLite schemas are internal to Antigravity rather than a versioned public API. Context Anchor validates overlapping local steps against the database before accepting inherited rows; if a future host release modifies the internal Protobuf wire layout, the plugin automatically skips database expansion and annotates the recovery header with the earliest confirmed local `step_index`.

---

## Running Tests

```bash
python3 -X utf8 -m unittest discover -s tests -v
```

---

## Repository Layout

```text
agy-context-anchor/
├── plugin.json                              # Antigravity plugin manifest
├── hooks.json                               # Cross-platform PreInvocation hook config
├── README.md                                # Primary documentation (English)
├── README.zh-CN.md                          # Companion documentation (Simplified Chinese)
├── LICENSE                                  # MIT License
├── assets/
│   └── logo.svg                             # Plugin icon
├── scripts/
│   ├── context_anchor.py                    # Hook recovery engine & read-only inspector CLI
│   └── install.py                           # Clean runtime bundle installer / sync utility
├── skills/
│   └── context-anchor-inspect/
│       └── SKILL.md                         # Agent skill specification for field-level lookup
└── tests/
    └── test_context_anchor.py               # Hermetic unit, state-machine & subprocess tests
```

---

## License

Released under the [MIT License](./LICENSE).

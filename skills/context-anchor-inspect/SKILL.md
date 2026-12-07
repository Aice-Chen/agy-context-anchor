---
name: context-anchor-inspect
description: >-
  Read-only field-level lookup of active-branch user and assistant message text after Context Anchor injects a pre-compaction dialogue recovery block. Use when a recovered middle-zone excerpt, clipped long message, or archived turn range omits specific details (such as formulas, configuration snippets, or option constraints), avoiding direct read_file calls on transcript_full.jsonl that would pull raw tool payloads or reverted branches into context.
---

# Context Anchor Active-Branch Field Inspector

When the conversation context contains a `<!-- context-anchor:v1 ... -->` recovery block and the current task requires checking exact prose, code, or conditions from an excerpted, clipped, or range-archived earlier turn, run the bundled `inspect` CLI instead of calling `read_file` on `transcript_full.jsonl` (a single JSONL line may bundle multi-megabyte tool arguments or belong to an abandoned branch).

Prefer copying the exact resolved script path printed in the `On-demand verbatim lookup` line at the top of the injected recovery block. In a standard global installation, the script resides at `~/.gemini/config/plugins/context-anchor/scripts/context_anchor.py`.

## 1. Inspect a Specific Step Slice

Pass the `step=<int>` and `digest=<12-hex>` values printed next to the recovered entry. By default, `inspect` verifies synchronized active-branch membership, resolves inherited `/fork` and `/btw` snapshots, rejects steps from reverted branches, and outputs clean message text without `thinking` or `tool_calls`:

**macOS / Linux (`sh` / `bash` / `zsh`):**

```bash
python3 -X utf8 "$HOME/.gemini/config/plugins/context-anchor/scripts/context_anchor.py" inspect --conversation-id "$ANTIGRAVITY_CONVERSATION_ID" --step <STEP_INDEX> --digest <DIGEST> --offset 0 --limit 12000
```

**Windows (`PowerShell`):**

```powershell
python -X utf8 "$HOME/.gemini/config/plugins/context-anchor/scripts/context_anchor.py" inspect --conversation-id "$env:ANTIGRAVITY_CONVERSATION_ID" --step <STEP_INDEX> --digest <DIGEST> --offset 0 --limit 12000
```

If `--conversation-id` is omitted and `ANTIGRAVITY_CONVERSATION_ID` is not set in the shell environment, pass the explicit conversation ID from `<user_information>` (or pass `--transcript-path <path-to-transcript_full.jsonl>`). When the output header reports `has_more=True`, advance `--offset` as indicated in the footer to read subsequent slices.

## 2. List Turn Headings in an Archived Step Range

When the recovery block displays a `[Turn A - Turn B Range Archive]` entry (`step=S1..S2`), list the active-branch turn index across that range first:

**macOS / Linux:**

```bash
python3 -X utf8 "$HOME/.gemini/config/plugins/context-anchor/scripts/context_anchor.py" inspect --conversation-id "$ANTIGRAVITY_CONVERSATION_ID" --list --from-step <S1> --to-step <S2>
```

**Windows (`PowerShell`):**

```powershell
python -X utf8 "$HOME/.gemini/config/plugins/context-anchor/scripts/context_anchor.py" inspect --conversation-id "$env:ANTIGRAVITY_CONVERSATION_ID" --list --from-step <S1> --to-step <S2>
```

Once you identify the target `step` and `digest`, retrieve its text slice using the command in Section 1.

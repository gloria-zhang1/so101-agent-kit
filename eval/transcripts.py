"""What the agent said and ran during a recorded session, read from the agent app's own session files.

A recorded session (eval/session.py) knows every ./so101 command, but not the thinking around it. The
agent apps keep that themselves:
- Claude Code: ~/.claude/projects/<folder>/<session>.jsonl
- Codex: ~/.codex/sessions/<yyyy>/<mm>/<dd>/rollout-*.jsonl (often compressed: .jsonl.zst)

`find(start, end)` looks through both for the session that ran ./so101 between those times, and returns its
timeline: [(t, kind, text)] with kind "asks" (the person), "says", "thinks" or "runs" (the agent). Only the
stretch between start and end is read, and nothing is copied except those lines. Reading stays on this
computer.

These files are the apps' own formats, which change. Each reader takes what it recognises and skips the
rest; a session with no readable transcript still gets its video, without the model's words.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HOME = Path.home()
CLAUDE_PROJECTS = HOME / ".claude" / "projects"
CODEX_SESSIONS = HOME / ".codex" / "sessions"
MARGIN_S = 90.0              # the person's request counts from this long before the recording began
LEAD_S = 5.0                 # the agent's own words and commands, from this long before
KIT_WORDS = ("so101", "real_bench")


def _when(text):
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except ValueError:
        return None


def _rows(path):
    """The JSON lines of a session file; a .zst file through the zstd program when there is one."""
    path = Path(path)
    if path.suffix == ".zst":
        zstd = shutil.which("zstd")
        if not zstd:
            return []
        text = subprocess.run([zstd, "-dc", str(path)], capture_output=True, check=False).stdout.decode("utf-8", "replace")
    else:
        text = path.read_text(errors="replace")
    out = []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _person_text(text):
    """A person's own words, or None for what the app put in their turn (reminders, tool output, skills)."""
    text = (text or "").strip()
    if not text or text.startswith(("<", "Base directory for this skill", "[Request interrupted")):
        return None
    return text


def claude_code(rows, start, end):
    """(timeline, model) from a Claude Code session's rows."""
    out, model, seen = [], None, set()
    for row in rows:
        t = _when(row.get("timestamp"))
        if t is None or not start <= t <= end or row.get("uuid") in seen:
            continue
        seen.add(row.get("uuid"))
        message = row.get("message") or {}
        role, content = message.get("role"), message.get("content")
        if role == "assistant":
            model = message.get("model") or model
        if isinstance(content, str):
            content = [dict(type="text", text=content)]
        for part in content or []:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "text" and role == "user":
                words = _person_text(part.get("text"))
                if words:
                    out.append((t, "asks", words))
            elif kind == "text" and role == "assistant" and part.get("text", "").strip():
                out.append((t, "says", part["text"].strip()))
            elif kind == "thinking" and part.get("thinking", "").strip():
                out.append((t, "thinks", part["thinking"].strip()))
            elif kind == "tool_use":
                command = (part.get("input") or {}).get("command")
                if command:
                    out.append((t, "runs", str(command)))
    return out, model


def codex(rows, start, end):
    """(timeline, model) from a Codex session's rows."""
    out, model = [], None
    for row in rows:
        payload = row.get("payload") or {}
        if row.get("type") == "turn_context":
            model = payload.get("model") or model
        item = payload.get("item") or {}
        if row.get("type") == "event_msg" and payload.get("type") == "item_completed":
            t = (payload.get("started_at_ms") or 0) / 1000 or _when(row.get("timestamp"))
            if t is None or not start <= t <= end:
                continue
            kind = item.get("type")
            if kind == "CommandExecution":
                parsed = [p.get("cmd") for p in item.get("parsed_cmd") or [] if isinstance(p, dict) and p.get("cmd")]
                command = " ; ".join(parsed) or " ".join(map(str, item.get("command") or []))
                out.append((t, "runs", command))
            elif kind == "AgentMessage":
                text = " ".join(str(c.get("text", "")) for c in item.get("content") or [] if isinstance(c, dict)).strip()
                if text:
                    out.append((t, "says", text))
            elif kind == "Reasoning":
                text = " ".join(map(str, item.get("summary_text") or [])).strip()
                if text:
                    out.append((t, "thinks", text))
        elif row.get("type") == "response_item" and payload.get("type") == "message" and payload.get("role") == "user":
            t = _when(row.get("timestamp"))
            if t is None or not start <= t <= end:
                continue
            for c in payload.get("content") or []:
                words = _person_text(c.get("text") if isinstance(c, dict) else None)
                if words:
                    out.append((t, "asks", words))
    return out, model


def _candidates(start):
    """Session files touched since the session began, newest first, with the reader for each."""
    found = []
    if CLAUDE_PROJECTS.exists():
        found += [(p, claude_code, "Claude Code") for p in CLAUDE_PROJECTS.glob("*/*.jsonl")]
    if CODEX_SESSIONS.exists():
        found += [(p, codex, "Codex") for p in CODEX_SESSIONS.glob("*/*/*/rollout-*.jsonl*")]
    fresh = [(p, reader, app) for p, reader, app in found if p.stat().st_mtime >= start - MARGIN_S]
    return sorted(fresh, key=lambda f: -f[0].stat().st_mtime)[:40]


def find(start, end):
    """The agent session that drove the kit between start and end (Unix seconds): dict(timeline, model, app,
    commands), or None. It is the one that ran the most ./so101 commands in that time."""
    best = None
    for path, reader, app in _candidates(start):
        try:
            timeline, model = reader(_rows(path), start - MARGIN_S, end + MARGIN_S)
        except Exception:  # noqa: BLE001 - an unreadable session file is skipped
            continue
        timeline = [(t, kind, text) for t, kind, text in timeline
                    if t <= end + LEAD_S and (t >= start - LEAD_S or kind == "asks")]
        asked_before = [x for x in timeline if x[0] < start - LEAD_S]
        timeline = asked_before[-1:] + [x for x in timeline if x[0] >= start - LEAD_S]   # the last request only
        commands = sum(1 for _, kind, text in timeline if kind == "runs" and any(w in text for w in KIT_WORDS))
        if commands and (best is None or commands > best["commands"]):
            best = dict(timeline=sorted(timeline, key=lambda x: x[0]), model=model, app=app, commands=commands)
    return best

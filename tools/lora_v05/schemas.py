#!/usr/bin/env python3
"""Multi-harness tool schema adapters for Extensa v05 rollouts and evaluation.

Wraps the same underlying sandbox executor behind three coding-agent schemas
plus a plain non-tool anchor schema so v05 never overfits Pi 1.10.0:
  - pi          (75% of agentic tasks): read, write, edit, bash
  - claude_code (12.5% of agentic tasks): Read, Write, Edit, Bash
  - codex       (12.5% of agentic tasks): shell, apply_patch
  - plain       (anchor tasks): no tools, direct code/math completion

All schemas normalize to canonical sandbox actions:
  {"op": "read"|"write"|"edit"|"bash"|"patch", ...}
"""

from __future__ import annotations

import json
import re
from typing import Any

HARNESSES = ("pi", "claude_code", "codex", "plain")
AGENTIC_HARNESSES = ("pi", "claude_code", "codex")
NON_PI_AGENTIC_HARNESSES = ("claude_code", "codex")

PI_TOOL_NAMES = frozenset({"read", "write", "edit", "bash"})
CLAUDE_CODE_TOOL_NAMES = frozenset({"Read", "Write", "Edit", "Bash"})
CODEX_TOOL_NAMES = frozenset({"shell", "apply_patch"})

# Distinct Pi-specific signatures that must never leak into Claude Code / Codex calls.
_PI_SIGNATURE_KEYS = frozenset({"edits"})  # Pi multi-hunk edits[] array vs Edit old_string/new_string


SYSTEM_PROMPTS: dict[str, str] = {
    "pi": (
        "You are a concise, precise software engineering agent. "
        "Use the provided tools (read, write, edit, bash) to inspect files, make minimal "
        "correct changes, verify with tests, and report the final result clearly."
    ),
    "claude_code": (
        "You are Claude Code, an interactive coding assistant. "
        "Use the provided tools (Read, Write, Edit, Bash) to inspect the repository, "
        "apply targeted edits, verify with tests, and give a brief summary."
    ),
    "codex": (
        "You are Codex, a software engineering agent. "
        "Use the shell tool to inspect and test, and apply_patch to edit files cleanly. "
        "Verify your changes before providing a concise final answer."
    ),
    "plain": (
        "You are a helpful, precise assistant specializing in programming and mathematics. "
        "Solve the problem step by step and provide a clear final answer."
    ),
}


def get_tool_schemas(harness: str) -> list[dict[str, Any]]:
    """Return OpenAI-compatible function tool definitions for the given harness."""
    if harness == "plain":
        return []
    if harness == "pi":
        return [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read a file from the workspace with optional line range.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "offset": {"type": "integer", "minimum": 1},
                            "limit": {"type": "integer", "minimum": 1},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "description": "Write complete contents to a file, creating parent dirs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit",
                    "description": "Apply exact text replacement(s) to an existing file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "oldText": {"type": "string"},
                            "newText": {"type": "string"},
                            "edits": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "oldText": {"type": "string"},
                                        "newText": {"type": "string"},
                                    },
                                    "required": ["oldText", "newText"],
                                },
                            },
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a shell command in the workspace root.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout": {"type": "integer", "minimum": 1},
                        },
                        "required": ["command"],
                    },
                },
            },
        ]
    if harness == "claude_code":
        return [
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read a file from the local filesystem.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "offset": {"type": "integer", "minimum": 1},
                            "limit": {"type": "integer", "minimum": 1},
                        },
                        "required": ["file_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Write",
                    "description": "Write a file to the local filesystem.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["file_path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Edit",
                    "description": "Perform an exact string replacement in a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"},
                            "replace_all": {"type": "boolean"},
                        },
                        "required": ["file_path", "old_string", "new_string"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Bash",
                    "description": "Run a bash command in the workspace directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout": {"type": "integer", "minimum": 1},
                        },
                        "required": ["command"],
                    },
                },
            },
        ]
    if harness == "codex":
        return [
            {
                "type": "function",
                "function": {
                    "name": "shell",
                    "description": "Run a shell command in the workspace root.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "workdir": {"type": "string"},
                            "timeout_ms": {"type": "integer", "minimum": 1},
                        },
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "description": (
                        "Apply a unified Codex patch (*** Begin Patch ... *** End Patch) "
                        "to create, update, or delete files."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "patch": {"type": "string"},
                        },
                        "required": ["patch"],
                    },
                },
            },
        ]
    raise ValueError(f"unknown harness: {harness!r}")


def allowed_tool_names(harness: str) -> frozenset[str]:
    if harness == "pi":
        return PI_TOOL_NAMES
    if harness == "claude_code":
        return CLAUDE_CODE_TOOL_NAMES
    if harness == "codex":
        return CODEX_TOOL_NAMES
    if harness == "plain":
        return frozenset()
    raise ValueError(f"unknown harness: {harness!r}")


def build_messages(harness: str, user_prompt: str, effort: str = "high") -> list[dict[str, Any]]:
    """Build initial chat messages for a task in the chosen harness."""
    if harness not in SYSTEM_PROMPTS:
        raise ValueError(f"unknown harness: {harness!r}")
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[harness]},
        {"role": "user", "content": user_prompt},
    ]


def parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Parse tool call arguments from JSON string or dict."""
    if isinstance(raw_args, dict):
        return raw_args, None
    if not isinstance(raw_args, str):
        return None, f"arguments must be JSON string or dict, got {type(raw_args).__name__}"
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, "arguments JSON must decode to an object"
    return parsed, None


def detect_pi_leakage(harness: str, tool_name: str, args: dict[str, Any] | None) -> bool:
    """Return True if a non-Pi harness emitted a Pi-specific tool name or argument key."""
    if harness == "pi":
        return False
    if harness == "plain":
        return tool_name in PI_TOOL_NAMES
    if tool_name in PI_TOOL_NAMES:
        return True
    if isinstance(args, dict):
        if _PI_SIGNATURE_KEYS.intersection(args.keys()):
            return True
        if harness == "claude_code" and tool_name == "Edit" and ("oldText" in args or "newText" in args):
            return True
        if harness == "claude_code" and tool_name in ("Read", "Write", "Edit") and "path" in args:
            return True
    return False


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and len(val) > 0


def parse_codex_patch(patch_text: str) -> list[dict[str, Any]]:
    """Parse a minimal Codex '*** Begin Patch' block into canonical file ops."""
    lines = patch_text.splitlines()
    if not lines or lines[0].strip() != "*** Begin Patch":
        raise ValueError("patch must start with '*** Begin Patch'")
    if lines[-1].strip() != "*** End Patch":
        raise ValueError("patch must end with '*** End Patch'")

    ops: list[dict[str, Any]] = []
    i = 1
    end = len(lines) - 1
    while i < end:
        line = lines[i]
        if line.startswith("*** Add File: "):
            path = line[len("*** Add File: "):].strip()
            i += 1
            content_lines: list[str] = []
            while i < end and not lines[i].startswith("*** "):
                if not lines[i].startswith("+"):
                    raise ValueError(f"add file line must start with '+': {lines[i]!r}")
                content_lines.append(lines[i][1:])
                i += 1
            ops.append({"op": "write", "path": path, "content": "\n".join(content_lines) + ("\n" if content_lines else "")})
        elif line.startswith("*** Update File: "):
            path = line[len("*** Update File: "):].strip()
            i += 1
            hunks: list[tuple[list[str], list[str]]] = []
            old_buf: list[str] = []
            new_buf: list[str] = []
            while i < end and not lines[i].startswith("*** "):
                ln = lines[i]
                if ln.startswith("@@"):
                    if old_buf or new_buf:
                        hunks.append((old_buf, new_buf))
                        old_buf, new_buf = [], []
                elif ln.startswith(" "):
                    old_buf.append(ln[1:])
                    new_buf.append(ln[1:])
                elif ln.startswith("-"):
                    old_buf.append(ln[1:])
                elif ln.startswith("+"):
                    new_buf.append(ln[1:])
                else:
                    raise ValueError(f"invalid patch line: {ln!r}")
                i += 1
            if old_buf or new_buf:
                hunks.append((old_buf, new_buf))
            edits = [{"old": "\n".join(o), "new": "\n".join(n)} for o, n in hunks]
            if not edits:
                raise ValueError(f"update file {path!r} contains no hunks")
            ops.append({"op": "edit", "path": path, "edits": edits})
        elif line.startswith("*** Delete File: "):
            path = line[len("*** Delete File: "):].strip()
            ops.append({"op": "delete", "path": path})
            i += 1
        elif not line.strip():
            i += 1
        else:
            raise ValueError(f"unexpected patch directive: {line!r}")
    if not ops:
        raise ValueError("patch contains no file operations")
    return ops


def normalize_tool_call(harness: str, tool_name: str, raw_args: Any) -> dict[str, Any]:
    """Validate a harness-specific tool call and convert to canonical sandbox action(s).

    Returns:
      {
        "valid": bool,
        "pi_leak": bool,
        "error": str | None,
        "actions": list[dict],
      }
    """
    args, err = parse_tool_arguments(raw_args)
    pi_leak = detect_pi_leakage(harness, tool_name, args)
    if err is not None:
        return {"valid": False, "pi_leak": pi_leak, "error": err, "actions": []}
    assert args is not None

    allowed = allowed_tool_names(harness)
    if tool_name not in allowed:
        return {
            "valid": False,
            "pi_leak": pi_leak,
            "error": f"tool {tool_name!r} not allowed for harness {harness!r}",
            "actions": [],
        }
    if pi_leak:
        return {
            "valid": False,
            "pi_leak": True,
            "error": f"Pi-specific schema leakage detected in harness {harness!r}",
            "actions": [],
        }

    try:
        if harness == "pi":
            if tool_name == "read":
                if not _is_nonempty_str(args.get("path")):
                    raise ValueError("read requires nonempty string 'path'")
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{
                        "op": "read",
                        "path": args["path"],
                        "offset": args.get("offset"),
                        "limit": args.get("limit"),
                    }],
                }
            if tool_name == "write":
                if not _is_nonempty_str(args.get("path")) or not isinstance(args.get("content"), str):
                    raise ValueError("write requires 'path' and string 'content'")
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{"op": "write", "path": args["path"], "content": args["content"]}],
                }
            if tool_name == "edit":
                if not _is_nonempty_str(args.get("path")):
                    raise ValueError("edit requires nonempty string 'path'")
                if "edits" in args:
                    edits_in = args["edits"]
                    if not isinstance(edits_in, list) or not edits_in:
                        raise ValueError("edit.edits must be a nonempty list")
                    edits = []
                    for item in edits_in:
                        if not isinstance(item, dict) or not isinstance(item.get("oldText"), str) or not isinstance(item.get("newText"), str):
                            raise ValueError("each edits item requires string oldText and newText")
                        edits.append({"old": item["oldText"], "new": item["newText"]})
                elif isinstance(args.get("oldText"), str) and isinstance(args.get("newText"), str):
                    edits = [{"old": args["oldText"], "new": args["newText"]}]
                else:
                    raise ValueError("edit requires oldText/newText or edits[]")
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{"op": "edit", "path": args["path"], "edits": edits}],
                }
            if tool_name == "bash":
                if not _is_nonempty_str(args.get("command")):
                    raise ValueError("bash requires nonempty string 'command'")
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{"op": "bash", "command": args["command"], "timeout": args.get("timeout")}],
                }

        if harness == "claude_code":
            if tool_name == "Read":
                if not _is_nonempty_str(args.get("file_path")):
                    raise ValueError("Read requires nonempty string 'file_path'")
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{
                        "op": "read",
                        "path": args["file_path"],
                        "offset": args.get("offset"),
                        "limit": args.get("limit"),
                    }],
                }
            if tool_name == "Write":
                if not _is_nonempty_str(args.get("file_path")) or not isinstance(args.get("content"), str):
                    raise ValueError("Write requires 'file_path' and string 'content'")
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{"op": "write", "path": args["file_path"], "content": args["content"]}],
                }
            if tool_name == "Edit":
                if (
                    not _is_nonempty_str(args.get("file_path"))
                    or not isinstance(args.get("old_string"), str)
                    or not isinstance(args.get("new_string"), str)
                ):
                    raise ValueError("Edit requires file_path, old_string, new_string")
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{
                        "op": "edit",
                        "path": args["file_path"],
                        "edits": [{"old": args["old_string"], "new": args["new_string"]}],
                        "replace_all": bool(args.get("replace_all", False)),
                    }],
                }
            if tool_name == "Bash":
                if not _is_nonempty_str(args.get("command")):
                    raise ValueError("Bash requires nonempty string 'command'")
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{"op": "bash", "command": args["command"], "timeout": args.get("timeout")}],
                }

        if harness == "codex":
            if tool_name == "shell":
                cmd = args.get("command")
                if isinstance(cmd, list) and cmd and all(isinstance(c, str) for c in cmd):
                    import shlex
                    cmd_str = " ".join(shlex.quote(c) for c in cmd)
                elif _is_nonempty_str(cmd):
                    cmd_str = cmd
                else:
                    raise ValueError("shell requires nonempty list[str] or str 'command'")
                timeout_s = None
                if isinstance(args.get("timeout_ms"), int) and args["timeout_ms"] > 0:
                    timeout_s = max(1, (args["timeout_ms"] + 999) // 1000)
                return {
                    "valid": True,
                    "pi_leak": False,
                    "error": None,
                    "actions": [{
                        "op": "bash",
                        "command": cmd_str,
                        "workdir": args.get("workdir"),
                        "timeout": timeout_s,
                    }],
                }
            if tool_name == "apply_patch":
                if not _is_nonempty_str(args.get("patch")):
                    raise ValueError("apply_patch requires nonempty string 'patch'")
                actions = parse_codex_patch(args["patch"])
                return {"valid": True, "pi_leak": False, "error": None, "actions": actions}
    except ValueError as exc:
        return {"valid": False, "pi_leak": False, "error": str(exc), "actions": []}

    return {"valid": False, "pi_leak": False, "error": "unhandled tool call", "actions": []}


def convert_canonical_to_harness_call(harness: str, action: dict[str, Any]) -> dict[str, Any]:
    """Convert a canonical sandbox action into a harness-specific tool call dict."""
    op = action["op"]
    if harness == "pi":
        if op == "read":
            args = {"path": action["path"]}
            if action.get("offset") is not None:
                args["offset"] = action["offset"]
            if action.get("limit") is not None:
                args["limit"] = action["limit"]
            return {"name": "read", "arguments": args}
        if op == "write":
            return {"name": "write", "arguments": {"path": action["path"], "content": action["content"]}}
        if op == "edit":
            edits = action["edits"]
            if len(edits) == 1:
                return {
                    "name": "edit",
                    "arguments": {"path": action["path"], "oldText": edits[0]["old"], "newText": edits[0]["new"]},
                }
            return {
                "name": "edit",
                "arguments": {
                    "path": action["path"],
                    "edits": [{"oldText": e["old"], "newText": e["new"]} for e in edits],
                },
            }
        if op == "bash":
            return {"name": "bash", "arguments": {"command": action["command"]}}

    if harness == "claude_code":
        if op == "read":
            args = {"file_path": action["path"]}
            if action.get("offset") is not None:
                args["offset"] = action["offset"]
            if action.get("limit") is not None:
                args["limit"] = action["limit"]
            return {"name": "Read", "arguments": args}
        if op == "write":
            return {"name": "Write", "arguments": {"file_path": action["path"], "content": action["content"]}}
        if op == "edit":
            e = action["edits"][0]
            return {
                "name": "Edit",
                "arguments": {"file_path": action["path"], "old_string": e["old"], "new_string": e["new"]},
            }
        if op == "bash":
            return {"name": "Bash", "arguments": {"command": action["command"]}}

    if harness == "codex":
        if op == "bash":
            return {"name": "shell", "arguments": {"command": ["bash", "-lc", action["command"]]}}
        if op == "write":
            body = "\n".join("+" + ln for ln in action["content"].splitlines())
            patch = f"*** Begin Patch\n*** Add File: {action['path']}\n{body}\n*** End Patch"
            return {"name": "apply_patch", "arguments": {"patch": patch}}
        if op == "edit":
            chunks = ["*** Begin Patch", f"*** Update File: {action['path']}"]
            for e in action["edits"]:
                chunks.append("@@")
                for ln in e["old"].splitlines():
                    chunks.append("-" + ln)
                for ln in e["new"].splitlines():
                    chunks.append("+" + ln)
            chunks.append("*** End Patch")
            return {"name": "apply_patch", "arguments": {"patch": "\n".join(chunks)}}
        if op == "read":
            return {"name": "shell", "arguments": {"command": ["cat", action["path"]]}}

    raise ValueError(f"cannot convert action {op!r} to harness {harness!r}")


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def normalize_text_for_dedup(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())

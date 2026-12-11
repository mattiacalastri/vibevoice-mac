#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Adaptive compatibility: the user's own Claude Code fits VibeVoice to this Mac.

A fourth process, one-shot, spawned by the pill at startup. It never imports the
engine, the pill or autosend (invariant #9): it only writes files they read.

    probe()       what is on this Mac: installed apps (name + bundle id) and the
                  names of the projects Claude Code has worked in
    ask_claude()  the user's `claude -p`, with no tools, no MCP and no saved
                  session, reads those facts and proposes where a paste lands
                  blind, where autosend may press Return, and which project names
                  are worth biasing Whisper towards
    sanitize()    Claude proposes, the probe decides: a target that is not an
                  installed app, or a term that is not clean text, is dropped
    run()         writes ~/.vibevoice/adapt.json and a managed block on top of
                  ~/.vibevoice/dictionary.txt

Readers of adapt.json: engine.paste_targets() and autosend.target_apps(). Both
only ever ADD to their built-in lists, and a missing or broken file means the
built-in lists alone — adaptation is a bonus, never a dependency.

No `claude` on this Mac, or a failed call → the profile comes from the known
app families alone (`source: "fallback"`). With `--if-changed` nothing runs
unless the Mac changed (apps, projects, Claude Code appearing) or a fallback
profile is older than a day.

    python3 adapt.py [--if-changed] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

STATE_DIR = Path(os.path.expanduser("~")) / ".vibevoice"
ADAPT_FILE = STATE_DIR / "adapt.json"
DICT_FILE = STATE_DIR / "dictionary.txt"

APP_DIRS = ("/Applications", "/Applications/Utilities",
            "/System/Applications/Utilities", "~/Applications")
CLAUDE_DIRS = ("~/.local/bin", "~/.claude/local", "/opt/homebrew/bin",
               "/usr/local/bin", "~/.npm-global/bin")
MAX_APPS = 400
MAX_PROJECTS = 60
MAX_TERMS = 40
# Same 64 as engine.DICT_MAX_TERMS: the engine keeps only the FIRST 64 terms of
# dictionary.txt. Our block sits on top (Whisper favours the tail of its prompt,
# so the user's own terms keep the strong end) and never takes more than what is
# left after the user's terms — adapting must not push one of them out.
DICT_BUDGET = 64
CLAUDE_TIMEOUT = 180
FALLBACK_RETRY_S = 86400

BLOCK_BEGIN = "# >>> vibevoice adapt — managed block, rewritten by adapt.py"
BLOCK_END = "# <<< vibevoice adapt"

# Terminals, code editors and AI coding apps: bundle-id keyword → paste lands
# blind there (AX shows an AXGroup) and Return sends the prompt.
KNOWN_FAMILIES = ("antigravity", "terminal", "iterm", "vscode", "cursor", "warp",
                  "ghostty", "kitty", "alacritty", "wezterm", "zed", "windsurf",
                  "jetbrains", "sublimetext", "hyper", "tabby", "kiro", "trae",
                  "com.anthropic")
# Bundle-id segments too generic to identify one app.
GENERIC = frozenset({"com", "org", "net", "io", "app", "apple", "mac", "macos",
                     "www", "dev", "desktop", "editor", "code"})
_TARGET_RX = re.compile(r"^[a-z0-9._-]{3,60}$")

SCHEMA = {
    "type": "object",
    "properties": {
        "paste_targets": {"type": "array", "items": {"type": "string"}},
        "autosend_apps": {"type": "array", "items": {"type": "string"}},
        "dictionary_terms": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["paste_targets", "autosend_apps", "dictionary_terms"],
}

PROMPT = """You configure VibeVoice, a macOS dictation app for people who dictate \
prompts to AI coding agents. Below are facts read from this Mac. Reply ONLY with \
JSON matching the schema.

- paste_targets: for every installed terminal, code editor or AI coding app \
(including ones you recognise only by name), a lowercase substring of its bundle \
id that identifies it (e.g. "com.exafunction.windsurf"). Not browsers, not chat \
or office apps, not helpers, URL handlers or updaters.
- autosend_apps: the exact display names of the installed apps where pressing \
Return after a dictation sends a command or a prompt (terminals and AI coding \
apps). Copy the name exactly as listed. No helpers, URL handlers or updaters.
- dictionary_terms: up to {max_terms} proper names from the project list that a \
speech recogniser would likely misspell (brand names, invented words, CamelCase). \
Spell them as a human would write them. Skip ordinary words.

Facts:
{facts}
"""


# ── probe ─────────────────────────────────────────────────────────────────────

def _read_app(app: Path):
    try:
        with open(app / "Contents" / "Info.plist", "rb") as f:
            info = plistlib.load(f)
    except Exception:
        return None
    bundle = str(info.get("CFBundleIdentifier") or "")
    if not bundle:
        return None
    name = str(info.get("CFBundleDisplayName") or info.get("CFBundleName") or app.stem)
    return {"name": name, "bundle": bundle}


def probe_apps() -> list:
    seen, out = set(), []
    for d in APP_DIRS:
        try:
            entries = sorted(Path(os.path.expanduser(d)).glob("*.app"))
        except Exception:
            continue
        for app in entries:
            got = _read_app(app)
            if got and got["bundle"] not in seen:
                seen.add(got["bundle"])
                out.append(got)
    return out[:MAX_APPS]


def probe_projects() -> list:
    """Names of the folders Claude Code has worked in (~/.claude.json keys).

    Hidden folders and the home itself say nothing about the user's vocabulary.
    A leading emoji or symbol is stripped: «💼-prodotti» → «prodotti».
    """
    try:
        data = json.loads((Path.home() / ".claude.json").read_text())
        paths = list((data.get("projects") or {}).keys())
    except Exception:
        return []
    home = str(Path.home())
    seen, out = set(), []
    for p in paths:
        if p.rstrip("/") == home or any(part.startswith(".") for part in Path(p).parts):
            continue
        name = re.sub(r"^[^\w]+", "", Path(p).name).strip()
        if len(name) >= 3 and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out[:MAX_PROJECTS]


def find_claude():
    """The user's `claude` binary. The pill runs with launchd's bare PATH, so
    the usual install places are searched too; VIBEVOICE_CLAUDE overrides."""
    override = os.environ.get("VIBEVOICE_CLAUDE")
    if override:
        return override if os.access(override, os.X_OK) else None
    extra = os.pathsep.join(os.path.expanduser(d) for d in CLAUDE_DIRS)
    return shutil.which("claude", path=os.environ.get("PATH", "") + os.pathsep + extra)


def probe(claude=None) -> dict:
    return {"apps": probe_apps(), "projects": probe_projects(),
            "has_claude": bool(claude)}


def fingerprint(facts: dict) -> str:
    key = {"apps": sorted(f"{a['bundle']}|{a['name']}" for a in facts.get("apps", [])),
           "projects": sorted(facts.get("projects", [])),
           "has_claude": bool(facts.get("has_claude"))}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


# ── the user's Claude Code ────────────────────────────────────────────────────

def _parse(stdout: str):
    try:
        env = json.loads(stdout)
    except Exception:
        return None
    if not isinstance(env, dict) or env.get("is_error"):
        return None
    if isinstance(env.get("structured_output"), dict):
        return env["structured_output"]
    text = env.get("result")
    if not isinstance(text, str):
        return None
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        got = json.loads(text)
    except Exception:
        return None
    return got if isinstance(got, dict) else None


def ask_claude(facts: dict, claude: str, runner=subprocess.run, timeout=CLAUDE_TIMEOUT):
    """One headless call to the user's Claude Code. No tools, no MCP servers, no
    saved session, run from an empty temp dir: it can only read the facts it is
    given and answer. Any failure → None, never an exception."""
    prompt = PROMPT.format(max_terms=MAX_TERMS,
                           facts=json.dumps(facts, ensure_ascii=False, indent=1))
    base = [claude, "-p", prompt, "--output-format", "json", "--tools", "",
            "--strict-mcp-config", "--no-session-persistence",
            "--json-schema", json.dumps(SCHEMA)]
    # Spawned by the bundle's python: its PYTHON* home must not leak into the
    # CLI, and a pill started from inside a Claude Code session must not look
    # like a nested session to it.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PYTHON") and k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
    # --safe-mode: the user's hooks, plugins, CLAUDE.md and skills stay off, so
    # this lookup cannot trigger anything they configured (auth still works).
    # The small model first: a lookup, not a reasoning job. An older CLI
    # without one of these flags fails fast, so each retry drops one.
    safe = base + ["--safe-mode"]
    for cmd in (safe + ["--model", "haiku"], safe, base):
        try:
            with tempfile.TemporaryDirectory() as cwd:
                proc = runner(cmd, capture_output=True, text=True, timeout=timeout,
                              cwd=cwd, stdin=subprocess.DEVNULL, env=env)
        except Exception as e:
            print(f"adapt: claude did not answer: {e!r}", file=sys.stderr)
            return None
        if proc.returncode == 0:
            return _parse(proc.stdout)
        print(f"adapt: claude exit {proc.returncode}: {(proc.stderr or '')[-300:]}",
              file=sys.stderr)
    return None


# ── sanitize: Claude proposes, the probe decides ─────────────────────────────

def _strings(raw, key) -> list:
    val = raw.get(key) if isinstance(raw, dict) else None
    return [s for s in val if isinstance(s, str)] if isinstance(val, list) else []


def sanitize(raw, facts: dict, existing_terms=frozenset()) -> dict:
    bundles = [a["bundle"].lower() for a in facts.get("apps", [])]
    names = {a["name"].lower(): a["name"] for a in facts.get("apps", [])}

    targets = []
    for t in _strings(raw, "paste_targets"):
        t = t.strip().lower()
        if (_TARGET_RX.match(t) and t not in GENERIC and t not in targets
                and any(t in b for b in bundles)):
            targets.append(t)

    # autosend presses Return in these apps, so a name alone is not enough: the
    # app must also be a terminal/editor by its bundle id (an accepted target or
    # a known family). A misclassified Safari or Notes never gets armed.
    coding = targets + list(KNOWN_FAMILIES)
    by_name = {a["name"].lower(): a["bundle"].lower() for a in facts.get("apps", [])}
    apps = []
    for n in _strings(raw, "autosend_apps"):
        key = n.strip().lower()
        real = names.get(key)
        if real and real not in apps and any(t in by_name[key] for t in coding):
            apps.append(real)

    terms, seen = [], {t.lower() for t in existing_terms}
    for t in _strings(raw, "dictionary_terms"):
        t = " ".join(t.split())
        if (2 <= len(t) <= 40 and t.isprintable() and not t.startswith("#")
                and "\n" not in t and t.lower() not in seen):
            seen.add(t.lower())
            terms.append(t)
    return {"paste_targets": targets, "autosend_apps": apps,
            "dictionary_terms": terms[:MAX_TERMS]}


def from_families(facts: dict) -> dict:
    """The profile without Claude: installed apps of a known family."""
    targets, apps = [], []
    for a in facts.get("apps", []):
        b = a["bundle"].lower()
        for fam in KNOWN_FAMILIES:
            if fam in b:
                if fam not in targets:
                    targets.append(fam)
                if a["name"] not in apps:
                    apps.append(a["name"])
    return {"paste_targets": targets, "autosend_apps": apps, "dictionary_terms": []}


# ── dictionary: a managed block on top, the user's lines untouched ───────────

def _split_block(text: str):
    """(lines outside the managed block, block present).

    A BEGIN without its END (a hand edit, a torn write) is not a block: every
    line is kept as the user's, never cut from the marker to the end of file.
    """
    out, inside, found = [], False, False
    lines = text.splitlines(keepends=True)
    if not any(ln.rstrip("\n") == BLOCK_END for ln in lines):
        return lines, False
    for line in lines:
        s = line.rstrip("\n")
        if s == BLOCK_BEGIN:
            inside, found = True, True
            continue
        if inside and s == BLOCK_END:
            inside = False
            continue
        if not inside:
            out.append(line)
    return out, found


def user_terms() -> set:
    try:
        lines, _ = _split_block(DICT_FILE.read_text())
    except OSError:
        return set()
    return {ln.strip().lower() for ln in lines
            if ln.strip() and not ln.strip().startswith("#")}


def write_dictionary_block(terms: list) -> None:
    try:
        text = DICT_FILE.read_text()
    except OSError:
        text = ""
    rest, found = _split_block(text)
    if not terms and not found:
        return
    block = [BLOCK_BEGIN + "\n"] + [t + "\n" for t in terms] + [BLOCK_END + "\n"] if terms else []
    DICT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = DICT_FILE.with_name(DICT_FILE.name + ".tmp")
    tmp.write_text("".join(block + rest))
    os.replace(tmp, DICT_FILE)


# ── run ───────────────────────────────────────────────────────────────────────

def _previous() -> dict:
    try:
        prev = json.loads(ADAPT_FILE.read_text())
        return prev if isinstance(prev, dict) else {}
    except Exception:
        return {}


_FIND = object()


def run(facts=None, claude=_FIND, runner=subprocess.run, if_changed=False, dry_run=False):
    if claude is _FIND:
        claude = find_claude()
    if facts is None:
        facts = probe(claude)
    fp = fingerprint(facts)
    prev = _previous()
    if if_changed and prev.get("fingerprint") == fp:
        stale_fallback = (prev.get("source") == "fallback" and claude
                          and time.time() - float(prev.get("ts") or 0) > FALLBACK_RETRY_S)
        if not stale_fallback:
            return None

    mine = user_terms()
    answer = ask_claude(facts, claude, runner=runner) if claude else None
    base = from_families(facts)
    if answer is None:
        prof, source = base, "fallback"
    else:
        got = sanitize(answer, facts, existing_terms=mine)
        prof = {
            "paste_targets": list(dict.fromkeys(base["paste_targets"] + got["paste_targets"])),
            "autosend_apps": list(dict.fromkeys(base["autosend_apps"] + got["autosend_apps"])),
            "dictionary_terms": got["dictionary_terms"],
        }
        source = "claude"
    prof["dictionary_terms"] = prof["dictionary_terms"][:max(0, DICT_BUDGET - len(mine))]
    profile = {"version": 1, "ts": time.time(), "fingerprint": fp, "source": source, **prof}
    if dry_run:
        return profile

    ADAPT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ADAPT_FILE.with_name(ADAPT_FILE.name + ".tmp")
    tmp.write_text(json.dumps(profile, indent=2, ensure_ascii=False))
    os.replace(tmp, ADAPT_FILE)
    write_dictionary_block(profile["dictionary_terms"])
    return profile


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--if-changed", action="store_true",
                    help="do nothing if this Mac is the one already adapted to")
    ap.add_argument("--dry-run", action="store_true", help="print, write nothing")
    args = ap.parse_args(argv)
    try:
        prof = run(if_changed=args.if_changed, dry_run=args.dry_run)
    except Exception as e:   # one-shot helper: a crash must not reach the pill
        print(f"adapt: {e!r}", file=sys.stderr)
        return 0
    if prof is None:
        print("adapt: this Mac is unchanged, nothing to do", file=sys.stderr)
    else:
        print(json.dumps(prof, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

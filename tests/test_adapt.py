#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Adaptive compatibility: the user's own Claude Code fits VibeVoice to this Mac.

Never touches the live ~/.vibevoice/ and never runs the real `claude`: every
path is redirected into tmp_path and the CLI is a fake runner.
"""
from __future__ import annotations

import json
import subprocess

import pytest

import adapt
import engine


FACTS = {
    "apps": [
        {"name": "Terminal", "bundle": "com.apple.Terminal"},
        {"name": "Windsurf", "bundle": "com.exafunction.windsurf"},
        {"name": "Rio", "bundle": "com.raphaelamorim.rio"},
        {"name": "Safari", "bundle": "com.apple.Safari"},
    ],
    "projects": ["vibevoice", "Studio Nord", "lumenta"],
    "has_claude": True,
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(adapt, "STATE_DIR", tmp_path)
    monkeypatch.setattr(adapt, "ADAPT_FILE", tmp_path / "adapt.json")
    monkeypatch.setattr(adapt, "DICT_FILE", tmp_path / "dictionary.txt")
    return tmp_path


def _runner(payload=None, returncode=0, raise_exc=None, calls=None):
    def run(cmd, **kw):
        if calls is not None:
            calls.append(cmd)
        if raise_exc:
            raise raise_exc
        out = json.dumps(payload) if not isinstance(payload, str) else payload
        return subprocess.CompletedProcess(cmd, returncode, stdout=out, stderr="")
    return run


# ── sanitize: Claude proposes, the probe decides ─────────────────────────────

def test_paste_targets_must_belong_to_an_installed_app():
    raw = {"paste_targets": ["Windsurf", "com.raphaelamorim.rio", "notinstalled", "a"],
           "autosend_apps": [], "dictionary_terms": []}
    out = adapt.sanitize(raw, FACTS)
    assert out["paste_targets"] == ["windsurf", "com.raphaelamorim.rio"]


def test_autosend_apps_must_match_an_installed_app_name():
    raw = {"paste_targets": ["com.raphaelamorim.rio"],
           "autosend_apps": ["Windsurf", "Ghostty", "Rio"], "dictionary_terms": []}
    assert adapt.sanitize(raw, FACTS)["autosend_apps"] == ["Windsurf", "Rio"]


def test_autosend_never_arms_an_app_that_is_not_a_coding_app():
    """Return is pressed in these apps: a misclassified browser stays out."""
    raw = {"paste_targets": [], "autosend_apps": ["Safari", "Rio"], "dictionary_terms": []}
    assert adapt.sanitize(raw, FACTS)["autosend_apps"] == []


def test_dictionary_terms_are_cleaned_capped_and_deduped():
    terms = ["Lumenta", "lumenta", "two\nlines", "# comment", "x", "y" * 60,
             "Studio Nord"] + [f"Term{i}" for i in range(80)]
    raw = {"paste_targets": [], "autosend_apps": [], "dictionary_terms": terms}
    out = adapt.sanitize(raw, FACTS, existing_terms={"studio nord"})
    assert out["dictionary_terms"][0] == "Lumenta"
    assert "lumenta" not in out["dictionary_terms"]          # case-insensitive dedupe
    assert "Studio Nord" not in out["dictionary_terms"]         # already the user's own
    assert all("\n" not in t and not t.startswith("#") for t in out["dictionary_terms"])
    assert len(out["dictionary_terms"]) == adapt.MAX_TERMS


def test_garbage_shapes_give_an_empty_profile():
    out = adapt.sanitize({"paste_targets": "Windsurf", "autosend_apps": None}, FACTS)
    assert out == {"paste_targets": [], "autosend_apps": [], "dictionary_terms": []}


# ── ask_claude: the user's CLI, no tools, no session, bounded ────────────────

def test_ask_claude_runs_without_tools_or_mcp_and_reads_structured_output():
    calls = []
    want = {"paste_targets": ["windsurf"], "autosend_apps": [], "dictionary_terms": []}
    got = adapt.ask_claude(FACTS, "/fake/claude",
                           runner=_runner({"structured_output": want}, calls=calls))
    assert got == want
    cmd = calls[0]
    assert cmd[0] == "/fake/claude" and "-p" in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--no-session-persistence" in cmd and "--strict-mcp-config" in cmd


def test_ask_claude_accepts_json_in_the_result_text_even_fenced():
    want = {"paste_targets": [], "autosend_apps": ["Rio"], "dictionary_terms": []}
    env = {"result": "```json\n" + json.dumps(want) + "\n```"}
    assert adapt.ask_claude(FACTS, "/fake/claude", runner=_runner(env)) == want


def test_ask_claude_runs_in_safe_mode_and_drops_one_flag_per_retry():
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        if len(calls) < 3:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unknown option")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"structured_output": {"paste_targets": []}}), stderr="")

    assert adapt.ask_claude(FACTS, "/fake/claude", runner=run) == {"paste_targets": []}
    assert "--safe-mode" in calls[0] and "--model" in calls[0]
    assert "--safe-mode" in calls[1] and "--model" not in calls[1]
    assert "--safe-mode" not in calls[2]
    assert all(c[c.index("--tools") + 1] == "" for c in calls)


@pytest.mark.parametrize("runner", [
    _runner("not json"),
    _runner({"result": "sorry"}),
    _runner(raise_exc=subprocess.TimeoutExpired("claude", 1)),
    _runner(raise_exc=FileNotFoundError()),
])
def test_ask_claude_failure_is_none_never_an_exception(runner):
    assert adapt.ask_claude(FACTS, "/fake/claude", runner=runner) is None


# ── run: write the profile, adapt only when the Mac changed ──────────────────

def test_without_claude_the_profile_comes_from_known_families(home):
    facts = dict(FACTS, has_claude=False)
    prof = adapt.run(facts=facts, claude=None)
    assert prof["source"] == "fallback"
    assert "windsurf" in prof["paste_targets"]
    assert "Windsurf" in prof["autosend_apps"]
    assert json.loads((home / "adapt.json").read_text()) == prof
    assert not (home / "adapt.json.tmp").exists()


def test_with_claude_its_answer_is_merged_over_the_families(home):
    want = {"paste_targets": ["com.raphaelamorim.rio"], "autosend_apps": ["Rio"],
            "dictionary_terms": ["Lumenta"]}
    prof = adapt.run(facts=FACTS, claude="/fake/claude",
                     runner=_runner({"structured_output": want}))
    assert prof["source"] == "claude"
    assert {"windsurf", "com.raphaelamorim.rio"} <= set(prof["paste_targets"])
    assert {"Windsurf", "Rio"} <= set(prof["autosend_apps"])
    assert "Lumenta" in (home / "dictionary.txt").read_text()


def test_if_changed_skips_claude_when_the_mac_is_the_same(home):
    calls = []
    run = _runner({"structured_output": {}}, calls=calls)
    adapt.run(facts=FACTS, claude="/fake/claude", runner=run)
    assert adapt.run(facts=FACTS, claude="/fake/claude", runner=run, if_changed=True) is None
    assert len(calls) == 1
    adapt.run(facts=dict(FACTS, projects=["nuovo"]), claude="/fake/claude",
              runner=run, if_changed=True)
    assert len(calls) == 2


def test_a_failed_claude_still_writes_the_fallback(home):
    prof = adapt.run(facts=FACTS, claude="/fake/claude", runner=_runner("garbage"))
    assert prof["source"] == "fallback"


# ── dictionary: a managed block at the top, the user's lines untouched ───────

def test_dictionary_block_sits_on_top_and_keeps_the_user_lines(home):
    d = home / "dictionary.txt"
    d.write_text("# mio\nOrbitale\nVellumo\n")
    adapt.write_dictionary_block(["Lumenta", "Rio"])
    first = d.read_text()
    assert first.index("Lumenta") < first.index("Orbitale")   # Whisper keeps the TAIL
    assert first.endswith("Orbitale\nVellumo\n")
    adapt.write_dictionary_block(["Rio"])
    second = d.read_text()
    assert "Lumenta" not in second and second.count(adapt.BLOCK_BEGIN) == 1
    adapt.write_dictionary_block([])
    assert d.read_text() == "# mio\nOrbitale\nVellumo\n"


def test_adapted_terms_never_push_a_user_term_out_of_the_engine_cap(home):
    """The engine keeps the FIRST 64 terms; the block is on top, so it may only
    take what the user's own terms leave free."""
    mine = [f"Mio{i}" for i in range(adapt.DICT_BUDGET - 2)]
    (home / "dictionary.txt").write_text("\n".join(mine) + "\n")
    want = {"paste_targets": [], "autosend_apps": [],
            "dictionary_terms": ["Lumenta", "Orbitale", "Vellumo", "Quarzo"]}
    prof = adapt.run(facts=FACTS, claude="/fake/claude",
                     runner=_runner({"structured_output": want}))
    assert prof["dictionary_terms"] == ["Lumenta", "Orbitale"]
    engine_view = [ln for ln in (home / "dictionary.txt").read_text().splitlines()
                   if ln and not ln.startswith("#")][:adapt.DICT_BUDGET]
    assert set(mine) <= set(engine_view)


def test_a_begin_marker_without_its_end_never_cuts_the_user_lines(home):
    d = home / "dictionary.txt"
    d.write_text(f"{adapt.BLOCK_BEGIN}\nVecchio\nOrbitale\nVellumo\n")
    adapt.write_dictionary_block(["Rio"])
    text = d.read_text()
    assert text.startswith(adapt.BLOCK_BEGIN + "\nRio\n" + adapt.BLOCK_END + "\n")
    assert text.endswith("Orbitale\nVellumo\n")


def test_user_terms_are_read_outside_the_block_only(home):
    (home / "dictionary.txt").write_text("Orbitale\n# nota\n")
    adapt.write_dictionary_block(["Rio"])
    assert adapt.user_terms() == {"orbitale"}


# ── readers: the engine and autosend widen their lists from adapt.json ───────

def test_engine_paste_verdict_trusts_an_adapted_target(tmp_path, monkeypatch):
    f = tmp_path / "adapt.json"
    monkeypatch.setattr(engine, "ADAPT_FILE", f)
    assert engine.paste_verdict(True, False, "com.raphaelamorim.rio", None, True)[0] is False
    f.write_text(json.dumps({"paste_targets": ["com.raphaelamorim.rio"]}))
    assert engine.paste_verdict(True, False, "com.raphaelamorim.rio", None, True) == (True, "target")


@pytest.mark.parametrize("content", [None, "{broken", json.dumps({"paste_targets": "x"})])
def test_engine_falls_back_to_the_builtin_targets(tmp_path, monkeypatch, content):
    f = tmp_path / "adapt.json"
    if content is not None:
        f.write_text(content)
    monkeypatch.setattr(engine, "ADAPT_FILE", f)
    assert engine.paste_targets() == engine.PASTE_TARGETS


def test_autosend_target_apps_include_the_adapted_ones(tmp_path, monkeypatch):
    autosend = pytest.importorskip("autosend")
    f = tmp_path / "adapt.json"
    monkeypatch.setattr(autosend, "ADAPT_FILE", f)
    assert "Rio" not in autosend.target_apps()
    f.write_text(json.dumps({"autosend_apps": ["Rio"]}))
    assert "Rio" in autosend.target_apps() and "Terminal" in autosend.target_apps()

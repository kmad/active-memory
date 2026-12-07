"""Offline unit tests for src/active_memory/live/ (Recommendations A & B + plugin architecture)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from active_memory.live import (
    LIVE_PRESETS,
    FailureToRuleModule,
    GenericToolAdapter,
    LiveMemoryConfig,
    LiveMemoryContext,
    MemoryModule,
    ResourceRef,
    StepAdapter,
    StepEvent,
    WorkingSetModule,
    WorldStateModule,
    analyze_step,
    build_live_context,
    extract_structural_outline,
    is_live_arm,
    parse_exit_code,
)
from active_memory.scorer import HeuristicStepScorer
from active_memory.store import StepScore, TraceStep, TraceStore


# ---------------------------------------------------------------------------
# 1. parser.py tests
# ---------------------------------------------------------------------------


def test_parser_exit_codes_files_kinds_and_hazards():
    assert parse_exit_code("exit_code=0\nSTDOUT:\nok") == 0
    assert parse_exit_code("exit_code=127\nSTDERR:\nfoo: command not found") == 127
    assert parse_exit_code("no exit code here") is None

    # Read with sed line slice
    ev_sed = analyze_step(
        0,
        "bash",
        "sed -n '1,240p' ./interp.py",
        "exit_code=0\nSTDOUT:\ndef eval_expr(): pass\n",
    )
    assert ev_sed.read_files == ["interp.py"]
    assert ev_sed.edited_files == []
    assert ev_sed.command_kind == "file_read"
    assert ev_sed.metadata["read_slices"] == [("interp.py", "lines:1-240")]
    assert not ev_sed.is_error

    # Piped nl | sed slice
    ev_pipe = analyze_step(
        1,
        "bash",
        "nl -ba src/interp.py | sed -n '240,520p'",
        "exit_code=0\nSTDOUT:\n  240\tdef apply(): pass\n",
    )
    assert ev_pipe.read_files == ["src/interp.py"]
    assert ev_pipe.metadata["read_slices"] == [("src/interp.py", "lines:240-520")]

    # Write via cat > file and ignore /dev/null & 2>&1
    ev_write = analyze_step(
        2,
        "bash",
        "cat <<'EOF' > interp.py 2>/dev/null\nprint('hi')\nEOF",
        "exit_code=0",
    )
    assert ev_write.edited_files == ["interp.py"]
    assert ev_write.read_files == []
    assert ev_write.command_kind == "file_write"

    # Python inline read/write detection
    ev_py = analyze_step(
        3,
        "bash",
        """python3 -c "d=open('in.txt').read(); open('out.txt', 'w').write(d)" 2>&1""",
        "exit_code=0",
    )
    assert "in.txt" in ev_py.read_files
    assert "out.txt" in ev_py.edited_files
    assert ev_py.command_kind == "file_write"

    # sed -i, tee, cp, mv
    ev_multi_edit = analyze_step(
        4,
        "bash",
        "sed -i 's/a/b/g' a.py && cp a.py b.py && echo x | tee -a c.log >/dev/null",
        "exit_code=0",
    )
    assert ev_multi_edit.edited_files == ["a.py", "b.py", "c.log"]
    assert "/dev/null" not in ev_multi_edit.edited_files

    # Hazard detection EVEN WHEN exit_code == 0!
    ev_dpkg = analyze_step(
        5,
        "bash",
        "apt-get install -y jq || true",
        (
            "exit_code=0\nSTDERR:\n"
            "E: dpkg was interrupted, you must manually run 'dpkg --configure -a' to correct the problem.\n"
        ),
    )
    assert ev_dpkg.exit_code == 0
    assert ev_dpkg.is_error is True
    assert ev_dpkg.command_kind == "build_install"
    assert any("dpkg was interrupted" in h for h in ev_dpkg.hazards)

    # Other hazard patterns
    ev_haz = analyze_step(
        6,
        "bash",
        "pytest tests/",
        (
            "exit_code=1\nSTDOUT:\n"
            "Traceback (most recent call last):\n"
            "ModuleNotFoundError: No module named 'scipy'\n"
            "OUTPUT TRUNCATED\n"
        ),
    )
    assert ev_haz.command_kind == "test_verify"
    assert len(ev_haz.hazards) >= 3


def test_structural_outlines_python_scheme_fasta_and_json():
    py_src = (
        "exit_code=0\nSTDOUT:\n"
        "import os\n"
        "from pathlib import Path\n"
        "MAX_ITEMS = 100\n"
        "class Engine:\n"
        "    def run(self, x):\n"
        "        for i in range(10):\n"
        "            x += i\n"
        "        return x\n"
        "async def serve():\n"
        "    return True\n"
    )
    py_out = extract_structural_outline(py_src, file_hint="engine.py")
    assert "python" in py_out.lower()
    assert "class Engine:" in py_out
    assert "def run(self, x):" in py_out
    assert "async def serve():" in py_out
    assert "MAX_ITEMS = 100" in py_out

    scm_src = (
        "(define (eval-expr expr env)\n"
        "  (cond ((number? expr) expr)\n"
        "        (else (apply-fn expr env))))\n"
        "(define (apply-fn fn args)\n"
        "  (fn args))\n"
    )
    scm_out = extract_structural_outline(scm_src, file_hint="interp.scm")
    assert "scheme" in scm_out.lower()
    assert "(define (eval-expr" in scm_out
    assert "(define (apply-fn" in scm_out

    fasta_src = (
        ">seq1_alpha Homo sapiens kinase\n"
        "ACGTACGTACGT\n"
        "ACGTACGT\n"
        ">seq2_beta Mus musculus\n"
        "GGGAAACCC\n"
    )
    fa_out = extract_structural_outline(fasta_src, file_hint="proteins.fasta")
    assert "fasta" in fa_out.lower()
    assert ">seq1_alpha" in fa_out and "20 bp/aa" in fa_out
    assert ">seq2_beta" in fa_out and "9 bp/aa" in fa_out

    json_src = '{"version": "1.2", "targets": [1, 2, 3], "meta": {"a": 1}}'
    js_out = extract_structural_outline(json_src, file_hint="config.json")
    assert "'targets': list(3 items)" in js_out


# ---------------------------------------------------------------------------
# 2. WorkingSetModule (Rec A) tests
# ---------------------------------------------------------------------------


def test_working_set_multi_slice_no_thrash_supersede_and_outline():
    ctx = LiveMemoryContext(
        goal="Fix bug in interp.py",
        config=LiveMemoryConfig(
            recent_k=6,
            fresh_k=1,
            engage_chars=80_000,
            spill_chars=300,
            enable_working_set=True,
            working_set_files=2,
            working_set_file_max_chars=12000,
            working_set_max_chars=24000,
        ),
    )

    part1 = "exit_code=0\nSTDOUT:\n" + "\n".join(
        [f"def helper_{i}(x):\n    return x + {i}" for i in range(18)]
    )
    part2 = "exit_code=0\nSTDOUT:\n" + "\n".join(
        [f"def evaluator_{i}(y):\n    return y * {i}" for i in range(18)]
    )
    assert len(part1) > 400 and len(part2) > 400

    # Read first half and second half of interp.py
    ctx.add_step(0, "bash", "sed -n '1,240p' interp.py", part1)
    ctx.add_step(1, "bash", "sed -n '240,520p' interp.py", part2)
    # Run an unrelated command so BOTH step 0 and step 1 have age >= 1 (not fresh!)
    ctx.add_step(2, "bash", "pytest tests/test_interp.py", "exit_code=1\nSTDOUT:\nAssertionError: mismatch")

    rendered = ctx.render()
    assert "ACTIVE WORKING SET" in rendered
    # BOTH halves must stay dense (anti-thrashing despite fresh_k=1 and len > spill_chars=300!)
    assert "def helper_17(x):" in rendered
    assert "def evaluator_17(y):" in rendered
    assert "SUPERSEDED" not in rendered

    # Now read two OTHER files to evict step 0 (interp.py lines:1-240) and step 1 from 2-slot LRU
    other_a = "exit_code=0\nSTDOUT:\nclass Alpha:\n    def run(self):\n        return " + ("1 + " * 120) + "0\n"
    other_b = "exit_code=0\nSTDOUT:\nclass Beta:\n    def run(self):\n        return " + ("2 + " * 120) + "0\n"
    ctx.add_step(3, "bash", "cat alpha.py", other_a)
    ctx.add_step(4, "bash", "cat beta.py", other_b)

    rendered_evicted = ctx.render()
    # Evicted interp.py steps should render structural outlines with container/L2 pointer
    assert "[Structural Outline (python" in rendered_evicted
    assert "[container file: interp.py | full L2: trace.obs(0)]" in rendered_evicted

    # Now edit alpha.py -> step 3 must be marked SUPERSEDED!
    ctx.add_step(5, "bash", "cat > alpha.py <<'EOF'\nclass Alpha:\n    pass\nEOF", "exit_code=0")
    rendered_after_edit = ctx.render()
    assert "[SUPERSEDED by step #5: alpha.py was edited]" in rendered_after_edit
    assert "1 + 1 + 1" not in rendered_after_edit


# ---------------------------------------------------------------------------
# 3. WorldStateModule (Rec A) tests
# ---------------------------------------------------------------------------


def test_world_state_checklist_modified_files_and_hazard_resolution():
    goal = (
        "Complete the following tasks:\n"
        "- Repair broken dpkg state in the container\n"
        "- Update interp.py to handle tail recursion\n"
        "- Run pytest tests/test_interp.py and verify all tests pass\n"
    )
    ws = WorldStateModule(client=None, update_every=3, max_requirements=6)
    ws.on_init(goal)
    assert len(ws.requirements) == 3
    assert all(r.status == "UNVERIFIED" for r in ws.requirements)

    store = TraceStore()
    steps: list[TraceStep] = []

    def push(sid: int, action: str, obs: str) -> None:
        st = TraceStep(step_id=sid, actor="bash", action=action, observation=obs)
        store.append(st)
        steps.append(st)
        ev = analyze_step(sid, "bash", action, obs)
        ws.on_step(ev, store, steps)

    # Step 0: dpkg hazard even with exit_code=0
    push(0, "apt-get install -y jq || true", "exit_code=0\nSTDERR:\nE: dpkg was interrupted, run 'dpkg --configure -a'")
    assert any("dpkg" in k.lower() for k in ws.active_hazards)

    # Step 1: Resolve dpkg hazard cleanly
    push(1, "dpkg --configure -a", "exit_code=0\nSTDOUT:\nSetting up jq...")
    assert not ws.active_hazards
    assert len(ws.resolved_hazards) >= 1

    # Step 2: Edit interp.py
    push(2, "sed -i 's/old/new/' interp.py", "exit_code=0")
    assert ws.modified_files["interp.py"] == 2

    # Step 3: Run passing pytest
    push(3, "pytest tests/test_interp.py", "exit_code=0\nSTDOUT:\n3 passed in 0.1s")
    assert len(ws.test_events) == 1
    assert ws.test_events[0]["passed"] is True
    assert any(r.status == "PASSING" for r in ws.requirements)

    sections = ws.render_sections(steps, store)
    assert len(sections) == 1
    prio, text = sections[0]
    assert prio == 10
    assert "LIVE WORLD STATE & REQUIREMENT CHECKLIST" in text
    assert "interp.py [#2]" in text
    assert "Unresolved hazards:" not in text  # cleared!


# ---------------------------------------------------------------------------
# 4. FailureToRuleModule (Rec B) tests
# ---------------------------------------------------------------------------


def test_failure_to_rule_distillation_hypotheses_and_loop_guard():
    mod = FailureToRuleModule(client=None, max_rules=6, max_hypotheses=4, enable_loop_guard=True)
    mod.on_init("Fix package installation and tests")
    store = TraceStore()
    steps: list[TraceStep] = []

    def push(sid: int, action: str, obs: str, score: StepScore | None = None) -> None:
        st = TraceStep(step_id=sid, actor="bash", action=action, observation=obs, score=score)
        store.append(st)
        steps.append(st)
        ev = analyze_step(sid, "bash", action, obs, score=score)
        mod.on_step(ev, store, steps)

    # 1. Error/hazard triggers immediate rule distillation + active hypothesis
    push(0, "apt-get install -y curl", "exit_code=100\nSTDERR:\nE: dpkg was interrupted")
    assert len(mod.rules) == 1
    assert "dpkg --configure -a" in mod.rules[0].text
    assert "[#0]" in mod.rules[0].text
    assert len(mod.hypotheses) == 1
    assert mod.hypotheses[0].status == "ACTIVE"

    # 2. Jev invalidation signal refutes prior active hypothesis
    push(
        1,
        "cat /etc/apt/sources.list",
        "exit_code=0\nSTDOUT:\nActually sources.list is overridden by local mirror",
        score=StepScore(advances_goal=0.70, is_dead_end=0.10, invalidates_prior=0.82),
    )
    assert mod.hypotheses[0].status == "REFUTED"
    assert "[#1]" in mod.hypotheses[0].evidence

    # 3. File re-read thrash: reading interp.py 3 times in last 6 steps with 0 edits
    push(2, "sed -n '1,100p' interp.py", "exit_code=0\nSTDOUT:\nline1")
    push(3, "sed -n '101,200p' interp.py", "exit_code=0\nSTDOUT:\nline101")
    assert mod.loop_alert is None
    push(4, "sed -n '201,300p' interp.py", "exit_code=0\nSTDOUT:\nline201")
    assert mod.loop_alert is not None
    assert "File re-read thrash" in mod.loop_alert
    assert "interp.py" in mod.loop_alert

    rendered_sections = mod.render_sections(steps, store)
    assert rendered_sections[0][0] == 0
    assert "LIVE LEARNING ALERT: LOOP / THRASH DETECTED" in rendered_sections[0][1]

    # 4. Editing interp.py breaks the thrash pattern and auto-clears the alert!
    push(5, "cat > interp.py <<'EOF'\nprint('fixed')\nEOF", "exit_code=0")
    assert mod.loop_alert is None

    # 5. Command repetition loop (Jaccard >= 0.70 with failing command in last 4 steps)
    push(6, "pytest tests/test_core.py -k parse", "exit_code=1\nSTDOUT:\nAssertionError: fail")
    push(7, "pytest tests/test_core.py -k parse", "exit_code=1\nSTDOUT:\nAssertionError: fail")
    assert mod.loop_alert is not None
    assert "Command repetition loop" in mod.loop_alert


# ---------------------------------------------------------------------------
# 5. LiveMemoryContext + registry.py + custom plugin + TraceStore/REPL tests
# ---------------------------------------------------------------------------


class _CustomProbeModule(MemoryModule):
    name = "custom_probe"

    def __init__(self) -> None:
        self.inited_goal = ""
        self.events_seen = 0

    def on_init(self, goal: str, tracker: Any = None) -> None:
        self.inited_goal = goal

    def on_step(self, event: StepEvent, store: TraceStore, steps: list[TraceStep], tracker: Any = None) -> None:
        self.events_seen += 1

    def render_sections(self, steps: list[TraceStep], store: TraceStore) -> list[tuple[int, str]]:
        return [(60, f"=== CUSTOM PROBE FOOTER (seen={self.events_seen}) ===")]

    def stats(self) -> dict[str, Any]:
        return {"events_seen": self.events_seen}


def test_registry_presets_custom_plugin_and_repl_integration():
    assert is_live_arm("live_mem_a")
    assert is_live_arm("live_mem_b")
    assert is_live_arm("live_mem_ab")
    assert not is_live_arm("rlm_sqlite_shaped")
    assert set(LIVE_PRESETS.keys()) == {"live_mem_a", "live_mem_b", "live_mem_ab"}

    with pytest.raises(ValueError):
        build_live_context("unknown_arm", goal="g")
    with pytest.raises(ValueError):
        build_live_context("live_mem_a", goal="g", overrides={"nonexistent_knob": 1})

    # Verify preset module wiring
    ctx_a = build_live_context("live_mem_a", goal="Check A. Verify A. Test A.")
    assert {m.name for m in ctx_a.modules} == {"working_set", "world_state"}

    ctx_b = build_live_context("live_mem_b", goal="Check B.")
    assert {m.name for m in ctx_b.modules} == {"failure_learning"}

    # Full Rec A + Rec B + custom plugin + watermark shaping + TraceREPL
    probe = _CustomProbeModule()
    ctx_ab = build_live_context(
        "live_mem_ab",
        goal="- Fix parser.py\n- Pass pytest suite\n- Ensure clean exit",
        scorer=HeuristicStepScorer(),
        overrides={
            "recent_k": 2,
            "fresh_k": 1,
            "engage_chars": 350,
            "spill_chars": 150,
            "fold_every": 3,
            "working_set_files": 2,
        },
        extra_modules=[probe],
    )
    assert probe.inited_goal.startswith("- Fix parser.py")
    assert {m.name for m in ctx_ab.modules} == {"working_set", "world_state", "failure_learning", "custom_probe"}

    # Turn-0 render still includes WorldState checklist + custom footer
    r0 = ctx_ab.render()
    assert "LIVE WORLD STATE & REQUIREMENT CHECKLIST" in r0
    assert "CUSTOM PROBE FOOTER (seen=0)" in r0

    # Add steps crossing watermark
    hot_file_body = "exit_code=0\nSTDOUT:\n" + "\n".join([f"def parse_tok_{i}(s): return s[{i}]" for i in range(15)])
    ctx_ab.add_step(0, "bash", "cat parser.py", hot_file_body)
    ctx_ab.add_step(1, "bash", "pytest tests/test_parser.py", "exit_code=1\nSTDOUT:\nAssertionError: token mismatch\n" + ("noise " * 60))
    for i in range(2, 6):
        ctx_ab.add_step(i, "bash", f"grep -rn missing_{i} src/", f"exit_code=1\nSTDOUT:\nSEARCH 'missing_{i}': 0 matches.\n" + ("pad " * 40))

    rendered = ctx_ab.render()
    assert "LIVE WORLD STATE & REQUIREMENT CHECKLIST" in rendered
    assert "LEARNED TASK RULES & HYPOTHESIS LEDGER" in rendered
    assert "ACTIVE WORKING SET" in rendered
    assert "SEMANTIC STATE FOLD" in rendered
    # Step 0 (parser.py) is outside recent_k=2 but still hot in WorkingSetModule -> pinned dense!
    assert "HOT WORKING-SET FILES" in rendered
    assert "def parse_tok_14(s):" in rendered
    assert "CUSTOM PROBE FOOTER (seen=6)" in rendered

    # TraceStore + TraceREPL compatibility
    fts_out = ctx_ab.repl.run("trace.fts('token mismatch')")
    assert "'step_id': 1" in fts_out and "mismatch" in fts_out
    obs0 = ctx_ab.repl.run("'parse_tok_14' in trace.obs(0)")
    assert obs0.strip() == "True"

    # Stats structure
    st = ctx_ab.stats()
    assert st["arm"] == "live_mem_ab"
    assert st["total_steps"] == 6
    assert set(st["modules"].keys()) == {"working_set", "world_state", "failure_learning", "custom_probe"}
    assert st["modules"]["custom_probe"]["events_seen"] == 6
    assert st["modules"]["failure_learning"]["rules_count"] >= 1


def test_llm_json_paths_and_usage_tracker_accounting():
    """Verify WorldStateModule and FailureToRuleModule LLM JSON paths track usage as compaction."""
    from types import SimpleNamespace
    from active_memory.llm import UsageTracker

    responses = iter(
        [
            # 1. WorldStateModule.on_init checklist extraction
            '```json\n["Fix dpkg state", "Patch parser.py", "Pass pytest"]\n```',
            # 2. FailureToRuleModule._distill_llm on error step
            (
                '{"new_rule": "Run dpkg --configure -a before apt [#0]", '
                '"hypothesis_updates": [{"statement": "dpkg lock blocks installs", "status": "ACTIVE", "evidence": "[#0]"}]}'
            ),
            # 3. WorldStateModule._update_requirements_llm on step 2 (update_every=2)
            '[{"id": "R1", "status": "PASSING", "evidence": "[#1]"}]',
        ]
    )

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            content = next(responses)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=40),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    tracker = UsageTracker()

    ctx = build_live_context(
        "live_mem_ab",
        goal="Fix dpkg, patch parser.py, pass pytest.",
        client=fake_client,  # type: ignore[arg-type]
        overrides={"world_state_update_every": 2},
        tracker=tracker,
    )
    ctx.add_step(
        0,
        "bash",
        "apt-get install -y jq",
        "exit_code=100\nSTDERR:\nE: dpkg was interrupted",
        tracker=tracker,
    )
    ctx.add_step(
        1,
        "bash",
        "dpkg --configure -a",
        "exit_code=0\nSTDOUT:\nSetting up jq...",
        tracker=tracker,
    )

    assert tracker.compaction_calls == 3
    assert tracker.compaction_prompt_tokens == 360
    assert tracker.compaction_completion_tokens == 120
    assert tracker.llm_calls == 0

    ws = ctx.get_module("world_state")
    fl = ctx.get_module("failure_learning")
    assert isinstance(ws, WorldStateModule)
    assert isinstance(fl, FailureToRuleModule)
    assert ws.requirements[0].status == "PASSING"
    assert not ws.active_hazards
    assert any("dpkg --configure -a" in r.text for r in fl.rules)
    assert any(h.statement == "dpkg lock blocks installs" for h in fl.hypotheses)


def test_working_set_reread_supersede_and_extra_outlines():
    ws = WorkingSetModule(max_files=2, max_file_chars=2000, max_total_chars=2500)
    store = TraceStore()
    steps: list[TraceStep] = []

    def push(sid: int, action: str, obs: str) -> TraceStep:
        st = TraceStep(step_id=sid, actor="bash", action=action, observation=obs)
        store.append(st)
        steps.append(st)
        ws.on_step(analyze_step(sid, "bash", action, obs), store, steps)
        return st

    s0 = push(0, "sed -n '1,100p' app.py", "x" * 1800)
    s1 = push(1, "sed -n '1,100p' app.py", "y" * 1800)
    assert ws.is_superseded(s0) == "[SUPERSEDED by step #1: app.py was re-read]"
    assert ws.is_superseded(s1) is None

    # Second distinct file fits within max_total_chars partially (2500 - 1800 = 700)
    s2 = push(2, "cat util.py", "z" * 1800)
    assert ws.should_keep_dense(s2, 2, 3) == 2000
    assert ws.should_keep_dense(s1, 1, 3) == 700

    # GenBank & Markdown outlines
    gb = "LOCUS       SCU49845     5028 bp\nFEATURES             Location/Qualifiers\n     gene            1..206\n                     /gene=\"TCP1\"\nORIGIN\n        1 gatcctcc\n"
    gb_out = extract_structural_outline(gb, file_hint="seq.gbk")
    assert "genbank" in gb_out.lower() and "LOCUS" in gb_out and "/gene=\"TCP1\"" in gb_out

    md = "# Title\nbody\n## Section A\ntext\n### Sub\n"
    md_out = extract_structural_outline(md, file_hint="README.md")
    assert "markdown" in md_out.lower() and "# Title" in md_out and "## Section A" in md_out


# ---------------------------------------------------------------------------
# 6. Targeted integration & edge-case tests
# ---------------------------------------------------------------------------


def test_parser_thought_prefix_and_heredoc():
    from active_memory.live.parser import classify_command_kind, extract_file_slices

    action = (
        "[THOUGHT] I will inspect bar.py and maybe run pytest later\n"
        "cat > /app/foo.py <<'PY'\n"
        "cat /etc/passwd\n"
        "sed -n '1,20p' secret.txt\n"
        "PY"
    )
    read_slices, edited_files = extract_file_slices(action)
    read_files = [p for p, _ in read_slices]

    assert edited_files == ["/app/foo.py"]
    assert read_files == []
    assert "bar.py" not in read_files
    assert "/etc/passwd" not in read_files
    assert "secret.txt" not in read_files
    assert classify_command_kind(action, read_files, edited_files) == "file_write"

    # Also verify [THOUGHT] keywords (e.g. pytest / apt-get) do not misclassify a plain file read
    read_action = "[THOUGHT] After running pytest and apt-get install, inspect bar.py\ncat /app/foo.py"
    rs2, ed2 = extract_file_slices(read_action)
    rf2 = [p for p, _ in rs2]
    assert rf2 == ["/app/foo.py"]
    assert ed2 == []
    assert "bar.py" not in rf2
    assert classify_command_kind(read_action, rf2, ed2) == "file_read"


def test_live_context_aged_action_truncation():
    ctx = build_live_context("live_mem_ab", goal="Write a large script cleanly")

    body_lines = [f"line_{i:04d} = 'payload_segment_{i:04d}_abcdef'" for i in range(65)]
    heredoc_action = "cat > /app/gen.py <<'PY'\n" + "\n".join(body_lines) + "\nPY"
    assert len(heredoc_action) >= 2500

    step = ctx.add_step(0, "bash", heredoc_action, "exit_code=0")

    # Fresh tip keeps the full 2,500+ char heredoc action verbatim
    fresh_body = ctx._render_step_body(step, is_fresh=True, idx=0, total=1)
    assert heredoc_action in fresh_body
    assert "action truncated" not in fresh_body
    assert "line_0032 = 'payload_segment_0032_abcdef'" in fresh_body

    # Aged step truncates the large action cleanly with an L2 step pointer
    aged_body = ctx._render_step_body(step, is_fresh=False, idx=0, total=2)
    assert "action truncated" in aged_body
    assert "L2 step #0" in aged_body
    assert "cat > /app/gen.py <<'PY'" in aged_body
    assert aged_body.endswith("OBSERVATION: exit_code=0")
    assert "line_0032 = 'payload_segment_0032_abcdef'" not in aged_body
    assert len(aged_body) < len(fresh_body)


def test_harbor_agent_live_wiring_and_coercion(tmp_path, monkeypatch):
    import asyncio
    from pathlib import Path

    from harbor.models.agent.context import AgentContext

    import active_memory.harbor_agent as ha
    from active_memory.harbor_agent import ActiveMemoryAgent, _coerce_override_value

    # Verify CLI string coercion helper
    assert _coerce_override_value("true") is True
    assert _coerce_override_value("False") is False
    assert _coerce_override_value("4") == 4
    assert _coerce_override_value("0.75") == 0.75
    assert _coerce_override_value("openai/gpt-6-luna") == "openai/gpt-6-luna"
    assert _coerce_override_value(7) == 7

    agent = ActiveMemoryAgent(
        logs_dir=Path(tmp_path),
        model_name="openrouter/openai/gpt-6.1-terra",
        arm="live_mem_ab",
        max_turns=0,
        working_set_files="4",
        enable_loop_guard="false",
    )
    assert agent.arm == "live_mem_ab"
    assert agent.llm_model == "openai/gpt-6.1-terra"
    assert agent.extra_kwargs == {"working_set_files": "4", "enable_loop_guard": "false"}

    # Capture the LiveMemoryContext built inside ActiveMemoryAgent.run with zero network calls
    captured: dict[str, Any] = {}
    orig_build = ha.build_live_context

    def _spy_build_live_context(arm: str, goal: str, **kwargs: Any) -> LiveMemoryContext:
        ctx = orig_build(arm, goal, **kwargs)
        captured["ctx"] = ctx
        captured["overrides"] = dict(kwargs.get("overrides") or {})
        return ctx

    monkeypatch.setattr(ha, "make_openrouter_client", lambda: None)
    monkeypatch.setattr(ha, "_get_scorer", lambda: None)
    monkeypatch.setattr(ha, "build_live_context", _spy_build_live_context)

    agent_ctx = AgentContext()
    asyncio.run(agent.run("Verify live wiring", environment=None, context=agent_ctx))  # type: ignore[arg-type]

    assert "ctx" in captured
    ctx: LiveMemoryContext = captured["ctx"]
    assert captured["overrides"]["working_set_files"] == 4
    assert captured["overrides"]["enable_loop_guard"] is False
    assert ctx.live_cfg.working_set_files == 4
    assert ctx.live_cfg.enable_loop_guard is False
    assert ctx.live_cfg.enable_failure_learning is True

    ws = ctx.get_module("working_set")
    fl = ctx.get_module("failure_learning")
    assert isinstance(ws, WorkingSetModule)
    assert isinstance(fl, FailureToRuleModule)
    assert ws.max_files == 4
    assert fl.enable_loop_guard is False
    assert agent_ctx.metadata is not None
    assert agent_ctx.metadata["arm"] == "live_mem_ab"
    assert (Path(tmp_path) / "active_memory_metrics.json").exists()


# ---------------------------------------------------------------------------
# 7. Cross-domain ResourceRef + StepAdapter & Rec B v2 tests
# ---------------------------------------------------------------------------


def test_generic_tool_adapter_sql_and_logs():
    adapter = GenericToolAdapter()

    # 1. run_sql -> table ResourceRef + tabular compression
    sql_args = {"sql": "SELECT invoice_id, amount_cents, status FROM invoices WHERE status = 'open'"}
    sql_action = f"run_sql({json.dumps(sql_args, sort_keys=True)})"
    sql_obs = "\n".join(
        [
            "invoice_id | amount_cents | status",
            *[f"INV-{i:03d} | {15000 + i * 500} | open" for i in range(1, 14)],
            "INV-014 | 99000 | AUDIT_OVERRIDE",
            "INV-015 | 21000 | open",
        ]
    )
    ev_sql = adapter.parse(
        0,
        "tool",
        sql_action,
        sql_obs,
        metadata={"tool_name": "run_sql", "tool_args": sql_args},
    )
    assert ev_sql.event_kind == "read"
    assert not ev_sql.is_error
    assert ev_sql.hazards == []
    assert ev_sql.metadata["tool_name"] == "run_sql"
    assert ev_sql.metadata["tool_args"] == sql_args
    assert len(ev_sql.resources) == 1
    assert ev_sql.resources[0].kind == "table"
    assert ev_sql.resources[0].uri == "invoices"
    assert ev_sql.resources[0].slice_key.startswith("query:")
    assert ev_sql.resources[0].op == "read"

    # 2. read_log with eval_live.py noise lines (`code=503`) -> log ResourceRef, NO false HTTP-503 hazard
    read_log_args = {"log_name": "billing_01.log", "start_line": 1, "num_lines": 50}
    read_log_action = f"read_log({json.dumps(read_log_args, sort_keys=True)})"
    log_obs = "\n".join(
        [
            "2026-11-10T01:00:01Z [INFO] billing_01: heartbeat pool=12 lag=0",
            "2026-11-10T01:00:02Z [WARN] billing_01: retry_transient upstream=billing_01-edge code=503 attempt=2 backoff_ms=340",
            "2026-11-10T01:00:03Z [DEBUG] billing_01: metrics_flush batch=412 rows=5 compressed_bytes=9120",
            "2026-11-10T01:00:04Z [WARN] billing_01: retry_transient upstream=billing_01-edge code=503 attempt=3 backoff_ms=510",
            "2026-11-10T01:00:05Z [INFO] billing_01: worker_poll partition=3 offset=42100 lag=1 status=nominal",
            "2026-11-10T01:00:06Z [INFO] billing_01: AUDIT adjustment ADJ-77 REVOKED by finance_controller",
            *[
                f"2026-11-10T01:00:{10 + i:02d}Z [INFO] billing_01: worker_poll partition={i} offset={50000 + i} lag=0 status=nominal"
                for i in range(10)
            ],
        ]
    )
    ev_log = adapter.parse(
        1,
        "tool",
        read_log_action,
        log_obs,
        metadata={"tool_name": "read_log", "tool_args": read_log_args},
    )
    assert ev_log.event_kind == "read"
    assert not ev_log.is_error
    assert ev_log.hazards == []
    assert ev_log.resources == [
        ResourceRef(kind="log", uri="billing_01.log", slice_key="lines:1-50", op="read")
    ]

    # 3. search_log -> log ResourceRef with search slice_key
    search_args = {"log_name": "billing_01.log", "pattern": "REVOKED"}
    ev_search = adapter.parse(
        2,
        "tool",
        f"search_log({json.dumps(search_args, sort_keys=True)})",
        "Line 6: AUDIT adjustment ADJ-77 REVOKED by finance_controller",
        metadata={"tool_name": "search_log", "tool_args": search_args},
    )
    assert ev_search.resources == [
        ResourceRef(kind="log", uri="billing_01.log", slice_key="search:REVOKED", op="read")
    ]
    assert not ev_search.is_error

    # 4. list_artifacts -> artifact ResourceRef
    ev_list = adapter.parse(
        3,
        "tool",
        "list_artifacts()",
        "Tables: accounts, invoices, payments\nLogs: billing_01.log",
        metadata={"tool_name": "list_artifacts", "tool_args": {}},
    )
    assert ev_list.event_kind == "inspect"
    assert ev_list.resources == [
        ResourceRef(kind="artifact", uri="list_artifacts", slice_key="full", op="read")
    ]

    # 5. SQL error hazard detection & clearing (both adapter-level and WorldStateModule-level)
    bad_sql_args = {"sql": "SELECT nonexistent_col FROM invoices"}
    ev_sql_err = adapter.parse(
        4,
        "tool",
        f"run_sql({json.dumps(bad_sql_args, sort_keys=True)})",
        "SQL ERROR: no such column: nonexistent_col",
        metadata={"tool_name": "run_sql", "tool_args": bad_sql_args},
    )
    assert ev_sql_err.is_error is True
    assert any("SQL ERROR:" in h for h in ev_sql_err.hazards)
    assert adapter.clears_hazard("SQL ERROR:", ev_sql_err) is False
    assert adapter.clears_hazard("SQL ERROR:", ev_log) is False
    assert adapter.clears_hazard("SQL ERROR:", ev_sql) is True

    ws = WorldStateModule(client=None, adapter=adapter)
    ws.on_init("Verify open invoices and revoked adjustments")
    store = TraceStore()
    steps: list[TraceStep] = []
    for ev in (ev_sql_err, ev_sql):
        st = TraceStep(step_id=ev.step_id, actor=ev.actor, action=ev.action, observation=ev.observation)
        store.append(st)
        steps.append(st)
        ws.on_step(ev, store, steps)
    assert not ws.active_hazards
    assert any(hkey == "SQL ERROR:" for hkey, _ in ws.resolved_hazards)

    # 6. Tabular and log compress_decayed formatting
    tab_compressed = adapter.compress_decayed(sql_obs, resource=ev_sql.resources[0], max_chars=900)
    assert tab_compressed is not None
    assert "[Tabular Summary (" in tab_compressed
    assert "invoices" in tab_compressed
    assert "Header: invoice_id | amount_cents | status" in tab_compressed
    assert "AUDIT_OVERRIDE" in tab_compressed

    log_compressed = adapter.compress_decayed(log_obs, resource=ev_log.resources[0], max_chars=900)
    assert log_compressed is not None
    assert "[Log Summary (" in log_compressed
    assert "billing_01.log" in log_compressed
    assert "REVOKED" in log_compressed


def test_working_set_url_caching_and_superseding():
    ctx = build_live_context(
        "live_mem_a",
        goal="Query GitHub and HuggingFace APIs to determine top MTEB leaderboard models",
        overrides={
            "recent_k": 8,
            "fresh_k": 1,
            "engage_chars": 80_000,
            "spill_chars": 250,
            "working_set_files": 2,
            "working_set_file_max_chars": 8000,
            "working_set_max_chars": 16000,
        },
    )
    ws = ctx.get_module("working_set")
    assert isinstance(ws, WorkingSetModule)

    commits_payload_v1 = json.dumps(
        [
            {"sha": f"abc{i:04d}", "author": f"dev{i}", "message": f"Add benchmark model v{i}"}
            for i in range(14)
        ]
    )
    assert len(commits_payload_v1) > 400

    # Step 0: Pure HTTP/API fetch via requests.get
    ctx.add_step(
        0,
        "bash",
        'python3 -c \'import requests; print(requests.get("https://api.github.com/repos/embeddings-benchmark/mteb/commits").text)\'',
        f"exit_code=0\nSTDOUT:\n{commits_payload_v1}",
    )
    # Step 1: Unrelated command so step 0 has age=1 (no longer fresh)
    ctx.add_step(1, "bash", 'python3 -c "print(\'inspecting commits\')"', "exit_code=0\nSTDOUT:\ninspecting commits")

    st_after_1 = ws.stats()
    assert st_after_1["hot_entries"] == 1
    assert "url:api.github.com/repos/embeddings-benchmark/mteb/commits:full" in st_after_1["hot_resources"]

    rendered_hot = ctx.render()
    assert "ACTIVE WORKING SET" in rendered_hot
    assert "url:api.github.com/repos/embeddings-benchmark/mteb/commits" in rendered_hot
    # Must stay dense despite age=1 and len > spill_chars=250
    assert "abc0013" in rendered_hot
    assert "SUPERSEDED" not in rendered_hot

    # Step 2: Redundant re-fetch of same URL (noisy ts query param canonicalizes to same slice_key)
    commits_payload_v2 = json.dumps(
        [
            {"sha": f"def{i:04d}", "author": f"maintainer{i}", "message": f"Update leaderboard entry {i}"}
            for i in range(14)
        ]
    )
    ctx.add_step(
        2,
        "bash",
        'python3 -c \'import requests; print(requests.get("https://api.github.com/repos/embeddings-benchmark/mteb/commits?ts=1730000").text)\'',
        f"exit_code=0\nSTDOUT:\n{commits_payload_v2}",
    )
    rendered_superseded = ctx.render()
    assert "[SUPERSEDED by step #2: url:api.github.com/repos/embeddings-benchmark/mteb/commits was re-read]" in rendered_superseded
    assert "abc0013" not in rendered_superseded
    assert "def0013" in rendered_superseded
    assert ws.stats()["superseded_steps"] >= 1

    # Steps 3 & 4: Fetch 2 other API endpoints to evict step 2 from 2-slot LRU -> JSON compression on eviction
    hf_payload = json.dumps(
        {
            "id": "mteb/results",
            "downloads": 54000,
            "siblings": [{"rfilename": f"model_{i}.json"} for i in range(25)],
            "tags": ["mteb", "leaderboard", "embeddings"],
        }
    )
    releases_payload = json.dumps(
        [{"tag_name": f"v1.{i}.0", "name": f"Release 1.{i}.0", "draft": False} for i in range(15)]
    )
    ctx.add_step(
        3,
        "bash",
        'python3 -c \'import requests; print(requests.get("https://huggingface.co/api/datasets/mteb/results").text)\'',
        f"exit_code=0\nSTDOUT:\n{hf_payload}",
    )
    ctx.add_step(
        4,
        "bash",
        'python3 -c \'import requests; print(requests.get("https://api.github.com/repos/embeddings-benchmark/mteb/releases").text)\'',
        f"exit_code=0\nSTDOUT:\n{releases_payload}",
    )

    rendered_evicted = ctx.render()
    assert "[JSON Summary (array, 14 items, api.github.com/repos/embeddings-benchmark/mteb/commits)]" in rendered_evicted
    assert "[resource: url:api.github.com/repos/embeddings-benchmark/mteb/commits | full L2: trace.obs(2)]" in rendered_evicted
    assert ws.stats()["hot_entries"] == 2
    assert ws.stats()["outlines_rendered"] >= 1


def test_failure_learning_v2_cooldown_identical_slice_and_refutation():
    class _ControlledScorer:
        def score_step(
            self,
            goal: str,
            step_text: str,
            prior_state: str = "",
            tracker: Any = None,
        ) -> StepScore:
            if "INVALIDATE_TRIGGER" in step_text:
                return StepScore(advances_goal=0.75, is_dead_end=0.10, invalidates_prior=0.74)
            return StepScore(advances_goal=0.40, is_dead_end=0.10, invalidates_prior=0.10)

    ctx = build_live_context(
        "live_mem_ab",
        goal="Fix interp.py and inspect MTEB commit history cleanly",
        scorer=_ControlledScorer(),
        overrides={
            "eager_score": True,
            "loop_guard_min_steps_between_alerts": 3,
        },
    )
    fl = ctx.get_module("failure_learning")
    assert isinstance(fl, FailureToRuleModule)
    assert fl.require_identical_slice is True
    assert fl.min_steps_between_alerts == 3

    # (a) Reading 3 DISTINCT slices of interp.py must NOT trigger a false loop alert
    ctx.add_step(0, "bash", "sed -n '1,240p' interp.py", "exit_code=0\nSTDOUT:\n# slice 1-240")
    ctx.add_step(1, "bash", "sed -n '240,520p' interp.py", "exit_code=0\nSTDOUT:\n# slice 240-520")
    ctx.add_step(2, "bash", "sed -n '520,700p' interp.py", "exit_code=0\nSTDOUT:\n# slice 520-700")
    assert fl.loop_alert is None
    assert fl.loop_alerts_triggered == 0

    # (b) Polling the same URL endpoint 4 times triggers URL polling alert & respects cooldown
    for offset in range(1, 5):
        sid = 2 + offset
        ctx.add_step(
            sid,
            "bash",
            f'python3 -c \'import requests; print(requests.get("https://api.github.com/repos/embeddings-benchmark/mteb/commits?page={offset}").text)\'',
            f'exit_code=0\nSTDOUT:\n[{{"page": {offset}}}]',
        )
        if offset < 4:
            assert fl.loop_alert is None
    assert fl.loop_alert is not None
    assert "Repeated endpoint polling" in fl.loop_alert
    assert "api.github.com/repos/embeddings-benchmark/mteb" in fl.loop_alert
    assert fl.loop_alerts_triggered == 1

    # Steps 7 & 8 (1 and 2 steps after alert) must stay quiet due to min_steps_between_alerts=3
    ctx.add_step(
        7,
        "bash",
        'python3 -c \'import requests; print(requests.get("https://api.github.com/repos/embeddings-benchmark/mteb/commits?page=5").text)\'',
        'exit_code=0\nSTDOUT:\n[{"page": 5}]',
    )
    assert fl.loop_alert is None
    assert fl.loop_alerts_triggered == 1

    ctx.add_step(
        8,
        "bash",
        'python3 -c \'import requests; print(requests.get("https://api.github.com/repos/embeddings-benchmark/mteb/commits?page=6").text)\'',
        'exit_code=0\nSTDOUT:\n[{"page": 6}]',
    )
    assert fl.loop_alert is None
    assert fl.loop_alerts_triggered == 1

    # Step 9 (3 steps after step 6) passes cooldown and re-triggers alert
    ctx.add_step(
        9,
        "bash",
        'python3 -c \'import requests; print(requests.get("https://api.github.com/repos/embeddings-benchmark/mteb/commits?page=7").text)\'',
        'exit_code=0\nSTDOUT:\n[{"page": 7}]',
    )
    assert fl.loop_alert is not None
    assert fl.loop_alerts_triggered == 2

    # (c) Deterministic refutation via (1) failing step on a resource and (2) invalidates_prior >= 0.62
    h_res = fl.upsert_hypothesis("interp.py parses nested closures cleanly", status="ACTIVE", evidence="[#2]")
    assert h_res is not None and h_res.status == "ACTIVE"

    ctx.add_step(
        10,
        "bash",
        "cat interp.py && python3 -m py_compile interp.py",
        "exit_code=1\nSTDERR:\nSyntaxError: invalid syntax in interp.py",
    )
    assert h_res.status == "REFUTED"
    assert h_res.evidence == "[#10]"
    assert fl.stats()["refuted_hypotheses"] >= 1
    assert fl.stats()["active_hypotheses"] >= 1

    # Now invalidate the newly created ACTIVE hypothesis via Jev invalidates_prior >= 0.62
    ctx.add_step(
        11,
        "tool",
        'run_sql({"sql": "SELECT * FROM overrides"})',
        "INVALIDATE_TRIGGER: override record supersedes earlier root cause",
    )
    assert fl.stats()["refuted_hypotheses"] >= 2
    assert fl.stats()["active_hypotheses"] == 0


def test_custom_step_adapter_injection():
    class _CrmTicketAdapter(StepAdapter):
        name = "crm_ticket"

        def parse(
            self,
            step_id: int,
            actor: str,
            action: str,
            observation: str,
            metadata: dict[str, Any] | None = None,
            score: StepScore | None = None,
        ) -> StepEvent:
            meta = dict(metadata or {})
            ticket_id = str(meta.get("ticket_id", "")).strip()
            op = "write" if action.startswith("update_ticket") else "read"
            event_kind = "write" if op == "write" else ("verify" if action.startswith("verify_ticket") else "read")
            resources = [ResourceRef(kind="ticket", uri=ticket_id, slice_key="full", op=op)] if ticket_id else []
            hazards = [observation.strip()[:120]] if "TICKET_LOCKED:" in observation else []
            is_error = bool(hazards)
            return StepEvent(
                step_id=step_id,
                actor=actor,
                action=action,
                observation=observation,
                is_error=is_error,
                event_kind=event_kind,
                resources=resources,
                hazards=hazards,
                score=score,
                metadata=meta,
            )

        def compress_decayed(
            self,
            text: str,
            resource: ResourceRef | None = None,
            max_chars: int = 1200,
        ) -> str | None:
            if resource is not None and resource.kind == "ticket":
                first_line = (text or "").splitlines()[0][:100] if text else ""
                return f"[CRM Ticket Summary ({resource.uri})]: {first_line}"
            return None

        def clears_hazard(self, hazard_key: str, event: StepEvent) -> bool:
            return (
                not event.is_error
                and "ticket_locked" in (hazard_key or "").lower()
                and any(r.kind == "ticket" for r in event.resources)
            )

    ctx = build_live_context(
        "live_mem_a",
        goal="- Inspect TICKET-42\n- Update TICKET-42 priority\n- Verify TICKET-42 SLA",
        adapter=_CrmTicketAdapter(),
        overrides={
            "fresh_k": 1,
            "spill_chars": 120,
            "working_set_files": 2,
            "working_set_file_max_chars": 4000,
            "working_set_max_chars": 8000,
            "engage_chars": 80_000,
        },
    )
    assert ctx.adapter.name == "crm_ticket"
    assert ctx.stats()["adapter"] == "crm_ticket"

    ws = ctx.get_module("working_set")
    world = ctx.get_module("world_state")
    assert isinstance(ws, WorkingSetModule)
    assert isinstance(world, WorldStateModule)

    body_42 = "Ticket TICKET-42 | Customer=Acme | Priority=P2\n" + ("details_42 " * 20) + "MARKER_42"
    body_99 = "Ticket TICKET-99 | Customer=Globex | Priority=P3\n" + ("details_99 " * 20) + "MARKER_99"
    ctx.add_step(0, "crm", "get_ticket(TICKET-42)", body_42, metadata={"ticket_id": "TICKET-42"})
    ctx.add_step(1, "crm", "get_ticket(TICKET-99)", body_99, metadata={"ticket_id": "TICKET-99"})

    # Step 0 has age=1 and len > spill_chars=120, yet stays dense in WorkingSetModule
    r1 = ctx.render()
    assert "ACTIVE WORKING SET" in r1
    assert "ticket:TICKET-42" in r1
    assert "MARKER_42" in r1
    assert ws.stats()["hot_entries"] == 2
    assert "ticket:TICKET-42:full" in ws.stats()["hot_resources"]

    # Step 2: Write attempt with CRM hazard supersedes prior read of TICKET-42
    ctx.add_step(
        2,
        "crm",
        "update_ticket(TICKET-42, priority=P1)",
        "TICKET_LOCKED: stale revision token for TICKET-42",
        metadata={"ticket_id": "TICKET-42"},
    )
    assert world.active_hazards
    r2 = ctx.render()
    assert "[SUPERSEDED by step #2: ticket:TICKET-42 was updated]" in r2
    assert "MARKER_42" not in r2

    # Step 3: Clean retry clears hazard & records mutated custom resource (zero bash/file leakage)
    ctx.add_step(
        3,
        "crm",
        "update_ticket(TICKET-42, priority=P1, rev=2)",
        "OK: TICKET-42 priority updated to P1",
        metadata={"ticket_id": "TICKET-42"},
    )
    assert not world.active_hazards
    assert len(world.resolved_hazards) >= 1
    assert world.mutated_resources == {"TICKET-42": 3}
    assert world.modified_files == {}
    assert ws.stats()["mutated_resources"] == {"ticket:TICKET-42": 3}
    assert ws.stats()["edited_files"] == {}
    assert ws.stats()["superseded_steps"] >= 1

    # Steps 4 & 5: Read 2 more tickets to evict TICKET-99 from 2-slot LRU -> custom compress_decayed
    ctx.add_step(
        4,
        "crm",
        "get_ticket(TICKET-101)",
        "Ticket TICKET-101 | Customer=Initech\n" + ("notes_101 " * 20),
        metadata={"ticket_id": "TICKET-101"},
    )
    ctx.add_step(
        5,
        "crm",
        "get_ticket(TICKET-102)",
        "Ticket TICKET-102 | Customer=Umbrella\n" + ("notes_102 " * 20),
        metadata={"ticket_id": "TICKET-102"},
    )
    r5 = ctx.render()
    assert "Mutated resources: TICKET-42 [#3]" in r5
    assert "Unresolved hazards:" not in r5
    assert "[CRM Ticket Summary (TICKET-99)]: Ticket TICKET-99 | Customer=Globex | Priority=P3" in r5
    assert "[resource: ticket:TICKET-99 | full L2: trace.obs(1)]" in r5




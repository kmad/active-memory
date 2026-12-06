"""Unit tests for TraceStore, ShapedContext, SlidingWindowContext, RawLogContext, and stats."""

from active_memory.scorer import HeuristicStepScorer
from active_memory.shaper import RawLogContext, ShapedContext, ShaperConfig, SlidingWindowContext
from active_memory.stats import mcnemar_exact, paired_ratio_summary, wilson_ci


def test_shaped_context_pins_tombstones_groups_and_drilldown():
    scorer = HeuristicStepScorer()
    ctx = ShapedContext(
        goal="Find the root cause of billing timeout",
        scorer=scorer,
        config=ShaperConfig(recent_k=3, min_group_span=3, immediate_trim_chars=200),
    )
    # Step 0: key discovery
    ctx.add_step(0, "agent", "run_sql(SELECT * FROM incidents)", "Found root cause candidate: id=INC-42, total=999")
    # Steps 1..3: dead ends -> should collapse into lineage group G1 once outside recent tail
    for i in range(1, 4):
        ctx.add_step(i, "agent", f"read_log(worker_{i}.log)", f"Error timeout 404 not found " + ("noise " * 60))
    # Step 4: invalidates prior
    ctx.add_step(4, "agent", "run_sql(SELECT * FROM overrides)", "Actually INC-42 is stale and overridden by INC-99")
    # Steps 5..7: recent tail
    for i in range(5, 8):
        ctx.add_step(i, "agent", f"check_{i}", f"Confirmed metric_{i} ok")

    rendered = ctx.render()
    assert "PINNED HIGH-SIGNAL DISCOVERIES & INVALIDATIONS" in rendered
    assert "step #0" in rendered
    assert "step #4" in rendered
    assert "INVALIDATES" in rendered
    assert "G1:" in rendered
    assert "drill_down_group" in rendered
    assert "RECENT TURNS" in rendered

    # Drill-down into L2 verbatim step and lineage group
    raw_step2 = ctx.store.drill_down(2)
    assert "worker_2.log" in raw_step2
    assert "L2 VERBATIM step #2" in raw_step2

    grp_view = ctx.store.drill_down_group("G1")
    assert "step #1" in grp_view and "step #3" in grp_view
    assert len(ctx.store.drill_downs) == 2


def test_sliding_window_and_raw_log():
    raw = RawLogContext(goal="g")
    sw = SlidingWindowContext(goal="g", client=None, recent_k=2, compact_every=2)
    for i in range(6):
        raw.add_step(i, "agent", f"act_{i}", f"obs_{i}")
        sw.add_step(i, "agent", f"act_{i}", f"obs_{i}")
    assert "act_0" in raw.render() and "act_5" in raw.render()
    sw_r = sw.render()
    assert "COMPACTED HISTORY" in sw_r
    assert "act_5" in sw_r
    assert sw.compaction_events >= 1


def test_stats():
    mc = mcnemar_exact([True, True, True, False, True], [True, False, False, False, False])
    assert mc["a_only"] == 3 and mc["b_only"] == 0
    assert 0.0 < mc["p_value"] <= 1.0
    lo, hi = wilson_ci(18, 24)
    assert 0.5 < lo < 0.75 < hi < 1.0
    pr = paired_ratio_summary([100, 200, 150], [200, 400, 300])
    assert pr["total_pct_change"] == -50.0


def test_rlm_sqlite_shaped_spill_watermark_and_repl():
    from active_memory.shaper import RLMSqliteShapedContext, RLMShaperConfig

    scorer = HeuristicStepScorer()
    ctx = RLMSqliteShapedContext(
        goal="Find root cause",
        scorer=scorer,
        config=RLMShaperConfig(recent_k=2, fresh_k=1, engage_chars=250, spill_chars=120, min_group_span=3, fold_every=3, eager_score=False),
    )
    ctx.add_step(0, "tool", "list_artifacts()", "table accounts, table logs")
    # Oversized dump -> immediately spills to L2!
    big_log = "\n".join([f"line {i}: noise" for i in range(40)] + ["line 40: ERROR ROOT_CAUSE=pool_starvation"])
    ctx.add_step(1, "tool", "read_log(db.log)", big_log)
    for i in range(2, 6):
        ctx.add_step(i, "tool", f"search_log(w{i}.log)", f"SEARCH 'x' in w{i}.log: 0 matches.")

    rendered = ctx.render()
    assert "L2 SPILLED" in rendered or "SCHEMA" in rendered
    assert ctx.spilled_steps == 1

    # Persistent Python REPL over external L2 SQLite + FTS5
    out_fts = ctx.repl.run("hits = trace.fts('pool_starvation'); hits")
    assert "pool_starvation" in out_fts
    out_sql = ctx.repl.run("len(trace.sql('SELECT step_id FROM steps WHERE is_dead_end > 0.8'))")
    assert int(out_sql.strip()) >= 1
    # Persistent variable survives across REPL calls
    out_var = ctx.repl.run("hits[0]['step_id']")
    assert out_var.strip() == "1"
    assert ctx.fold_events >= 1
    assert "SEMANTIC STATE FOLD" in rendered

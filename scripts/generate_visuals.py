"""Generate animated GIF visual explainers for active_memory architectures and benchmark results."""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("assets")
OUT_DIR.mkdir(exist_ok=True)

# Clean dark-slate engineering palette
BG = (15, 20, 30)
PANEL = (24, 31, 46)
PANEL_ALT = (30, 39, 58)
BORDER = (52, 65, 92)
TEXT = (238, 242, 249)
MUTED = (152, 166, 192)
BLUE = (79, 156, 249)
CYAN = (45, 212, 191)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
PURPLE = (167, 139, 250)
GRAY_BOX = (71, 85, 105)

SANS_PATH = "/System/Library/Fonts/HelveticaNeue.ttc"
MONO_PATH = "/System/Library/Fonts/Menlo.ttc"


def font_sans(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    # HelveticaNeue.ttc index 0=Regular, 1=Bold on macOS
    try:
        return ImageFont.truetype(SANS_PATH, size=size, index=1 if bold else 0)
    except Exception:
        return ImageFont.truetype(SANS_PATH, size=size, index=0)


def font_mono(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(MONO_PATH, size=size, index=1 if bold else 0)
    except Exception:
        return ImageFont.truetype(MONO_PATH, size=size, index=0)


def rr(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], r: int = 10, fill=None, outline=None, width: int = 1):
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, bg, fg=(15, 20, 30), f=None) -> int:
    f = f or font_mono(12, bold=True)
    bbox = draw.textbbox((0, 0), text, font=f)
    w, h = bbox[2] - bbox[0] + 12, bbox[3] - bbox[1] + 6
    rr(draw, (x, y, x + w, y + h), r=6, fill=bg)
    draw.text((x + 6, y + 2), text, fill=fg, font=f)
    return w


def save_gif(frames: list[Image.Image], path: Path, durations_ms: list[int], preview_idx: int = -1) -> None:
    pal_frames = [fr.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for fr in frames]
    pal_frames[0].save(
        path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    # Save one PNG preview frame for visual QA (not committed if cleaned up later)
    prev = frames[preview_idx]
    prev.save(path.with_suffix(".preview.png"))
    print(f"Saved {path} ({len(frames)} frames, {path.stat().st_size / 1024:.1f} KB)")


# ==============================================================================
# GIF 1: Four-Arm Side-by-Side Working Context Race (Turns 1 -> 12)
# ==============================================================================
def make_gif_four_arms() -> None:
    W, H = 1280, 720
    # Simulated 12-turn coding trajectory with realistic step types & token sizes
    steps = [
        ("t1", "ls /app && git status", "GOAL+", 1.2, GREEN),
        ("t2", "cat setup.py (3KB)", "GOAL+", 3.0, GREEN),
        ("t3", "pytest (12KB error flood)", "DEAD", 12.0, RED),
        ("t4", "grep -rn old_api (8KB)", "DEAD", 8.0, RED),
        ("t5", "sed bottle.py (10KB)", "GOAL+", 10.0, GREEN),
        ("t6", "patch _hkey + pytest", "DEAD", 6.5, RED),
        ("t7", "git diff check (4KB)", "COARSE", 4.0, GRAY_BOX),
        ("t8", "audit_override -> REVOKED!", "INV", 2.5, AMBER),
        ("t9", "sed multipart.py (11KB)", "GOAL+", 11.0, GREEN),
        ("t10", "build ext (14KB log)", "DEAD", 14.0, RED),
        ("t11", "fix Cython pxds (5KB)", "GOAL+", 5.0, GREEN),
        ("t12", "pytest -q -> ALL PASS", "GOAL+", 2.0, GREEN),
    ]

    arms = [
        ("1. raw_log", "Full verbatim history", RED, "TB 2.0: 61.9% | $5.65"),
        ("2. sliding_window", "Blind rolling summary + tail", AMBER, "TB 2.0: 47.6% | $2.89"),
        ("3. shaped_context", "Jev pins + lineage groups", BLUE, "Who&When: 23.3% step±1"),
        ("4. rlm_v4_fold", "Age-decay + lm_fold + SQLite L2", CYAN, "TB 2.0: 47.6% | $2.82 (-50%)"),
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []

    for cur_t in range(1, len(steps) + 1):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)

        # Header
        d.text((28, 18), "Active Memory: How 4 Context Architectures Handle a Noisy 12-Turn Coding Run", fill=TEXT, font=font_sans(24, bold=True))
        d.text((28, 50), f"Live Turn {cur_t:2d} / 12  |  Incoming: {steps[cur_t-1][0]} {steps[cur_t-1][1]} ({steps[cur_t-1][3]:.1f} KB)", fill=MUTED, font=font_mono(14))

        # Legend (right-aligned on subtitle row so it never overlaps the title)
        lx = 845
        for label, col in [("GOAL+", GREEN), ("DEAD_END", RED), ("INVALIDATES", AMBER), ("lm_fold", PURPLE), ("L2 SQLite", CYAN)]:
            w = badge(d, lx, 48, label, col, fg=(15, 20, 30), f=font_mono(11, bold=True))
            lx += w + 8

        col_w = 296
        gap = 14
        top_y = 86
        bot_y = 650

        for idx, (title, sub, accent, foot) in enumerate(arms):
            x0 = 28 + idx * (col_w + gap)
            x1 = x0 + col_w
            rr(d, (x0, top_y, x1, bot_y), r=12, fill=PANEL, outline=accent if idx == 3 else BORDER, width=2 if idx == 3 else 1)

            # Column header
            d.text((x0 + 14, top_y + 12), title, fill=accent, font=font_sans(17, bold=True))
            d.text((x0 + 14, top_y + 34), sub, fill=MUTED, font=font_sans(12))

            # Compute prompt tokens (KB proxy) & blocks for this arm at turn cur_t
            y = top_y + 62
            cur_steps = steps[:cur_t]

            if idx == 0:  # raw_log
                tok_kb = sum(s[3] for s in cur_steps)
                for s_i, (sid, desc, kind, kb, col) in enumerate(cur_steps):
                    bh = max(24, min(46, int(18 + kb * 2.1)))
                    if y + bh > bot_y - 72:
                        d.text((x0 + 14, bot_y - 84), f"+ {len(cur_steps) - s_i} more verbatim dumps...", fill=RED, font=font_mono(11, bold=True))
                        break
                    rr(d, (x0 + 12, y, x1 - 12, y + bh), r=6, fill=PANEL_ALT, outline=col, width=1)
                    d.text((x0 + 20, y + 5), f"[{sid}] {desc[:23]}", fill=TEXT, font=font_mono(11))
                    d.text((x1 - 56, y + 5), f"{kb:.0f}KB", fill=col, font=font_mono(11, bold=True))
                    y += bh + 5

            elif idx == 1:  # sliding_window
                recent_k = 4
                older = cur_steps[:-recent_k] if cur_t > recent_k else []
                recent = cur_steps[-recent_k:]
                tok_kb = (2.2 if older else 0.0) + sum(min(s[3], 4.0) for s in recent)
                if older:
                    rr(d, (x0 + 12, y, x1 - 12, y + 72), r=8, fill=(48, 55, 72), outline=AMBER, width=1)
                    d.text((x0 + 20, y + 8), f"BLIND SUMMARY (t1..t{len(older)})", fill=AMBER, font=font_mono(11, bold=True))
                    d.text((x0 + 20, y + 27), "Prose rolling summary...", fill=MUTED, font=font_sans(12))
                    d.text((x0 + 20, y + 46), "No step IDs / No L2 drill-down", fill=RED, font=font_mono(10))
                    y += 82
                for sid, desc, kind, kb, col in recent:
                    bh = 34
                    clipped = min(kb, 4.0)
                    rr(d, (x0 + 12, y, x1 - 12, y + bh), r=6, fill=PANEL_ALT, outline=BORDER, width=1)
                    d.text((x0 + 20, y + 9), f"[{sid}] {desc[:20]}", fill=TEXT, font=font_mono(11))
                    d.text((x1 - 58, y + 9), f"{clipped:.1f}KB", fill=MUTED, font=font_mono(11))
                    y += bh + 6

            elif idx == 2:  # shaped_context
                recent_k = 4
                older = cur_steps[:-recent_k] if cur_t > recent_k else []
                recent = cur_steps[-recent_k:]
                pins = [s for s in older if s[2] in ("GOAL+", "INV")]
                dead_o = [s for s in older if s[2] not in ("GOAL+", "INV")]
                tok_kb = len(pins) * 0.6 + (0.8 if dead_o else 0.0) + sum(min(s[3], 3.0) for s in recent)
                if pins:
                    rr(d, (x0 + 12, y, x1 - 12, y + 26 + len(pins) * 18), r=8, fill=(22, 46, 44), outline=GREEN, width=1)
                    d.text((x0 + 20, y + 5), "JEV PINNED (GOAL+ / INV)", fill=GREEN, font=font_mono(11, bold=True))
                    py = y + 23
                    for sid, desc, kind, kb, col in pins[-3:]:
                        d.text((x0 + 20, py), f"• [{sid} {kind}] {desc[:18]}", fill=TEXT, font=font_mono(10))
                        py += 18
                    y = py + 10
                if dead_o:
                    rr(d, (x0 + 12, y, x1 - 12, y + 40), r=6, fill=(50, 30, 38), outline=RED, width=1)
                    d.text((x0 + 20, y + 6), f"G1: {len(dead_o)} dead-end steps", fill=RED, font=font_mono(11, bold=True))
                    d.text((x0 + 20, y + 22), "-> drill_down_group('G1')", fill=MUTED, font=font_mono(10))
                    y += 48
                for sid, desc, kind, kb, col in recent:
                    bh = 30
                    rr(d, (x0 + 12, y, x1 - 12, y + bh), r=6, fill=PANEL_ALT, outline=col, width=1)
                    d.text((x0 + 20, y + 7), f"[{sid}] {desc[:22]}", fill=TEXT, font=font_mono(11))
                    y += bh + 5

            else:  # rlm_v4_fold
                recent_k = 4
                older = cur_steps[:-recent_k] if cur_t > recent_k else []
                recent = cur_steps[-recent_k:]
                fresh = recent[-1]
                warm = recent[:-1]
                tok_kb = (1.4 if older else 0.0) + sum(min(s[3], 2.0) for s in warm) + min(fresh[3], 18.0)
                if older:
                    rr(d, (x0 + 12, y, x1 - 12, y + 62), r=8, fill=(38, 28, 62), outline=PURPLE, width=1)
                    d.text((x0 + 20, y + 6), f"lm_fold STATE (t1..t{len(older)})", fill=PURPLE, font=font_mono(11, bold=True))
                    d.text((x0 + 20, y + 24), "Facts [#1,#2], Inv [#8], Dead [#3]", fill=TEXT, font=font_mono(10))
                    d.text((x0 + 20, y + 42), "Citations -> trace.obs(k)", fill=CYAN, font=font_mono(10))
                    y += 70
                # Warm decayed tail
                for sid, desc, kind, kb, col in warm:
                    bh = 28
                    spilled = kb > 2.4
                    rr(d, (x0 + 12, y, x1 - 12, y + bh), r=6, fill=PANEL_ALT, outline=CYAN if spilled else BORDER, width=1)
                    lbl = f"[{sid}] L2 preview" if spilled else f"[{sid}] {desc[:18]}"
                    d.text((x0 + 20, y + 6), lbl, fill=CYAN if spilled else TEXT, font=font_mono(10))
                    y += bh + 4
                # Fresh tip (dense verbatim!)
                sid, desc, kind, kb, col = fresh
                bh = 44
                rr(d, (x0 + 12, y, x1 - 12, y + bh), r=6, fill=(20, 42, 68), outline=BLUE, width=2)
                d.text((x0 + 20, y + 6), f"FRESH [{sid}] DENSE ({kb:.0f}KB)", fill=BLUE, font=font_mono(11, bold=True))
                d.text((x0 + 20, y + 23), desc[:28], fill=TEXT, font=font_mono(10))
                y += bh + 8
                # External L2 SQLite box at bottom of column
                l2_y = bot_y - 118
                rr(d, (x0 + 12, l2_y, x1 - 12, l2_y + 44), r=8, fill=(16, 44, 52), outline=CYAN, width=1)
                d.text((x0 + 20, l2_y + 6), f"EXTERNAL L2 SQLite+FTS5 ({cur_t} steps)", fill=CYAN, font=font_mono(10, bold=True))
                d.text((x0 + 20, l2_y + 23), "python_repl: trace.fts() / .obs()", fill=TEXT, font=font_mono(10))

            # Token meter bar at bottom of each column
            bar_y = bot_y - 62
            d.text((x0 + 14, bar_y), f"Working Prompt: {tok_kb:5.1f} KB", fill=TEXT, font=font_mono(12, bold=True))
            rr(d, (x0 + 14, bar_y + 20, x1 - 14, bar_y + 34), r=5, fill=(38, 46, 66))
            frac = min(1.0, tok_kb / 80.0)
            bar_col = RED if tok_kb > 45 else (AMBER if tok_kb > 22 else accent)
            if frac > 0:
                rr(d, (x0 + 14, bar_y + 20, x0 + 14 + max(8, int((col_w - 28) * frac)), bar_y + 34), r=5, fill=bar_col)
            d.text((x0 + 14, bar_y + 40), foot, fill=MUTED, font=font_mono(11))

        # Footer progress strip
        d.text((28, 675), "Key difference: raw_log grows O(T²) per turn; sliding_window loses exact lineage; rlm_v4_fold keeps the fresh tip dense while decaying older dumps into L2 SQLite + lm_fold.", fill=MUTED, font=font_sans(13))
        frames.append(img)
        durations.append(1600 if cur_t == len(steps) else 850)

    save_gif(frames, OUT_DIR / "01_four_arms_comparison.gif", durations, preview_idx=-1)


# ==============================================================================
# GIF 2: Age-Decaying "Shape" + External L2 SQLite Lifecycle (Single 10KB Step)
# ==============================================================================
def make_gif_age_decay() -> None:
    W, H = 1160, 620
    stages = [
        (
            "Stage 1 — Turn t (age = 0): FRESH TIP (Dense Verbatim)",
            "Agent runs `sed -n '3110,3355p' bottle.py` (10.7 KB).",
            "Kept 100% VERBATIM in prompt (up to 18 KB) AND written losslessly to L2 SQLite + FTS5.",
            "Fixes the rlm_v1/v2 bug where spilling age=0 blinded the agent to files it just read!",
            BLUE,
            10.7,
        ),
        (
            "Stage 2 — Turn t+1 (age = 1): WARM TAIL (Decays to L2 Spill Preview)",
            "Agent has already read the file and moved to the next command.",
            "Prompt automatically decays step #t from 10.7 KB -> 1.2 KB structural preview + L2 pointer.",
            "Eliminates O(T²) token re-billing on subsequent turns while keeping error/head/tail lines visible.",
            CYAN,
            1.2,
        ),
        (
            "Stage 3 — Turn t+6 (age >= 6): COLD HISTORY (Jev Score + TracePress lm_fold)",
            "Step #t ages out of the recent tail past the 24 KB watermark.",
            "Prefill-only `jev-latest` scores (adv=0.88, dead=0.09, inv=0.14); `gpt-6-luna` folds into semantic state [#t].",
            "Prompt cost drops to ~0.15 KB (1 bullet citation in SEMANTIC STATE FOLD + lineage group).",
            PURPLE,
            0.15,
        ),
        (
            "Stage 4 — Turn t+10: ON-DEMAND L2 DRILL-DOWN (Lossless Recovery)",
            "Later, a test fails on `MultipartError` and the agent needs exact lines from step #t.",
            "Agent calls `python_repl: trace.fts('MultipartError')` or `trace.obs(t)` against external L2 SQLite.",
            "Recovers exact verbatim lines on demand without ever dragging 10.7 KB across 10 turns!",
            GREEN,
            1.8,
        ),
    ]

    frames = []
    durations = []
    for s_idx, (title, line1, line2, takeaway, accent, kb) in enumerate(stages):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)

        d.text((28, 20), 'Age-Decaying "Shape" Lifecycle of a 10.7 KB Command Output (rlm_v4_fold)', fill=TEXT, font=font_sans(23, bold=True))
        d.text((28, 52), "Alex Zhang's Shape (dense recent, coarse decaying older) + External L2 SQLite/FTS5 + TracePress lm_fold", fill=MUTED, font=font_sans(14))

        # Timeline pills at top
        px = 28
        for i, lbl in enumerate(["1. Fresh (age=0)", "2. Warm (age=1)", "3. Cold (age>=6)", "4. L2 Drill-Down"]):
            active = i == s_idx
            rr(d, (px, 84, px + 260, 118), r=8, fill=accent if active else PANEL, outline=accent if active else BORDER, width=2 if active else 1)
            d.text((px + 18, 92), lbl, fill=(15, 20, 30) if active else MUTED, font=font_mono(13, bold=active))
            px += 276

        # Left panel: Prompt Working Context
        rr(d, (28, 138, 690, 515), r=12, fill=PANEL, outline=accent, width=2)
        d.text((48, 154), f"PROMPT WORKING CONTEXT  (Step #t footprint: {kb:.2f} KB)", fill=accent, font=font_mono(14, bold=True))

        if s_idx == 0:
            rr(d, (48, 188, 670, 465), r=8, fill=(20, 42, 68), outline=BLUE, width=2)
            d.text((64, 200), "[Step #t | bash | FRESH TIP — VERBATIM 10.7 KB]", fill=BLUE, font=font_mono(13, bold=True))
            code_lines = [
                "ACTION: sed -n '3110,3355p' bottle.py",
                "exit_code=0",
                "class MultipartParser:",
                "    def parse(self):",
                "        if not boundary: raise MultipartError(...)",
                "        header = self._read_headers(limit=memfile_limit)",
                "        # ... full 245 lines visible right now! ...",
                "        return parts",
            ]
            cy = 230
            for cl in code_lines:
                d.text((64, cy), cl, fill=TEXT, font=font_mono(12))
                cy += 26
        elif s_idx == 1:
            rr(d, (48, 188, 670, 330), r=8, fill=(18, 44, 52), outline=CYAN, width=2)
            d.text((64, 200), "[Step #t | WARM TAIL — DECAYED TO 1.2 KB PREVIEW]", fill=CYAN, font=font_mono(13, bold=True))
            d.text((64, 228), "[L2 SPILLED step #t (10,700 chars, 245 lines) -> trace.obs(t)]", fill=AMBER, font=font_mono(11))
            d.text((64, 252), "head: class MultipartParser: def parse(self): ...", fill=TEXT, font=font_mono(11))
            d.text((64, 274), "signal: raise MultipartError('Header limit exceeded')", fill=GREEN, font=font_mono(11))
            d.text((64, 296), "tail: return parts", fill=MUTED, font=font_mono(11))
            rr(d, (48, 352, 670, 465), r=8, fill=(20, 42, 68), outline=BLUE, width=1)
            d.text((64, 366), "[Step #t+1 | NEW FRESH TIP — VERBATIM]", fill=BLUE, font=font_mono(13, bold=True))
            d.text((64, 396), "ACTION: python3 -m pytest test/test_multipart.py", fill=TEXT, font=font_mono(12))
            d.text((64, 422), "FAILED test_header_limit - AssertionError...", fill=RED, font=font_mono(12))
        elif s_idx == 2:
            rr(d, (48, 188, 670, 360), r=8, fill=(38, 28, 62), outline=PURPLE, width=2)
            d.text((64, 200), "=== SEMANTIC STATE FOLD (TracePress lm_fold, gpt-6-luna) ===", fill=PURPLE, font=font_mono(12, bold=True))
            fold_lines = [
                "1. Facts: MultipartParser at bottle.py:3110-3355 [#t]",
                "2. Applied: Patched _hkey header validation [#t-2]",
                "3. Dead ends: Old regex grep [#t-4] ruled out (Jev dead=0.91)",
                "4. Blocker: Fix header limit check in MultipartParser [#t+1]",
            ]
            fy = 232
            for fl in fold_lines:
                d.text((64, fy), fl, fill=TEXT, font=font_mono(11))
                fy += 28
            rr(d, (48, 380, 670, 465), r=8, fill=PANEL_ALT, outline=BORDER, width=1)
            d.text((64, 394), "=== COARSE LINEAGE GROUPS ===", fill=MUTED, font=font_mono(12, bold=True))
            d.text((64, 420), "[G1: steps #t-5..#t | 6 steps, 3 dead-end] -> trace.group('G1')", fill=CYAN, font=font_mono(11))
        else:
            rr(d, (48, 188, 670, 310), r=8, fill=(38, 28, 62), outline=PURPLE, width=1)
            d.text((64, 200), "SEMANTIC STATE FOLD cites [#t] MultipartParser", fill=PURPLE, font=font_mono(12, bold=True))
            d.text((64, 228), "Agent calls: python_repl(\"trace.fts('MultipartError')\")", fill=AMBER, font=font_mono(12, bold=True))
            d.text((64, 258), "-> L2 SQLite FTS5 returns exact hit at step #t in <1ms!", fill=GREEN, font=font_mono(12))
            rr(d, (48, 330, 670, 465), r=8, fill=(20, 52, 42), outline=GREEN, width=2)
            d.text((64, 344), "[REPL OUTPUT — LOSSLESS L2 RECOVERY (no O(T²) tax!)]", fill=GREEN, font=font_mono(12, bold=True))
            d.text((64, 374), "[{'step_id': t, 'actor': 'bash',", fill=TEXT, font=font_mono(11))
            d.text((64, 398), "  'snippet': '...if not boundary: raise [MultipartError]...'}]", fill=TEXT, font=font_mono(11))
            d.text((64, 426), "Exact line recovered on demand -> agent patches & passes!", fill=CYAN, font=font_mono(11, bold=True))

        # Right panel: External Immutable L2 SQLite + FTS5
        rr(d, (715, 138, 1132, 515), r=12, fill=(16, 36, 46), outline=CYAN, width=2)
        d.text((735, 154), "EXTERNAL L2: SQLite + FTS5", fill=CYAN, font=font_mono(15, bold=True))
        d.text((735, 178), "(Immutable, outside prompt window)", fill=MUTED, font=font_sans(12))

        rr(d, (735, 208, 1112, 348), r=8, fill=PANEL, outline=BORDER, width=1)
        d.text((750, 218), "TABLE steps (lossless)", fill=TEXT, font=font_mono(12, bold=True))
        d.text((750, 242), f"step_id = t  |  char_len = 10,700", fill=CYAN, font=font_mono(11))
        d.text((750, 264), "observation = <full 245 lines>", fill=TEXT, font=font_mono(11))
        sc_txt = "adv=0.88 dead=0.09 inv=0.14" if s_idx >= 2 else "jev_score = (lazy, deferred)"
        d.text((750, 288), sc_txt, fill=PURPLE if s_idx >= 2 else MUTED, font=font_mono(11))
        d.text((750, 314), "steps_fts (FTS5 full-text index)", fill=GREEN, font=font_mono(11))

        # Token savings comparison callout
        rr(d, (735, 368, 1112, 495), r=8, fill=PANEL_ALT, outline=accent, width=1)
        d.text((750, 380), "Prompt Cost Over 10 Turns:", fill=TEXT, font=font_sans(14, bold=True))
        d.text((750, 408), "raw_log:     10.7 KB x 10 = 107.0 KB", fill=RED, font=font_mono(12))
        d.text((750, 434), "rlm_v4_fold: 10.7 + 1.2x5 + 0.15x4", fill=CYAN, font=font_mono(12))
        d.text((750, 458), "           =  17.3 KB  (-84% tokens!)", fill=GREEN, font=font_mono(13, bold=True))

        # Bottom caption box
        rr(d, (28, 530, 1132, 600), r=10, fill=PANEL, outline=BORDER, width=1)
        d.text((46, 542), title, fill=accent, font=font_sans(15, bold=True))
        d.text((46, 568), takeaway, fill=TEXT, font=font_sans(13))

        frames.append(img)
        durations.append(2400)

    save_gif(frames, OUT_DIR / "02_age_decay_shape.gif", durations, preview_idx=2)


# ==============================================================================
# GIF 3: TracePress (lm_map / lm_reduce / lm_fold) + TypeSafe Jev Scoring Flow
# ==============================================================================
def make_gif_jev_pipeline() -> None:
    W, H = 1160, 620
    examples = [
        (
            "Step #3: High-Signal Discovery",
            "run_bash: grep -n ROOT_CAUSE db_proxy.log",
            "ERROR db-proxy: commit=c00f209b flag=pool_max_wait_ms=0 -> pool starvation",
            0.94, 0.06, 0.18,
            "ROUTE -> PINNED DISCOVERY + lm_fold Verified Facts [#3]",
            GREEN,
        ),
        (
            "Step #7: Noisy Dead-End Build Flood",
            "run_bash: pip install . (14,200 chars stderr)",
            "Cython compile error... 280 lines of gcc warnings... exit_code=1",
            0.11, 0.92, 0.08,
            "ROUTE -> COLLAPSE TO 1-LINE TOMBSTONE / LINEAGE GROUP G1 (trace.obs(7))",
            RED,
        ),
        (
            "Step #11: Prior-Invalidating Override",
            "run_sql: SELECT * FROM audit_overrides",
            "OVR-11: REVOKE ADJ-0B (duplicate promo credit invalidated after Q3 audit)",
            0.89, 0.05, 0.91,
            "ROUTE -> PIN INVALIDATION + DECAY OLDER PINS (0.75x) + lm_fold [#11]",
            AMBER,
        ),
    ]

    frames = []
    durations = []

    for ex_idx, (label, act, obs, p_adv, p_dead, p_inv, route_txt, rcol) in enumerate(examples):
        # 2 subframes per example (scoring bars filling -> routed highlight)
        for phase in (0, 1):
            img = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(img)

            d.text((28, 20), "TracePress + TypeSafe `jev-latest` Prefill-Only Step Scoring Pipeline", fill=TEXT, font=font_sans(23, bold=True))
            d.text((28, 52), "One batched prefill-only Jev call ($0.03/1M) scores every evicted step against Live Goal G -> zero generative LLM cost for routing", fill=MUTED, font=font_sans(13))

            # Box 1: Incoming Step (left)
            rr(d, (28, 95, 360, 365), r=12, fill=PANEL, outline=BLUE, width=2)
            d.text((46, 110), "1. STREAMING STEP", fill=BLUE, font=font_mono(14, bold=True))
            badge(d, 46, 138, label, BLUE)
            d.text((46, 174), "Live Goal G + Prior State", fill=MUTED, font=font_sans(12))
            rr(d, (46, 198, 342, 345), r=8, fill=PANEL_ALT, outline=BORDER, width=1)
            d.text((58, 208), act[:36], fill=CYAN, font=font_mono(11, bold=True))
            # Wrap obs
            words = obs.split()
            lines, cur = [], ""
            for w in words:
                if len(cur) + len(w) + 1 > 34:
                    lines.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            if cur:
                lines.append(cur)
            oy = 236
            for ln in lines[:4]:
                d.text((58, oy), ln, fill=TEXT, font=font_mono(11))
                oy += 22

            # Arrow 1 -> 2
            d.line((360, 230, 412, 230), fill=CYAN, width=3)
            d.polygon([(418, 230), (406, 222), (406, 238)], fill=CYAN)

            # Box 2: TypeSafe Jev Prefill-Only Scorer (middle)
            rr(d, (420, 95, 760, 365), r=12, fill=(24, 28, 52), outline=PURPLE, width=2)
            d.text((438, 110), "2. TracePress lm_map (Jev)", fill=PURPLE, font=font_mono(14, bold=True))
            d.text((438, 134), "dspy.experimental.TypeSafe('jev-latest')", fill=MUTED, font=font_mono(11))
            d.text((438, 152), "3 calibrated Noul probs in 1 prefill pass", fill=MUTED, font=font_sans(12))

            scale = 0.65 if phase == 0 else 1.0
            bars = [
                ("advances_goal", p_adv, GREEN),
                ("is_dead_end", p_dead, RED),
                ("invalidates_prior", p_inv, AMBER),
            ]
            by = 192
            for bname, pval, bcol in bars:
                pv = pval * scale
                d.text((438, by), f"{bname:18s}  p = {pv:.2f}", fill=TEXT, font=font_mono(12, bold=True))
                rr(d, (438, by + 22, 740, by + 38), r=6, fill=(40, 48, 70))
                bw = max(6, int(302 * pv))
                rr(d, (438, by + 22, 438 + bw, by + 38), r=6, fill=bcol)
                by += 54

            # Arrow 2 -> 3
            d.line((760, 230, 812, 230), fill=rcol if phase == 1 else BORDER, width=3)
            d.polygon([(818, 230), (806, 222), (806, 238)], fill=rcol if phase == 1 else BORDER)

            # Box 3: Context Shaper Routing (right)
            rr(d, (820, 95, 1132, 365), r=12, fill=PANEL, outline=rcol if phase == 1 else BORDER, width=2)
            d.text((838, 110), "3. SHAPE + LINEAGE ROUTER", fill=TEXT, font=font_mono(13, bold=True))

            buckets = [
                ("PINNED DISCOVERY", "adv >= 0.65 -> keep snippet + [#k]", GREEN, ex_idx == 0 and phase == 1),
                ("DEAD-END / GROUP Gk", "dead >= 0.65 -> 1-line tombstone", RED, ex_idx == 1 and phase == 1),
                ("INVALIDATION DECAY", "inv >= 0.58 -> decay old pins 0.75x", AMBER, ex_idx == 2 and phase == 1),
            ]
            ry = 148
            for btitle, bsub, bcol, lit in buckets:
                rr(d, (836, ry, 1116, ry + 62), r=8, fill=(32, 44, 64) if lit else PANEL_ALT, outline=bcol if lit else BORDER, width=2 if lit else 1)
                d.text((848, ry + 10), btitle, fill=bcol if lit else MUTED, font=font_mono(12, bold=True))
                d.text((848, ry + 32), bsub, fill=TEXT if lit else MUTED, font=font_sans(11))
                ry += 70

            # Bottom row: lm_fold + L2 SQLite
            rr(d, (28, 392, 570, 520), r=12, fill=(38, 28, 62), outline=PURPLE, width=1)
            d.text((46, 406), "TracePress lm_fold (every 5 evicted steps, gpt-6-luna)", fill=PURPLE, font=font_mono(13, bold=True))
            d.text((46, 434), "Synthesizes 4-bullet semantic working state (~$0.001/task):", fill=TEXT, font=font_sans(13))
            d.text((46, 460), "Verified facts [#k] | Applied edits [#k] | Dead ends | Blocker", fill=CYAN, font=font_mono(11))
            d.text((46, 486), "Strictly Pareto-better than template tombstones (+11.1pp, -9.9% $)", fill=GREEN, font=font_sans(12, bold=True))

            rr(d, (592, 392, 1132, 520), r=12, fill=(16, 38, 48), outline=CYAN, width=1)
            d.text((610, 406), "Immutable L2 TraceStore (SQLite + FTS5)", fill=CYAN, font=font_mono(13, bold=True))
            d.text((610, 434), "Every raw step & Jev score persists outside the prompt.", fill=TEXT, font=font_sans(13))
            d.text((610, 460), "SELECT step_id, actor FROM steps WHERE is_dead_end > 0.7", fill=AMBER, font=font_mono(11))
            d.text((610, 486), "trace.fts(query) | trace.obs(step_id) | trace.group('G1')", fill=GREEN, font=font_mono(11))

            # Active route banner
            rr(d, (28, 540, 1132, 598), r=10, fill=PANEL, outline=rcol if phase == 1 else BORDER, width=2 if phase == 1 else 1)
            d.text((46, 558), route_txt if phase == 1 else f"Scoring {label} with prefill-only jev-latest...", fill=rcol if phase == 1 else MUTED, font=font_mono(14, bold=True))

            frames.append(img)
            durations.append(750 if phase == 0 else 1900)

    save_gif(frames, OUT_DIR / "03_jev_tracepress_pipeline.gif", durations, preview_idx=5)


# ==============================================================================
# GIF 4: Animated Results Dashboard Across All 3 Benchmarks (75 Paired Tasks)
# ==============================================================================
def make_gif_results_dashboard() -> None:
    W, H = 1160, 640

    slides = [
        {
            "title": "Benchmark 1 — Scaled Terminal-Bench 2.0 on Daytona (N = 21, gpt-6.1-terra)",
            "subtitle": "Real Linux/coding containers & unit-test verifiers (results/tb2_scaled_terra.jsonl)",
            "metric_label": "Pass Rate (%)",
            "cost_label": "Real Total Cost ($ USD)",
            "bars": [
                ("raw_log", 61.9, 5.65, RED, "13/21 (61.9%) | 4.35M in_tok | $5.65"),
                ("sliding_window", 47.6, 2.89, AMBER, "10/21 (47.6%) | 1.78M in_tok | $2.89 (-48.8%)"),
                ("rlm_v4_fold", 47.6, 2.82, CYAN, "10/21 (47.6%) | 1.80M in_tok | $2.82 (-50.1%, p=0.0007)"),
            ],
            "max_m": 80.0,
            "max_c": 6.5,
            "takeaway": "Takeaway: Within native context (<=28 turns), raw_log is the accuracy ceiling; rlm_v4_fold & sliding_window halve real USD cost (-50.1%, p=0.0007) at -14.3pp (McNemar p=0.25, n.s.).",
        },
        {
            "title": "Benchmark 2 — Who&When Real Long Traces (N = 30, 20–130 turns, up to 305K chars)",
            "subtitle": "Streaming failure attribution over external multi-agent traces (results/whowhen_30.jsonl)",
            "metric_label": "Step ±1 Localization (%)",
            "cost_label": "LLM Input Tokens (K)",
            "bars": [
                ("raw_log", 20.0, 845, RED, "6/30 (20.0%) | 845K in_tok | $2.69 frontier"),
                ("sliding_window", 6.7, 447, AMBER, "2/30 ( 6.7%) | 447K in_tok | blind compaction loses step IDs"),
                ("shaped_context", 23.3, 603, BLUE, "7/30 (23.3%) | 603K in_tok | +16.7pp vs sw (McNemar 5-0, p=0.06)"),
                ("rlm_sqlite_shaped", 20.0, 398, CYAN, "6/30 (20.0%) | 398K in_tok (-52.9%, p=0.0003) | -49.8% frontier $"),
            ],
            "max_m": 30.0,
            "max_c": 950.0,
            "takeaway": "Takeaway: On massive external read-only traces, SQLite+FTS5+REPL cuts LLM input tokens -52.9% (p=0.0003) and delivers 3x sliding_window's step localization!",
        },
        {
            "title": "Benchmark 3 — Engineering Iteration Arc on TB 2.0 Sample (N = 9 Paired, gpt-6.1-terra)",
            "subtitle": "How fixing fresh-tip spilling + adding TracePress lm_fold recovered pass rate (results/tb2_sample_terra_10.jsonl)",
            "metric_label": "Pass Rate (%)",
            "cost_label": "Real Total Cost ($ USD)",
            "bars": [
                ("rlm_v1 (spill=1.4K)", 33.3, 0.83, RED, "3/9 (33.3%) | 16.2 L2 ops/task (spilled age=0 -> turn cap)"),
                ("rlm_v3 (age-decay)", 44.4, 1.33, BLUE, "4/9 (44.4%) | 0.7 L2 ops/task (fresh_k=2 @ 18K fixed loops)"),
                ("rlm_v4_fold (+lm_fold)", 55.6, 1.20, CYAN, "5/9 (55.6%) | +11.1pp & -9.9% $ vs v3 (tied raw_log & sw!)"),
                ("raw_log (ceiling)", 55.6, 2.19, GRAY_BOX, "5/9 (55.6%) | 1.76M in_tok | $2.19 (rlm_v4_fold saves -45.2%)"),
            ],
            "max_m": 75.0,
            "max_c": 2.5,
            "takeaway": "Takeaway: Never spill age=0; decay age>=1 to L2 SQLite and fold evicted steps via cheap gpt-6-luna lm_fold (~$0.001/task) -> strictly Pareto-better!",
        },
    ]

    frames = []
    durations = []

    for sl in slides:
        # Animate bars growing in 4 smooth steps + hold final frame
        for frac in (0.35, 0.70, 1.0):
            img = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(img)

            d.text((28, 20), sl["title"], fill=TEXT, font=font_sans(21, bold=True))
            d.text((28, 50), sl["subtitle"], fill=MUTED, font=font_sans(13))

            # Left chart: Accuracy / Pass Rate
            rr(d, (28, 86, 568, 520), r=12, fill=PANEL, outline=BORDER, width=1)
            d.text((48, 102), sl["metric_label"], fill=GREEN, font=font_mono(15, bold=True))

            # Right chart: Cost / Tokens
            rr(d, (592, 86, 1132, 520), r=12, fill=PANEL, outline=BORDER, width=1)
            d.text((612, 102), sl["cost_label"] + " (lower is better)", fill=CYAN, font=font_mono(15, bold=True))

            n_bars = len(sl["bars"])
            row_h = 340 // n_bars
            for i, (name, mval, cval, col, note) in enumerate(sl["bars"]):
                y = 148 + i * row_h
                # Left bar
                d.text((48, y), name, fill=TEXT, font=font_mono(13, bold=True))
                rr(d, (48, y + 22, 540, y + 48), r=6, fill=(38, 46, 66))
                mw = max(8, int(492 * min(1.0, (mval * frac) / sl["max_m"])))
                rr(d, (48, y + 22, 48 + mw, y + 48), r=6, fill=col)
                d.text((48 + mw + 8 if mw < 420 else 48 + mw - 65, y + 27), f"{mval*frac:.1f}%", fill=(15, 20, 30) if mw >= 420 else TEXT, font=font_mono(12, bold=True))

                # Right bar
                d.text((612, y), note[:62], fill=MUTED, font=font_mono(11))
                rr(d, (612, y + 22, 1104, y + 48), r=6, fill=(38, 46, 66))
                cw = max(8, int(492 * min(1.0, (cval * frac) / sl["max_c"])))
                rr(d, (612, y + 22, 612 + cw, y + 48), r=6, fill=col)
                c_str = f"${cval*frac:.2f}" if "$" in sl["cost_label"] else f"{int(cval*frac)}K"
                d.text((612 + cw + 8 if cw < 420 else 612 + cw - 65, y + 27), c_str, fill=(15, 20, 30) if cw >= 420 else TEXT, font=font_mono(12, bold=True))

            # Takeaway banner
            rr(d, (28, 536, 1132, 616), r=10, fill=PANEL, outline=CYAN, width=1)
            d.text((46, 550), sl["takeaway"][:118], fill=TEXT, font=font_sans(13, bold=True))
            if len(sl["takeaway"]) > 118:
                d.text((46, 574), sl["takeaway"][118:], fill=TEXT, font=font_sans(13, bold=True))

            frames.append(img)
            durations.append(300 if frac < 1.0 else 3200)

    save_gif(frames, OUT_DIR / "04_benchmark_tradeoff.gif", durations, preview_idx=2)


if __name__ == "__main__":
    make_gif_four_arms()
    make_gif_age_decay()
    make_gif_jev_pipeline()
    make_gif_results_dashboard()

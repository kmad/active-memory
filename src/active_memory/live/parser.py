"""Deterministic terminal step analyzer and structural code/data outliner (zero LLM cost)."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any

from active_memory.live.protocol import ResourceRef, StepEvent
from active_memory.store import StepScore

_EXIT_CODE_RE = re.compile(r"(?:^|\s)exit_code=(-?\d+)\b")

# High-impact environment/system hazard signatures (checked even when exit_code == 0)
HAZARD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dpkg was interrupted", re.compile(r"dpkg was interrupted", re.IGNORECASE)),
    ("E: dpkg", re.compile(r"E:\s*dpkg", re.IGNORECASE)),
    ("Unable to locate package", re.compile(r"Unable to locate package", re.IGNORECASE)),
    ("Temporary failure in name resolution", re.compile(r"Temporary failure in name resolution", re.IGNORECASE)),
    ("Connection refused", re.compile(r"Connection refused", re.IGNORECASE)),
    ("Permission denied", re.compile(r"Permission denied", re.IGNORECASE)),
    ("No space left on device", re.compile(r"No space left on device", re.IGNORECASE)),
    ("Segmentation fault", re.compile(r"Segmentation fault", re.IGNORECASE)),
    ("ModuleNotFoundError", re.compile(r"ModuleNotFoundError")),
    ("SyntaxError", re.compile(r"SyntaxError")),
    ("AssertionError", re.compile(r"AssertionError")),
    ("Traceback (most recent call last)", re.compile(r"Traceback \(most recent call last\)")),
    ("command not found", re.compile(r"command not found", re.IGNORECASE)),
    ("TOOL CALL ERROR", re.compile(r"TOOL CALL ERROR", re.IGNORECASE)),
    ("OUTPUT TRUNCATED", re.compile(r"OUTPUT TRUNCATED", re.IGNORECASE)),
)

_IGNORED_PATHS = frozenset(
    {
        "/dev/null",
        "/dev/stderr",
        "/dev/stdout",
        "/dev/stdin",
        "-",
        ".",
        "..",
        "eof",
        "pyeof",
        "end",
        "true",
        "false",
        "then",
        "fi",
        "do",
        "done",
        "in",
        "else",
        "elif",
    }
)

_SHELL_OPERATORS = frozenset({"|", "||", "&&", ";", "&", ">", ">>", "<", "<<", "<<<", "1>", "2>", "2>>", "&>", "2>&1", "1>&2"})

_TEST_VERIFY_RE = re.compile(
    r"\b(pytest|unittest|ctest|nosetests|tox|jest|mocha|vitest|cargo\s+test|go\s+test|npm\s+test|yarn\s+test|make\s+(?:test|check)|python3?\s+-m\s+(?:pytest|unittest)|diff\b|cmp\b|md5sum|sha256sum)\b",
    re.IGNORECASE,
)
_TEST_SCRIPT_RE = re.compile(r"\b(?:python3?|bash|sh|node)\s+\S*(?:test_|_test|verify|check)\S*", re.IGNORECASE)

_BUILD_INSTALL_RE = re.compile(
    r"\b(apt-get|apt\s+(?:install|update|upgrade|remove|autoremove|fix-broken)|dpkg|pip3?\s+(?:install|uninstall|wheel)|uv\s+(?:pip|add|sync|run\s+setup)|conda\s+install|npm\s+(?:install|ci|run\s+build)|yarn\s+(?:add|install|build)|cargo\s+(?:build|check|install)|make\b|cmake\b|gcc\b|g\+\+|clang\b|javac\b|go\s+build|rustc\b|\./configure|meson\b|ninja\b|docker\s+build|brew\s+install)\b",
    re.IGNORECASE,
)

_INSPECT_ENV_RE = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:ls|ll|find|pwd|whoami|uname|env|printenv|which|whereis|ps|df|du|free|lsblk|ip|ifconfig|netstat|ss|tree|stat|file|wc|grep|rg|ag|git\s+(?:status|log|diff|branch|show|rev-parse)|dpkg\s+-l|pip3?\s+(?:list|show|freeze)|python3?\s+--version|node\s+-v)\b",
    re.IGNORECASE,
)

_FILE_WRITE_CMD_RE = re.compile(
    r"\b(git\s+(?:commit|apply|checkout|mv|rm)|patch\b|sed\s+-i|tee\b|touch\b|mkdir\b|chmod\b|chown\b|rm\s+-)",
    re.IGNORECASE,
)

# Python inline read/write detection
_PY_OPEN_RE = re.compile(
    r"""open\(\s*(['"])([^'"]+)\1(?:\s*,\s*(?:mode\s*=\s*)?(['"])([^'"]*)\3)?""",
)
_PY_PATH_READ_RE = re.compile(r"""Path\(\s*(['"])([^'"]+)\1\s*\)\.read_(?:text|bytes)\(""")
_PY_PATH_WRITE_RE = re.compile(r"""Path\(\s*(['"])([^'"]+)\1\s*\)\.write_(?:text|bytes)\(""")

# Shell redirection detection (excludes <<, <<<, >&, 2>&1)
_REDIR_RE = re.compile(r"""(?<![<&>0-9])(?:[12&]?>>?)\s*(?!&)(['"]?)([^\s;&|<>'"]+)\1""")


def parse_exit_code(obs: str) -> int | None:
    """Parse ``exit_code=<N>`` from a container observation string."""
    if not obs:
        return None
    m = _EXIT_CODE_RE.search(obs[:400])
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _normalize_path(raw: str) -> str | None:
    """Clean and validate a candidate file path token; return ``None`` if not a real path."""
    s = raw.strip().strip("'\"")
    if not s:
        return None
    if s in _SHELL_OPERATORS or s.lower() in _IGNORED_PATHS:
        return None
    if s.startswith(("-", "$", "`", "http://", "https://", "ftp://", "&")):
        return None
    if s.startswith("/dev/"):
        return None
    if any(ch in s for ch in ("*", "?", "\n", "\r", "=", ";", "|", "(", ")", ">", "<")):
        return None
    if re.fullmatch(r"\d+", s):
        return None
    while s.startswith("./") and len(s) > 2:
        s = s[2:]
    if not s or s in (".", ".."):
        return None
    return s


def _safe_split_shell(segment: str) -> list[str]:
    """Tokenize a shell command segment gracefully even with unmatched quotes."""
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _strip_thought_prefix(action: str) -> str:
    """Strip leading ``[THOUGHT] ...\\n`` reasoning prefix injected by harbor_agent."""
    if not action:
        return ""
    s = action
    if s.startswith("[THOUGHT]"):
        nl = s.find("\n")
        if nl != -1:
            return s[nl + 1 :].lstrip()
        return ""
    return s


def _split_compound_commands(action: str) -> list[str]:
    """Split a shell command on &&, ||, ;, or newlines (respecting simple quotes)."""
    # Strip heredoc body lines so file contents aren't parsed as shell commands
    action = _strip_thought_prefix(action)
    lines = action.splitlines()
    if len(lines) > 1:
        kept: list[str] = []
        i = 0
        while i < len(lines):
            ln = lines[i]
            kept.append(ln)
            m_hd = re.search(r"<<-?\s*(['\"]?)([A-Za-z0-9_.-]+)\1", ln)
            if m_hd:
                delim = m_hd.group(2)
                i += 1
                while i < len(lines) and lines[i].strip() != delim:
                    i += 1
            i += 1
        cmd_text = "\n".join(kept)
    else:
        cmd_text = action

    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(cmd_text)
    while i < n:
        ch = cmd_text[i]
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double:
            if ch in (";", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
            elif ch == "&" and i + 1 < n and cmd_text[i + 1] == "&":
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                i += 1
            elif ch == "|" and i + 1 < n and cmd_text[i + 1] == "|":
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                i += 1
            else:
                buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _split_pipeline(segment: str) -> list[str]:
    """Split a single command segment on unquoted single pipe ``|``."""
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    for ch in segment:
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == "|" and not in_single and not in_double:
            p = "".join(buf).strip()
            if p:
                parts.append(p)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_sed_slice(tokens: list[str]) -> tuple[str | None, list[str], bool]:
    """Parse ``sed`` args -> ``(slice_key, file_args, is_inplace)``."""
    is_inplace = False
    slice_key: str | None = None
    files: list[str] = []
    skip_next = False
    expect_script = True

    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if skip_next:
            # Handle -e <script> or -f <file>
            m = re.search(r"(\d+)\s*,\s*(\d+|\$)\s*p", tok)
            if m and slice_key is None:
                slice_key = f"lines:{m.group(1)}-{m.group(2)}"
            skip_next = False
            i += 1
            continue
        if tok == "-i" or tok.startswith("-i"):
            is_inplace = True
            # BSD sed: `sed -i '' ...`
            if tok == "-i" and i + 1 < len(tokens) and tokens[i + 1] == "":
                i += 2
                continue
            i += 1
            continue
        if tok in ("-e", "-f"):
            expect_script = False
            skip_next = True
            i += 1
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if expect_script:
            expect_script = False
            m = re.search(r"(\d+)\s*,\s*(\d+|\$)\s*(?:p|!d)", tok)
            if m:
                slice_key = f"lines:{m.group(1)}-{m.group(2)}"
            else:
                m_single = re.fullmatch(r"(\d+)p", tok.strip())
                if m_single:
                    slice_key = f"lines:{m_single.group(1)}-{m_single.group(1)}"
            i += 1
            continue
        p = _normalize_path(tok)
        if p:
            files.append(p)
        i += 1

    return slice_key, files, is_inplace


def _parse_head_tail(tokens: list[str], cmd: str) -> tuple[str, list[str]]:
    """Parse ``head`` / ``tail`` args -> ``(slice_key, file_args)``."""
    count = "10"
    files: list[str] = []
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-n", "--lines", "-c", "--bytes"):
            if i + 1 < len(tokens):
                count = tokens[i + 1].lstrip("+")
                i += 2
                continue
        elif re.fullmatch(r"-\d+", tok):
            count = tok[1:]
        elif tok.startswith("-n") and len(tok) > 2:
            count = tok[2:].lstrip("+")
        elif tok.startswith("-"):
            pass
        else:
            p = _normalize_path(tok)
            if p:
                files.append(p)
        i += 1
    return f"{cmd}:{count}", files


def _strip_redirections(stage: str) -> tuple[str, list[str]]:
    """Remove shell output redirections from a command stage and return ``(cleaned_stage, redir_targets)``."""
    targets: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        p = _normalize_path(m.group(2))
        if p:
            targets.append(p)
        return " "

    # First strip fd-duplication like 2>&1, >&2, 1>&2 so they aren't confused with files
    cleaned = re.sub(r"\b\d*>&\d+\b", " ", stage)
    # Strip heredoc operator + delimiter (`<<EOF`, `<<'EOF'`, `<<-EOF`)
    cleaned = re.sub(r"<<-?\s*(['\"]?)[A-Za-z0-9_.-]+\1", " ", cleaned)
    cleaned = _REDIR_RE.sub(_collect, cleaned)
    return cleaned, targets


def extract_file_slices(action: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Extract ``(read_slices, edited_files)`` from a shell/tool action string.

    Each item in ``read_slices`` is ``(normalized_path, slice_key)``, where
    ``slice_key`` is e.g. ``"full"``, ``"lines:1-240"``, ``"head:100"``, ``"tail:50"``.
    """
    action = _strip_thought_prefix(action)
    if not action:
        return [], []

    read_slices: list[tuple[str, str]] = []
    edited: list[str] = []

    def _add_read(path: str, skey: str) -> None:
        item = (path, skey)
        if item not in read_slices:
            read_slices.append(item)

    def _add_edit(path: str) -> None:
        if path not in edited:
            edited.append(path)

    for seg in _split_compound_commands(action):
        stages = _split_pipeline(seg)
        stage_reads: list[list[tuple[str, str]]] = []
        pipe_slice_override: str | None = None

        for idx, raw_stage in enumerate(stages):
            cleaned_stage, redir_targets = _strip_redirections(raw_stage)
            for rt in redir_targets:
                _add_edit(rt)

            tokens = _safe_split_shell(cleaned_stage)
            # Strip leading env assignments like FOO=bar or sudo
            while tokens and (
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[0])
                or tokens[0] in ("sudo", "env", "time", "timeout")
            ):
                if tokens[0] == "timeout" and len(tokens) > 2:
                    tokens = tokens[2:]
                else:
                    tokens = tokens[1:]

            if not tokens:
                stage_reads.append([])
                continue

            cmd = Path(tokens[0]).name.lower()
            cur_reads: list[tuple[str, str]] = []

            if cmd in ("cat", "nl", "less", "more"):
                # `cat > file` or `cat <<EOF > file` has no source file args -> write only
                file_args = [p for tok in tokens[1:] if not tok.startswith("-") and (p := _normalize_path(tok))]
                for p in file_args:
                    cur_reads.append((p, "full"))
            elif cmd == "sed":
                skey, files, is_inplace = _parse_sed_slice(tokens)
                if is_inplace:
                    for p in files:
                        _add_edit(p)
                elif files:
                    for p in files:
                        cur_reads.append((p, skey or "full"))
                elif idx > 0 and skey:
                    pipe_slice_override = skey
            elif cmd in ("head", "tail"):
                skey, files = _parse_head_tail(tokens, cmd)
                if files:
                    for p in files:
                        cur_reads.append((p, skey))
                elif idx > 0:
                    pipe_slice_override = skey
            elif cmd == "awk":
                # Skip program arg (first non-flag token unless -f given)
                expect_prog = True
                i = 1
                while i < len(tokens):
                    tok = tokens[i]
                    if tok in ("-F", "-v", "-f"):
                        if tok == "-f":
                            expect_prog = False
                        i += 2
                        continue
                    if tok.startswith("-"):
                        i += 1
                        continue
                    if expect_prog:
                        expect_prog = False
                        i += 1
                        continue
                    p = _normalize_path(tok)
                    if p:
                        cur_reads.append((p, "full"))
                    i += 1
            elif cmd == "tee":
                for tok in tokens[1:]:
                    if not tok.startswith("-"):
                        p = _normalize_path(tok)
                        if p:
                            _add_edit(p)
            elif cmd == "touch":
                for tok in tokens[1:]:
                    if not tok.startswith("-"):
                        p = _normalize_path(tok)
                        if p:
                            _add_edit(p)
            elif cmd in ("cp", "mv"):
                non_flags = [p for tok in tokens[1:] if not tok.startswith("-") and (p := _normalize_path(tok))]
                if len(non_flags) >= 2:
                    _add_edit(non_flags[-1])

            stage_reads.append(cur_reads)

        # Propagate piped slice (e.g. `nl -ba interp.py | sed -n '1,240p'`) to stage 0 reads
        for idx, cur_reads in enumerate(stage_reads):
            for p, skey in cur_reads:
                effective_key = pipe_slice_override if (idx == 0 and skey == "full" and pipe_slice_override) else skey
                _add_read(p, effective_key)

    # Also inspect inline Python code for open(...) / Path(...).read_text / write_text.
    # Tag inline Python reads with slice_key="py_open" so WorkingSetModule can distinguish
    # script data access from terminal `cat`/`sed` file inspections.
    for m in _PY_OPEN_RE.finditer(action):
        p = _normalize_path(m.group(2))
        if not p:
            continue
        mode = (m.group(4) or "r").lower()
        if any(ch in mode for ch in ("w", "a", "x", "+")):
            _add_edit(p)
        else:
            _add_read(p, "py_open")

    for m in _PY_PATH_READ_RE.finditer(action):
        p = _normalize_path(m.group(2))
        if p:
            _add_read(p, "py_open")

    for m in _PY_PATH_WRITE_RE.finditer(action):
        p = _normalize_path(m.group(2))
        if p:
            _add_edit(p)

    # If a path was explicitly written via `cat > file` or `sed -i`, ensure it isn't also counted as a read
    edited_set = set(edited)
    if edited_set and not any(tok in action for tok in ("open(", ".read_text", ".read_bytes")):
        read_slices = [(p, sk) for (p, sk) in read_slices if p not in edited_set]

    return read_slices, edited


def detect_hazards(observation: str, max_hazards: int = 8) -> list[str]:
    """Deterministically scan observation text for high-impact hazards (even when exit_code=0)."""
    if not observation:
        return []
    found: list[str] = []
    seen_lines: set[str] = set()
    lines = observation.splitlines()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        for _tag, pat in HAZARD_PATTERNS:
            if pat.search(stripped):
                clipped = stripped[:180]
                key = clipped.lower()
                if key not in seen_lines:
                    seen_lines.add(key)
                    found.append(clipped)
                    if len(found) >= max_hazards:
                        return found
                break
    return found


def classify_command_kind(action: str, read_files: list[str], edited_files: list[str]) -> str:
    """Classify a command into one of 6 canonical kinds."""
    act = _strip_thought_prefix(action or "").strip()
    if not act:
        return "other"

    has_test = bool(_TEST_VERIFY_RE.search(act) or _TEST_SCRIPT_RE.search(act))
    has_build = bool(_BUILD_INSTALL_RE.search(act))
    has_write = bool(edited_files or _FILE_WRITE_CMD_RE.search(act))

    if has_test and not edited_files:
        return "test_verify"
    if has_write:
        return "file_write"
    if has_test:
        return "test_verify"
    if has_build:
        return "build_install"
    if read_files:
        return "file_read"
    if _INSPECT_ENV_RE.search(act):
        return "inspect_env"
    return "other"


_COMMAND_TO_EVENT_KIND: dict[str, str] = {
    "file_read": "read",
    "file_write": "write",
    "test_verify": "verify",
    "build_install": "install_build",
    "inspect_env": "inspect",
    "other": "other",
}


def analyze_step(
    step_id: int,
    actor: str,
    action: str,
    observation: str,
    metadata: dict[str, Any] | None = None,
    score: StepScore | None = None,
) -> StepEvent:
    """Deterministically parse a step into a structured ``StepEvent`` (zero LLM cost)."""
    meta = dict(metadata or {})
    exit_code = parse_exit_code(observation)
    read_slices, edited_files = extract_file_slices(action)
    read_files: list[str] = []
    resources: list[ResourceRef] = []
    for p, sk in read_slices:
        if p not in read_files:
            read_files.append(p)
        resources.append(ResourceRef(kind="file", uri=p, slice_key=sk, op="read"))
    for p in edited_files:
        resources.append(ResourceRef(kind="file", uri=p, slice_key="full", op="write"))
    if read_slices:
        meta["read_slices"] = read_slices

    hazards = detect_hazards(observation)
    is_error = (
        (exit_code is not None and exit_code != 0)
        or bool(hazards)
        or ("EXEC ERROR:" in (observation or ""))
    )
    command_kind = classify_command_kind(action, read_files, edited_files)
    event_kind = _COMMAND_TO_EVENT_KIND.get(command_kind, "other")
    reasoning = str(meta.get("reasoning", "") or "")
    if not reasoning and actor == "agent" and action == "thought":
        reasoning = (observation or "")[:300]

    return StepEvent(
        step_id=step_id,
        actor=actor,
        action=action,
        observation=observation,
        exit_code=exit_code,
        is_error=is_error,
        command_kind=command_kind,
        event_kind=event_kind,
        resources=resources,
        read_files=read_files,
        edited_files=edited_files,
        hazards=hazards,
        reasoning=reasoning,
        score=score,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Structural Outliner
# ---------------------------------------------------------------------------

_PY_STRUCT_RE = re.compile(
    r"^(?:(?:from\s+\S+\s+import|import\s+\S+)|(?:async\s+)?def\s+\w+|class\s+\w+|@\w+|[A-Z_][A-Z0-9_]{2,}\s*=|[a-z_][a-z0-9_]*\s*(?::\s*[^=]+)?=\s*(?:[\[\(\{]|re\.compile|dataclass|namedtuple|TypeVar))"
)
_PY_METHOD_RE = re.compile(r"^\s{1,8}(?:async\s+)?def\s+\w+")
_C_LIKE_STRUCT_RE = re.compile(
    r"^(?:#include\b|#define\b|package\s+\w+|use\s+\S+|export\s+|pub\s+(?:fn|struct|enum|trait|type|mod)\b|(?:async\s+)?function\s+\w+|(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\(|(?:struct|class|enum|interface|trait|impl|type|func|fn)\s+\w+|[A-Za-z_][\w:*<>\s]+\s+\*?[A-Za-z_]\w*\s*\([^;]*\)\s*\{?\s*$)"
)
_SCHEME_STRUCT_RE = re.compile(
    r"^\s*\((?:define(?:-syntax|-record-type|-values)?|defun|defn|defmacro|defstruct|struct|module|library|require|provide)\b"
)
_GENBANK_KEY_RE = re.compile(
    r"^(?:LOCUS|DEFINITION|ACCESSION|VERSION|SOURCE|ORIGIN)\b|^\s{2}ORGANISM\b|^FEATURES\b|^\s{5}(?:source|gene|CDS|mRNA|tRNA|rRNA|misc_feature|promoter|terminator)\s+|^\s{21}/(?:gene|product|locus_tag|note)="
)
_MD_HEADING_RE = re.compile(r"^#{1,4}\s+\S")


def _strip_obs_wrapper(text: str) -> str:
    """Remove leading ``exit_code=N\\nSTDOUT:\\n`` wrapper when outlining file contents."""
    if not text:
        return ""
    m = re.match(r"^exit_code=-?\d+\nSTDOUT:\n", text)
    if m:
        return text[m.end() :]
    return text


def _detect_outline_kind(body: str, file_hint: str) -> str:
    ext = Path(file_hint).suffix.lower() if file_hint else ""
    if ext in (".py", ".pyi"):
        return "python"
    if ext in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java"):
        return "clike"
    if ext in (".scm", ".ss", ".rkt", ".lisp", ".cl", ".el", ".clj"):
        return "scheme"
    if ext in (".fa", ".fasta", ".fna", ".faa", ".ffn"):
        return "fasta"
    if ext in (".gb", ".gbk", ".genbank"):
        return "genbank"
    if ext == ".json":
        return "json"
    if ext in (".md", ".markdown"):
        return "markdown"

    # Content-based heuristics
    sample_lines = [ln for ln in body.splitlines()[:60] if ln.strip()]
    if not sample_lines:
        return "fallback"
    first = sample_lines[0].lstrip()
    if first.startswith(">") and sum(1 for ln in sample_lines if ln.startswith(">")) >= 1:
        return "fasta"
    if first.startswith("LOCUS "):
        return "genbank"
    if first.startswith(("{", "[")) and body.rstrip().endswith(("}", "]")):
        return "json"
    if sum(1 for ln in sample_lines if _SCHEME_STRUCT_RE.match(ln)) >= 2:
        return "scheme"
    if sum(1 for ln in sample_lines if re.match(r"^(?:def |async def |class |from \S+ import |import )", ln)) >= 2:
        return "python"
    if sum(1 for ln in sample_lines if _MD_HEADING_RE.match(ln)) >= 2:
        return "markdown"
    if sum(1 for ln in sample_lines if _C_LIKE_STRUCT_RE.match(ln)) >= 2:
        return "clike"
    return "fallback"


def _strip_existing_lineno(line: str) -> tuple[int | None, str]:
    """If ``nl`` / ``cat -n`` prefixed a line number, extract it."""
    m = re.match(r"^\s*(\d+)\t(.*)$", line)
    if m:
        return int(m.group(1)), m.group(2)
    return None, line


def extract_structural_outline(text: str, file_hint: str = "", max_chars: int = 1200) -> str:
    """Build a compact line-numbered structural outline for decayed code/data outputs."""
    body = _strip_obs_wrapper(text or "")
    raw_lines = body.splitlines()
    total_lines = len(raw_lines)
    if total_lines == 0:
        return "[Outline (empty)]"

    kind = _detect_outline_kind(body, file_hint)
    picked: list[str] = []

    if kind == "json":
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                picked.append(f"JSON object ({len(parsed)} top-level keys):")
                for k, v in list(parsed.items())[:40]:
                    if isinstance(v, dict):
                        desc = f"dict({len(v)} keys)"
                    elif isinstance(v, list):
                        desc = f"list({len(v)} items)"
                    else:
                        desc = repr(v)[:60]
                    picked.append(f"  {k!r}: {desc}")
            elif isinstance(parsed, list):
                picked.append(f"JSON array ({len(parsed)} items)")
                if parsed and isinstance(parsed[0], dict):
                    picked.append(f"  item[0] keys: {list(parsed[0].keys())[:15]}")
        except Exception:
            for idx, ln in enumerate(raw_lines, 1):
                if re.match(r'^\s{0,2}"[^"]+"\s*:', ln):
                    picked.append(f"L{idx}: {ln.strip()[:120]}")

    elif kind == "fasta":
        cur_header: str | None = None
        cur_header_line = 0
        seq_bp = 0
        for idx, ln in enumerate(raw_lines, 1):
            s = ln.strip()
            if s.startswith(">"):
                if cur_header is not None:
                    picked.append(f"L{cur_header_line}: {cur_header[:110]} ({seq_bp} bp/aa)")
                cur_header = s
                cur_header_line = idx
                seq_bp = 0
            elif cur_header is not None and s:
                seq_bp += len(s)
        if cur_header is not None:
            picked.append(f"L{cur_header_line}: {cur_header[:110]} ({seq_bp} bp/aa)")

    elif kind == "genbank":
        for idx, ln in enumerate(raw_lines, 1):
            if _GENBANK_KEY_RE.match(ln):
                picked.append(f"L{idx}: {ln.rstrip()[:120]}")

    elif kind == "python":
        for idx, raw_ln in enumerate(raw_lines, 1):
            parsed_no, ln = _strip_existing_lineno(raw_ln)
            lno = parsed_no if parsed_no is not None else idx
            if _PY_STRUCT_RE.match(ln) or _PY_METHOD_RE.match(ln):
                picked.append(f"L{lno}: {ln.rstrip()[:120]}")

    elif kind == "clike":
        for idx, raw_ln in enumerate(raw_lines, 1):
            parsed_no, ln = _strip_existing_lineno(raw_ln)
            lno = parsed_no if parsed_no is not None else idx
            if _C_LIKE_STRUCT_RE.match(ln.strip()):
                picked.append(f"L{lno}: {ln.rstrip()[:120]}")

    elif kind == "scheme":
        for idx, raw_ln in enumerate(raw_lines, 1):
            parsed_no, ln = _strip_existing_lineno(raw_ln)
            lno = parsed_no if parsed_no is not None else idx
            if _SCHEME_STRUCT_RE.match(ln):
                picked.append(f"L{lno}: {ln.rstrip()[:120]}")

    elif kind == "markdown":
        for idx, raw_ln in enumerate(raw_lines, 1):
            parsed_no, ln = _strip_existing_lineno(raw_ln)
            lno = parsed_no if parsed_no is not None else idx
            if _MD_HEADING_RE.match(ln):
                picked.append(f"L{lno}: {ln.strip()[:120]}")

    # Fallback if no structural items matched or kind == "fallback"
    if not picked:
        non_empty = [(idx, ln.rstrip()) for idx, ln in enumerate(raw_lines, 1) if ln.strip()]
        if len(non_empty) <= 12:
            picked = [f"L{i}: {ln[:140]}" for i, ln in non_empty]
        else:
            head = [f"L{i}: {ln[:140]}" for i, ln in non_empty[:6]]
            sig = [
                f"L{i}: {ln[:140]}"
                for i, ln in non_empty[6:-5]
                if any(
                    k in ln.upper()
                    for k in ("ERROR", "TRACEBACK", "FAILED", "EXCEPTION", "WARN", "ROOT_CAUSE", "TODO", "FIXME", "PASS")
                )
            ][:5]
            tail = [f"L{i}: {ln[:140]}" for i, ln in non_empty[-5:]]
            picked = head + (["... [signal lines] ..."] + sig if sig else []) + ["... [tail] ..."] + tail

    header = f"[Structural Outline ({kind}, {total_lines} lines" + (f", {file_hint}" if file_hint else "") + ")]"
    out_lines = [header]
    used = len(header)
    for item in picked:
        if used + len(item) + 1 > max_chars - 30:
            remaining = len(picked) - (len(out_lines) - 1)
            if remaining > 0:
                out_lines.append(f"... [+{remaining} more outline items]")
            break
        out_lines.append(item)
        used += len(item) + 1
    return "\n".join(out_lines)

"""Pluggable domain adapters (GenericToolAdapter, ShellStepAdapter, CompositeStepAdapter)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from active_memory.live.parser import (
    HAZARD_PATTERNS,
    _normalize_path,
    _strip_obs_wrapper,
    _strip_thought_prefix,
    analyze_step,
    extract_structural_outline,
    parse_exit_code,
)
from active_memory.live.protocol import ResourceRef, StepAdapter, StepEvent
from active_memory.store import StepScore

# ---------------------------------------------------------------------------
# Generic error / hazard detection
# ---------------------------------------------------------------------------

_HTTP_ERROR_RE = re.compile(
    r"(?:"
    r"\bHTTP(?:/[12](?:\.\d)?)?\s+(?:403|404|429|500|502|503)\b"
    r"|\b(?:HTTPError|status_code|status\s+code|status|returned\s+error)\s*[:=]?\s*(?:403|404|429|500|502|503)\b"
    r"|\b(?:403\s+Forbidden|404\s+Not\s+Found|429\s+Too\s+Many\s+Requests|500\s+Internal\s+Server\s+Error|502\s+Bad\s+Gateway|503\s+Service\s+Unavailable)\b"
    r"|\bAPI\s+rate\s+limit\s+exceeded\b"
    r")",
    re.IGNORECASE,
)

GENERIC_HAZARD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *HAZARD_PATTERNS,
    ("EXEC ERROR:", re.compile(r"EXEC ERROR:", re.IGNORECASE)),
    ("SQL ERROR:", re.compile(r"SQL ERROR:", re.IGNORECASE)),
    ("LOG ERROR:", re.compile(r"LOG ERROR:", re.IGNORECASE)),
    ("SEARCH ERROR:", re.compile(r"SEARCH ERROR:", re.IGNORECASE)),
    ("HTTP error", _HTTP_ERROR_RE),
    ("Traceback", re.compile(r"\bTraceback\b")),
)

_HARD_TOOL_ERROR_RE = re.compile(
    r"(?:EXEC ERROR:|SQL ERROR:|LOG ERROR:|SEARCH ERROR:|TOOL CALL ERROR|Unknown tool:)",
    re.IGNORECASE,
)

_SIGNAL_LINE_KEYWORDS = (
    "ERROR",
    "TRACEBACK",
    "FAILED",
    "EXCEPTION",
    "WARN",
    "FATAL",
    "CRITICAL",
    "ROOT_CAUSE",
    "AUDIT",
    "OVERRIDE",
    "REVOKE",
    "TIMEOUT",
    "TODO",
    "FIXME",
    "PASS",
    "TOTAL",
    "ANOMALY",
)


def detect_generic_hazards(observation: str, max_hazards: int = 8) -> list[str]:
    """Deterministically scan any observation for generic tool, HTTP, SQL, log, or runtime hazards."""
    if not observation:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for line in observation.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        for _tag, pat in GENERIC_HAZARD_PATTERNS:
            if pat.search(stripped):
                clipped = stripped[:180]
                key = clipped.lower()
                if key not in seen:
                    seen.add(key)
                    found.append(clipped)
                    if len(found) >= max_hazards:
                        return found
                break
    return found


def canonical_hazard_key(hazard_line: str) -> str:
    """Map a raw hazard line to a stable canonical hazard key."""
    if not hazard_line:
        return ""
    if hazard_line.lower().startswith("prior assumption invalidated"):
        return "Prior assumption invalidated"
    m_http = _HTTP_ERROR_RE.search(hazard_line)
    if m_http:
        m_code = re.search(r"\b(403|404|429|500|502|503)\b", m_http.group(0))
        return f"HTTP {m_code.group(1)}" if m_code else "HTTP error"
    for tag, pat in GENERIC_HAZARD_PATTERNS:
        if pat.search(hazard_line):
            return tag
    return hazard_line[:48].lower()


# ---------------------------------------------------------------------------
# URL scanning & canonicalization
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://[^\s'\"<>)\]}]+", re.IGNORECASE)
_NOISY_QUERY_KEYS = frozenset(
    {
        "token",
        "access_token",
        "api_key",
        "apikey",
        "key",
        "sig",
        "signature",
        "auth",
        "timestamp",
        "ts",
        "_",
        "t",
        "cb",
        "nonce",
        "cachebuster",
    }
)
_HTTP_WRITE_HINT_RE = re.compile(
    r"(?:-X\s*(?:POST|PUT|DELETE|PATCH)\b|--request(?:=|\s+)(?:POST|PUT|DELETE|PATCH)\b|\b(?:requests|httpx|session)\.(?:post|put|delete|patch)\s*\()",
    re.IGNORECASE,
)
_PURE_HEREDOC_WRITE_RE = re.compile(
    r"^\s*(?:cat|tee)\s+(?:-[a-zA-Z]+\s+)*(?:>>?\s*\S+\s*<<|<<[^\n]*>>?\s*\S+)",
    re.IGNORECASE,
)


def canonicalize_url(raw_url: str) -> tuple[str, str] | None:
    """Normalize an HTTP(S) URL into ``(canonical_uri, slice_key)``."""
    cleaned = (raw_url or "").strip().rstrip(".,;:\\")
    if not cleaned or not cleaned.lower().startswith(("http://", "https://")):
        return None
    try:
        parts = urlsplit(cleaned)
    except Exception:
        return None
    host = (parts.hostname or "").lower()
    if not host or any(ch in host for ch in ("{", "}", "$", "`")):
        return None
    port = parts.port
    if port and not ((parts.scheme == "http" and port == 80) or (parts.scheme == "https" and port == 443)):
        host = f"{host}:{port}"

    path = re.sub(r"/+", "/", parts.path or "/").rstrip("/") or "/"
    # Drop trailing template placeholder fragments like /{id}
    if "{" in path or "$" in path:
        path = re.sub(r"/[^/]*[\{$][^/]*", "", path) or "/"

    canonical_uri = f"{host}{path}"

    # Build deterministic slice_key from non-noisy query params
    kept_params: list[tuple[str, str]] = []
    for k, v in parse_qsl(parts.query, keep_blank_values=False):
        kl = k.lower()
        if kl in _NOISY_QUERY_KEYS or kl.startswith("utm_"):
            continue
        if "{" in v or "$" in v:
            continue
        kept_params.append((k, v))

    if not kept_params:
        slice_key = "full"
    else:
        kept_params.sort()
        qstr = "&".join(f"{k}={v}" for k, v in kept_params)
        if len(qstr) <= 48:
            slice_key = f"query:{qstr}"
        else:
            qhash = hashlib.sha1(qstr.encode("utf-8")).hexdigest()[:8]
            slice_key = f"query:{qhash}"

    return canonical_uri, slice_key


def url_endpoint_group(uri: str) -> str:
    """Group canonical URL URIs by host/repo/API family for loop detection."""
    s = (uri or "").strip().lower()
    if not s:
        return ""
    parts = [p for p in s.split("/") if p]
    if not parts:
        return s
    host = parts[0]
    segs = parts[1:]
    if host == "api.github.com" and len(segs) >= 3 and segs[0] == "repos":
        return "/".join([host, segs[0], segs[1], segs[2]])
    if host == "huggingface.co" and len(segs) >= 4 and segs[0] == "api":
        return "/".join([host, segs[0], segs[1], segs[2], segs[3]])
    if host == "huggingface.co" and len(segs) >= 3 and segs[0] in ("datasets", "spaces", "models"):
        return "/".join([host, segs[0], segs[1], segs[2]])
    return "/".join([host, *segs[:2]]) if segs else host


def extract_url_resources(action: str) -> list[ResourceRef]:
    """Extract canonical HTTP(S) URL ``ResourceRef``s from any shell/code/tool action text."""
    act = _strip_thought_prefix(action or "")
    if not act or "http" not in act.lower():
        return []
    # Do not treat URLs embedded inside a pure `cat > script.py <<EOF` file write as executed fetches.
    first_line = act.splitlines()[0] if act else ""
    if _PURE_HEREDOC_WRITE_RE.match(first_line) and not re.search(
        r"(?:&&|;)\s*(?:python3?|curl|wget|node|bash|sh)\b", act
    ):
        return []

    found: list[ResourceRef] = []
    seen: set[tuple[str, str, str]] = set()
    for m in _URL_RE.finditer(act):
        raw_url = m.group(0)
        parsed = canonicalize_url(raw_url)
        if not parsed:
            continue
        uri, slice_key = parsed
        # Inspect preceding ~90 chars for write HTTP method hints
        prefix = act[max(0, m.start() - 90) : m.start()]
        op = "write" if _HTTP_WRITE_HINT_RE.search(prefix) else "read"
        key = (uri, slice_key, op)
        if key not in seen:
            seen.add(key)
            found.append(ResourceRef(kind="url", uri=uri, slice_key=slice_key, op=op))
    return found


# ---------------------------------------------------------------------------
# Structured tool-call parsing & SQL helpers
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\((.*)\)\s*$", re.DOTALL)
_SQL_TABLE_RE = re.compile(
    r"\b(?:FROM|JOIN|INTO|UPDATE)\s+[`\"']?([A-Za-z_][A-Za-z0-9_.]*)[`\"']?",
    re.IGNORECASE,
)
_SQL_WRITE_START_RE = re.compile(
    r"^\s*(?:INSERT|UPDATE|DELETE|ALTER|DROP|CREATE|REPLACE|TRUNCATE)\b",
    re.IGNORECASE,
)
_SQL_KEYWORDS = frozenset({"select", "where", "set", "values", "dual", "unnest", "lateral"})

_WRITE_TOOL_HINTS = (
    "write",
    "edit",
    "patch",
    "create",
    "update",
    "delete",
    "remove",
    "save",
    "put",
    "post",
    "insert",
    "append",
    "replace",
    "modify",
    "set_",
)
_VERIFY_TOOL_HINTS = ("test", "verify", "check", "assert", "validate", "lint", "diff")
_INSTALL_TOOL_HINTS = ("install", "build", "compile", "deploy", "migrate")
_INSPECT_TOOL_HINTS = ("list_", "describe", "schema", "info", "status", "stat", "inspect")
_READ_TOOL_HINTS = ("read", "get", "fetch", "search", "query", "sql", "select", "load", "download", "open")


def _parse_tool_call(action: str) -> tuple[str, dict[str, Any], str] | None:
    """Parse ``tool_name({...})`` or ``tool_name(raw_arg)`` into ``(name, args_dict, raw_inner)``."""
    act = _strip_thought_prefix(action or "").strip()
    if not act:
        return None
    m = _TOOL_CALL_RE.match(act)
    if not m:
        return None
    name = m.group(1)
    inner = m.group(2).strip()
    if inner.startswith("{") and inner.endswith("}"):
        try:
            parsed = json.loads(inner)
            if isinstance(parsed, dict):
                return name, parsed, inner
        except Exception:
            pass
    return name, {}, inner


def _extract_sql_resources(sql_text: str, tool_name: str = "run_sql") -> list[ResourceRef]:
    """Extract normalized table/query ``ResourceRef``s from a SQL string."""
    norm = re.sub(r"\s+", " ", (sql_text or "").strip())
    if not norm:
        return []
    qhash = hashlib.sha1(norm.lower().encode("utf-8")).hexdigest()[:8]
    op = "write" if _SQL_WRITE_START_RE.match(norm) else "read"
    tables: list[str] = []
    for m in _SQL_TABLE_RE.finditer(norm):
        tbl = m.group(1).strip("`\"'")
        if tbl and tbl.lower() not in _SQL_KEYWORDS and tbl not in tables:
            tables.append(tbl)
    if tables:
        if op == "write":
            return [ResourceRef(kind="table", uri=t, slice_key="full", op="write") for t in tables]
        return [ResourceRef(kind="table", uri=tables[0], slice_key=f"query:{qhash}", op="read")]
    return [ResourceRef(kind="query", uri=tool_name, slice_key=f"query:{qhash}", op=op)]


def _compute_line_slice(args: dict[str, Any]) -> str:
    """Build a canonical line-range slice key from structured tool args."""
    if "start_line" in args or "end_line" in args or "num_lines" in args or "offset" in args:
        start = args.get("start_line", args.get("offset", 0))
        if "end_line" in args and args["end_line"] is not None:
            return f"lines:{start}-{args['end_line']}"
        if "num_lines" in args and args["num_lines"] is not None:
            try:
                end = int(start) + int(args["num_lines"]) - 1
                return f"lines:{start}-{end}"
            except (TypeError, ValueError):
                return f"lines:{start}+{args['num_lines']}"
        if "limit" in args and args["limit"] is not None:
            return f"lines:{start}+{args['limit']}"
        return f"lines:{start}-end"
    return "full"


def _classify_tool_event_kind(tool_name: str, resources: list[ResourceRef]) -> str:
    low = tool_name.lower()
    if any(k in low for k in _VERIFY_TOOL_HINTS):
        return "verify"
    if any(r.op == "write" for r in resources) or any(k in low for k in _WRITE_TOOL_HINTS):
        return "write"
    if any(k in low for k in _INSTALL_TOOL_HINTS):
        return "install_build"
    if any(k in low for k in _INSPECT_TOOL_HINTS):
        return "inspect"
    if any(r.op == "read" for r in resources) or any(k in low for k in _READ_TOOL_HINTS):
        return "read"
    return "other"


# ---------------------------------------------------------------------------
# General structural compressor (JSON, tabular/SQL/CSV, logs, Markdown, code)
# ---------------------------------------------------------------------------

_CODE_AND_DOC_EXTS = frozenset(
    {
        ".py", ".pyi", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp",
        ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java",
        ".scm", ".ss", ".rkt", ".lisp", ".cl", ".el", ".clj",
        ".fa", ".fasta", ".fna", ".faa", ".ffn",
        ".gb", ".gbk", ".genbank", ".md", ".markdown",
    }
)


def _format_bounded(header: str, items: list[str], max_chars: int) -> str:
    out_lines = [header]
    used = len(header)
    for item in items:
        if used + len(item) + 1 > max_chars - 32:
            remaining = len(items) - (len(out_lines) - 1)
            if remaining > 0:
                out_lines.append(f"... [+{remaining} more items]")
            break
        out_lines.append(item)
        used += len(item) + 1
    return "\n".join(out_lines)


def _detect_tabular_delimiter(lines: list[str]) -> str | None:
    """Detect whether non-empty lines form a consistent pipe/tab/comma table."""
    sample = [ln for ln in lines[:12] if ln.strip() and not ln.strip().startswith("...")]
    if len(sample) < 3:
        return None
    for delim in (" | ", "\t", ","):
        counts = [ln.count(delim) for ln in sample[:6]]
        if counts[0] >= 1 and min(counts[:3]) >= 1 and max(counts[:3]) - min(counts[:3]) <= 1:
            if delim == "," and counts[0] < 2:
                continue
            return delim
    return None


def _compress_tabular(body: str, resource: ResourceRef | None, max_chars: int) -> str:
    raw_lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
    if not raw_lines:
        return "[Tabular Summary (empty)]"
    header_row = raw_lines[0]
    data_rows = raw_lines[1:]
    label = f", {resource.uri}" if (resource and resource.uri) else ""
    title = f"[Tabular Summary ({len(data_rows)} rows{label})]"

    picked: list[str] = [f"Header: {header_row[:160]}"]
    if len(data_rows) <= 10:
        for i, row in enumerate(data_rows, 1):
            picked.append(f"R{i}: {row[:150]}")
    else:
        for i, row in enumerate(data_rows[:4], 1):
            picked.append(f"R{i}: {row[:150]}")
        sig_rows = [
            f"R{i}: {row[:150]}"
            for i, row in enumerate(data_rows[4:-3], 5)
            if any(k in row.upper() for k in _SIGNAL_LINE_KEYWORDS)
        ][:4]
        if sig_rows:
            picked.append("... [signal rows] ...")
            picked.extend(sig_rows)
        picked.append("... [tail rows] ...")
        start_tail = len(data_rows) - 2
        for offset, row in enumerate(data_rows[-3:]):
            picked.append(f"R{start_tail + offset}: {row[:150]}")
    return _format_bounded(title, picked, max_chars)


def _compress_log(body: str, resource: ResourceRef | None, max_chars: int) -> str:
    raw_lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
    total = len(raw_lines)
    label = f", {resource.uri}" if (resource and resource.uri) else ""
    title = f"[Log Summary ({total} lines{label})]"
    if total <= 12:
        picked = [f"L{i}: {ln[:150]}" for i, ln in enumerate(raw_lines, 1)]
    else:
        head = [f"L{i}: {ln[:150]}" for i, ln in enumerate(raw_lines[:4], 1)]
        sig = [
            f"L{i}: {ln[:150]}"
            for i, ln in enumerate(raw_lines[4:-4], 5)
            if any(k in ln.upper() for k in _SIGNAL_LINE_KEYWORDS)
        ][:8]
        tail = [
            f"L{total - 4 + idx + 1}: {ln[:150]}"
            for idx, ln in enumerate(raw_lines[-4:])
        ]
        picked = head + (["... [signal lines] ..."] + sig if sig else []) + ["... [tail] ..."] + tail
    return _format_bounded(title, picked, max_chars)


def _compress_json(body: str, resource: ResourceRef | None, max_chars: int) -> str | None:
    stripped = body.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        parsed = json.loads(stripped)
    except Exception:
        return None

    label = f", {resource.uri}" if (resource and resource.uri) else ""
    picked: list[str] = []
    if isinstance(parsed, dict):
        title = f"[JSON Summary (object, {len(parsed)} keys{label})]"
        for k, v in list(parsed.items())[:35]:
            if isinstance(v, dict):
                desc = f"dict({len(v)} keys: {list(v.keys())[:6]})"
            elif isinstance(v, list):
                sample_keys = f", item[0] keys={list(v[0].keys())[:6]}" if (v and isinstance(v[0], dict)) else ""
                desc = f"list({len(v)} items{sample_keys})"
            else:
                desc = repr(v)[:70]
            picked.append(f"  {k!r}: {desc}")
    elif isinstance(parsed, list):
        title = f"[JSON Summary (array, {len(parsed)} items{label})]"
        if parsed and isinstance(parsed[0], dict):
            picked.append(f"  item[0] keys: {list(parsed[0].keys())[:15]}")
            for idx, item in enumerate(parsed[:4]):
                if isinstance(item, dict):
                    preview = ", ".join(f"{k}={repr(v)[:30]}" for k, v in list(item.items())[:5])
                    picked.append(f"  [{idx}]: {{{preview}}}")
            if len(parsed) > 5 and isinstance(parsed[-1], dict):
                preview = ", ".join(f"{k}={repr(v)[:30]}" for k, v in list(parsed[-1].items())[:5])
                picked.append(f"  [{len(parsed) - 1}]: {{{preview}}}")
        else:
            for idx, item in enumerate(parsed[:6]):
                picked.append(f"  [{idx}]: {repr(item)[:100]}")
            if len(parsed) > 6:
                picked.append(f"  [{len(parsed) - 1}]: {repr(parsed[-1])[:100]}")
    else:
        title = f"[JSON Summary (scalar{label})]"
        picked.append(repr(parsed)[:200])
    return _format_bounded(title, picked, max_chars)


# ---------------------------------------------------------------------------
# Concrete StepAdapters
# ---------------------------------------------------------------------------


class GenericToolAdapter(StepAdapter):
    """Domain-agnostic adapter for structured tool calls, HTTP/API URLs, SQL/logs, and generic errors."""

    name = "generic_tool"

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
        obs = observation or ""
        exit_code = parse_exit_code(obs)
        resources: list[ResourceRef] = []
        seen_res: set[tuple[str, str, str, str]] = set()

        def _add_res(ref: ResourceRef) -> None:
            key = (ref.kind, ref.uri, ref.slice_key, ref.op)
            if key not in seen_res:
                seen_res.add(key)
                resources.append(ref)

        tool_parsed = _parse_tool_call(action)
        tool_name = ""
        if tool_parsed is not None:
            tool_name, args, raw_inner = tool_parsed
            tlow = tool_name.lower()
            default_op = "write" if any(k in tlow for k in _WRITE_TOOL_HINTS) else "read"
            meta["tool_name"] = tool_name

            if args:
                # 1. File arguments
                for fkey in ("path", "file", "file_path", "filepath", "target_path"):
                    if fkey in args and isinstance(args[fkey], str) and args[fkey].strip():
                        p = _normalize_path(args[fkey]) or args[fkey].strip()
                        skey = "full" if default_op == "write" else _compute_line_slice(args)
                        _add_res(ResourceRef(kind="file", uri=p, slice_key=skey, op=default_op))

                # 2. URL / endpoint arguments
                for ukey in ("url", "endpoint", "uri", "href", "link"):
                    if ukey in args and isinstance(args[ukey], str) and args[ukey].strip():
                        parsed_url = canonicalize_url(args[ukey])
                        if parsed_url:
                            _add_res(ResourceRef(kind="url", uri=parsed_url[0], slice_key=parsed_url[1], op=default_op))
                        else:
                            _add_res(ResourceRef(kind="url", uri=args[ukey].strip()[:160], slice_key="full", op=default_op))

                # 3. Log arguments (log_name, log, log_file, or filename on *log* tools)
                log_val = None
                for lkey in ("log_name", "log", "log_file"):
                    if lkey in args and isinstance(args[lkey], str) and args[lkey].strip():
                        log_val = args[lkey].strip()
                        break
                if log_val is None and "log" in tlow:
                    for lkey in ("filename", "name", "target"):
                        if lkey in args and isinstance(args[lkey], str) and args[lkey].strip():
                            log_val = args[lkey].strip()
                            break
                if log_val is not None:
                    pat = args.get("pattern") or args.get("grep")
                    if pat is not None and str(pat).strip():
                        pat_s = re.sub(r"\s+", " ", str(pat).strip())[:24]
                        skey = f"search:{pat_s}"
                    else:
                        skey = _compute_line_slice(args)
                    _add_res(ResourceRef(kind="log", uri=log_val, slice_key=skey, op=default_op))

                # 4. SQL / query arguments
                for qkey in ("sql", "query"):
                    val = args.get(qkey)
                    if isinstance(val, str) and val.strip():
                        is_sql_like = (
                            any(k in tlow for k in ("sql", "db", "query", "select"))
                            or bool(re.match(r"^\s*(?:SELECT|WITH|PRAGMA|INSERT|UPDATE|DELETE|CREATE|ALTER)\b", val, re.IGNORECASE))
                        )
                        if is_sql_like:
                            for ref in _extract_sql_resources(val, tool_name=tool_name):
                                _add_res(ref)
                        elif log_val is None:
                            qhash = hashlib.sha1(val.strip().lower().encode("utf-8")).hexdigest()[:8]
                            _add_res(ResourceRef(kind="query", uri=tool_name, slice_key=f"query:{qhash}", op=default_op))

                # 5. Artifact / entity identifiers
                for akey in ("id", "artifact_id", "repo", "repository", "ticket", "issue", "dataset", "model", "artifact"):
                    val = args.get(akey)
                    if val is not None and str(val).strip():
                        _add_res(ResourceRef(kind="artifact", uri=f"{akey}:{str(val).strip()[:100]}", slice_key="full", op=default_op))
                        break

                # 6. Schema / artifact listing tools with empty args
                if not resources and tlow in ("list_artifacts", "list_tables", "list_files", "get_schema", "describe_schema"):
                    _add_res(ResourceRef(kind="artifact", uri=tool_name, slice_key="full", op="read"))
            else:
                # Non-JSON plain argument form: e.g. run_sql(SELECT * FROM invoices), read_log(db.log)
                if raw_inner:
                    if "sql" in tlow:
                        for ref in _extract_sql_resources(raw_inner, tool_name=tool_name):
                            _add_res(ref)
                    elif "log" in tlow or raw_inner.strip("'\"").endswith(".log"):
                        _add_res(ResourceRef(kind="log", uri=raw_inner.strip("'\""), slice_key="full", op=default_op))
                    elif raw_inner.strip("'\"").startswith(("http://", "https://")):
                        parsed_url = canonicalize_url(raw_inner.strip("'\""))
                        if parsed_url:
                            _add_res(ResourceRef(kind="url", uri=parsed_url[0], slice_key=parsed_url[1], op=default_op))
                    elif "file" in tlow:
                        p = _normalize_path(raw_inner.strip("'\"")) or raw_inner.strip("'\"")
                        _add_res(ResourceRef(kind="file", uri=p, slice_key="full", op=default_op))

            if not resources and tlow in ("list_artifacts", "list_tables", "list_files", "get_schema", "describe_schema"):
                _add_res(ResourceRef(kind="artifact", uri=tool_name, slice_key="full", op="read"))

        # Always scan action text for HTTP(S) URLs (handles curl, wget, requests.get, urllib, git clone, etc.)
        for url_ref in extract_url_resources(action):
            _add_res(url_ref)

        # Detect hazards and error status
        hazards = detect_generic_hazards(obs)
        is_error = (
            (exit_code is not None and exit_code != 0)
            or bool(hazards)
            or bool(_HARD_TOOL_ERROR_RE.search(obs))
        )
        if score is not None and score.invalidates_prior >= 0.58:
            meta["jev_invalidation"] = True
            inv_tag = f"Prior assumption invalidated (Jev p={score.invalidates_prior:.2f})"
            if not any(h.lower().startswith("prior assumption invalidated") for h in hazards):
                hazards.append(inv_tag)

        # Classify event_kind
        if tool_name:
            event_kind = _classify_tool_event_kind(tool_name, resources)
        elif any(r.op == "write" for r in resources):
            event_kind = "write"
        elif any(r.op == "read" for r in resources):
            event_kind = "read"
        else:
            event_kind = "other"

        read_files: list[str] = []
        edited_files: list[str] = []
        read_slices: list[tuple[str, str]] = []
        for r in resources:
            if r.kind == "file":
                if r.op == "write":
                    if r.uri not in edited_files:
                        edited_files.append(r.uri)
                else:
                    if r.uri not in read_files:
                        read_files.append(r.uri)
                    if (r.uri, r.slice_key) not in read_slices:
                        read_slices.append((r.uri, r.slice_key))
        if read_slices and "read_slices" not in meta:
            meta["read_slices"] = read_slices

        reasoning = str(meta.get("reasoning", "") or "")
        if not reasoning and actor == "agent" and action == "thought":
            reasoning = obs[:300]

        return StepEvent(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=obs,
            exit_code=exit_code,
            is_error=is_error,
            event_kind=event_kind,
            resources=resources,
            read_files=read_files,
            edited_files=edited_files,
            hazards=hazards,
            reasoning=reasoning,
            score=score,
            metadata=meta,
        )

    def compress_decayed(
        self,
        text: str,
        resource: ResourceRef | None = None,
        max_chars: int = 1200,
    ) -> str | None:
        body = _strip_obs_wrapper(text or "")
        if not body.strip():
            return "[Outline (empty)]"

        file_hint = resource.uri if (resource is not None and resource.kind == "file") else ""
        ext = Path(file_hint).suffix.lower() if file_hint else ""

        # 1. Code, bio, markdown, and .json files keep exact structural outlines
        if file_hint and (ext in _CODE_AND_DOC_EXTS or ext == ".json"):
            return extract_structural_outline(text, file_hint=file_hint, max_chars=max_chars)

        # 2. JSON responses (URLs, API calls, tool JSON blobs)
        if body.lstrip().startswith(("{", "[")):
            js = _compress_json(body, resource, max_chars)
            if js is not None:
                return js

        # 3. Tabular / CSV / SQL query results
        lines = body.splitlines()
        if (resource is not None and resource.kind in ("table", "query")) or ext in (".csv", ".tsv"):
            return _compress_tabular(body, resource, max_chars)
        if _detect_tabular_delimiter(lines) is not None:
            return _compress_tabular(body, resource, max_chars)

        # 4. Log excerpts
        if resource is not None and resource.kind == "log":
            return _compress_log(body, resource, max_chars)

        # 5. Markdown / code / generic head + signal + tail
        hint = file_hint or (resource.uri if resource is not None else "")
        return extract_structural_outline(text, file_hint=hint, max_chars=max_chars)

    def clears_hazard(self, hazard_key: str, event: StepEvent) -> bool:
        if event.is_error or (event.exit_code is not None and event.exit_code != 0):
            return False
        hlow = (hazard_key or "").lower()
        res_kinds = {r.kind for r in event.resources}

        if hlow.startswith("sql error"):
            return bool(res_kinds & {"table", "query"})
        if hlow.startswith(("log error", "search error")):
            return "log" in res_kinds
        if hlow.startswith("http ") or hlow in ("http error", "connection refused", "temporary failure in name resolution"):
            return "url" in res_kinds
        if hlow.startswith("prior assumption invalidated"):
            return event.event_kind in ("verify", "write", "read", "inspect")
        if hlow == "tool call error":
            return True
        if hazard_key in ("SyntaxError", "AssertionError", "Traceback", "Traceback (most recent call last)"):
            return event.event_kind == "verify"
        return False


class ShellStepAdapter(StepAdapter):
    """Terminal/shell domain adapter wrapping ``parser.py`` file-slice extraction and shell hazard recovery."""

    name = "shell"

    def parse(
        self,
        step_id: int,
        actor: str,
        action: str,
        observation: str,
        metadata: dict[str, Any] | None = None,
        score: StepScore | None = None,
    ) -> StepEvent:
        return analyze_step(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            metadata=metadata,
            score=score,
        )

    def compress_decayed(
        self,
        text: str,
        resource: ResourceRef | None = None,
        max_chars: int = 1200,
    ) -> str | None:
        file_hint = resource.uri if resource is not None else ""
        return extract_structural_outline(text, file_hint=file_hint, max_chars=max_chars)

    def clears_hazard(self, hazard_key: str, event: StepEvent) -> bool:
        if event.exit_code != 0 or event.is_error:
            return False

        act_low = (event.action or "").lower()
        obs_low = (event.observation or "").lower()
        hlow = (hazard_key or "").lower()

        if hlow in ("dpkg was interrupted", "e: dpkg"):
            return (
                ("dpkg --configure" in act_low or "apt-get -f install" in act_low or "apt --fix-broken" in act_low)
                and "dpkg was interrupted" not in obs_low
            )
        if hazard_key == "ModuleNotFoundError":
            return any(
                tok in act_low
                for tok in (
                    "pip install",
                    "pip3 install",
                    "uv pip install",
                    "uv add",
                    "apt install",
                    "apt-get install",
                    "conda install",
                )
            )
        if hlow == "permission denied":
            return any(tok in act_low for tok in ("chmod ", "chown ", "sudo "))
        if hlow == "command not found":
            return any(
                tok in act_low
                for tok in ("apt install", "apt-get install", "pip install", "npm install", "cargo install", "brew install")
            )
        if hazard_key in ("SyntaxError", "AssertionError", "Traceback", "Traceback (most recent call last)"):
            return event.event_kind == "verify" or event.command_kind == "test_verify"
        if hlow == "no space left on device":
            return any(tok in act_low for tok in ("rm ", "apt clean", "apt-get clean", "prune"))
        if hlow == "connection refused":
            return any(tok in act_low for tok in ("systemctl ", "service ", "curl ", "nc ", "wget "))
        return False


_SHELL_ACTORS = frozenset({"bash", "shell", "sh", "terminal", "exec"})
_SHELL_CMD_HINT_RE = re.compile(
    r"(?:^\s*(?:cat|sed|head|tail|nl|awk|grep|rg|ls|find|cd|mkdir|rm|cp|mv|chmod|chown|python3?|pytest|pip3?|apt|apt-get|dpkg|curl|wget|git|make|gcc|cargo|npm|bash|sh)\b|[|;&>])",
    re.IGNORECASE,
)


class CompositeStepAdapter(StepAdapter):
    """Default domain-agnostic adapter combining ``ShellStepAdapter`` and ``GenericToolAdapter``."""

    name = "composite"

    def __init__(
        self,
        shell_adapter: ShellStepAdapter | None = None,
        generic_adapter: GenericToolAdapter | None = None,
    ) -> None:
        self.shell = shell_adapter or ShellStepAdapter()
        self.generic = generic_adapter or GenericToolAdapter()

    def _is_shell_step(self, actor: str, action: str) -> bool:
        if (actor or "").lower() in _SHELL_ACTORS:
            return True
        if (actor or "").lower() in ("tool", "python_repl", "drill_down", "agent"):
            return False
        act = _strip_thought_prefix(action or "").strip()
        if not act or _TOOL_CALL_RE.match(act):
            return False
        return bool(_SHELL_CMD_HINT_RE.search(act))

    def parse(
        self,
        step_id: int,
        actor: str,
        action: str,
        observation: str,
        metadata: dict[str, Any] | None = None,
        score: StepScore | None = None,
    ) -> StepEvent:
        gen_ev = self.generic.parse(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            metadata=metadata,
            score=score,
        )
        if not self._is_shell_step(actor, action):
            return gen_ev

        sh_ev = self.shell.parse(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            metadata=metadata,
            score=score,
        )

        # Merge resources (shell file refs first, then generic URLs / non-duplicate refs)
        merged_res: list[ResourceRef] = []
        seen_res: set[tuple[str, str, str, str]] = set()
        for ref in (*sh_ev.resources, *gen_ev.resources):
            key = (ref.kind, ref.uri, ref.slice_key, ref.op)
            if key not in seen_res:
                seen_res.add(key)
                merged_res.append(ref)

        # Merge hazards preserving order, deduplicated case-insensitively
        merged_hazards: list[str] = []
        seen_h: set[str] = set()
        for h in (*sh_ev.hazards, *gen_ev.hazards):
            hl = h.lower()
            if hl not in seen_h:
                seen_h.add(hl)
                merged_hazards.append(h)

        # Merge metadata (preserve read_slices from shell + generic annotations)
        merged_meta = dict(gen_ev.metadata)
        merged_meta.update(sh_ev.metadata)

        # Prefer shell classification unless shell fell through to "other"
        if sh_ev.command_kind != "other":
            command_kind = sh_ev.command_kind
            event_kind = sh_ev.event_kind
        else:
            command_kind = gen_ev.command_kind
            event_kind = gen_ev.event_kind

        return StepEvent(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            exit_code=sh_ev.exit_code if sh_ev.exit_code is not None else gen_ev.exit_code,
            is_error=sh_ev.is_error or gen_ev.is_error,
            command_kind=command_kind,
            event_kind=event_kind,
            resources=merged_res,
            read_files=list(sh_ev.read_files),
            edited_files=list(sh_ev.edited_files),
            hazards=merged_hazards,
            reasoning=sh_ev.reasoning or gen_ev.reasoning,
            score=score,
            metadata=merged_meta,
        )

    def compress_decayed(
        self,
        text: str,
        resource: ResourceRef | None = None,
        max_chars: int = 1200,
    ) -> str | None:
        return self.generic.compress_decayed(text, resource=resource, max_chars=max_chars)

    def clears_hazard(self, hazard_key: str, event: StepEvent) -> bool:
        return self.shell.clears_hazard(hazard_key, event) or self.generic.clears_hazard(hazard_key, event)

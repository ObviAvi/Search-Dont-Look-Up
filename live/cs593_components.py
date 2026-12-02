"""Part C live components for CodeScout's harness, switched by the env var CS593_COMPONENT (unset = baseline).

Imported by the patched run_infer.py (see live/modal_app.py). Each one patches a tool executor at class level,
so the tool names, schemas and prompts the model sees are unchanged.

  retry     localization_finish: if our AST checker (src/checker.py) can't resolve a submitted location in the
            episode's checkout, return one round of feedback instead of finishing; the model may resubmit once.
            Locations the checker can fix by an unambiguous rewrite are not flagged (the offline checker does that).
  annotate  terminal: search hit lines (`path.py:LN:` / `path.py-LN-`, rg heading mode, single-file `grep -n`)
            get the enclosing entity appended, e.g. `  [in QuerySet.filter]`.
  outline   terminal: a read (cat/sed/head/tail/nl/awk) of one .py file that prints more than 300 lines is
            replaced by that file's outline (classes and functions with line ranges) and a note to read ranges.
  recall    system prompt: live/prompts/system_prompt_recall.j2 (asks for every location instead of "prioritize
            precision"); selected in live/modal_app.py.
"""

import ast
import os
import re
from functools import lru_cache
from pathlib import Path

MODE = os.environ.get("CS593_COMPONENT", "").strip()
OUTLINE_MIN_LINES = 300
SEARCH = re.compile(r"\b(rg|grep|ag|ack)\b")
READ = re.compile(r"\b(cat|sed|head|tail|nl|awk)\b")
PY = re.compile(r"[\w./-]+\.py\b")
HIT = re.compile(r"^(?:\./)?(?P<path>[\w./-]+\.py)(?P<sep>[:-])(?P<ln>\d+)(?P=sep)")
HEADING = re.compile(r"^(?:\./)?(?P<path>[\w./-]+\.py)$")
NUM = re.compile(r"^(?P<ln>\d+)[:-]")


# ---------------------------------------------------------------- file structure


@lru_cache(maxsize=256)
def _entities(path: str, mtime: float) -> tuple:
    """(start, end, label, depth) for top-level functions, top-level classes and their methods."""
    try:
        mod = ast.parse(Path(path).read_text(errors="replace"))
    except (SyntaxError, ValueError, OSError):
        return ()
    out = []
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in mod.body:
        if isinstance(node, funcs):
            out.append((node.lineno, node.end_lineno, node.name, 0, "def"))
        elif isinstance(node, ast.ClassDef):
            out.append((node.lineno, node.end_lineno, node.name, 0, "class"))
            for item in node.body:
                if isinstance(item, funcs):
                    out.append((item.lineno, item.end_lineno, f"{node.name}.{item.name}", 1, "def"))
    return tuple(out)


def entities(root: str, rel: str) -> tuple:
    p = Path(root) / rel.removeprefix("./")
    try:
        return _entities(str(p), p.stat().st_mtime)
    except OSError:
        return ()


def enclosing(ents: tuple, ln: int) -> str | None:
    best = None
    for start, end, label, depth, kind in ents:
        if start <= ln <= end and (best is None or depth > best[0]):
            best = (depth, label if kind == "def" else f"class {label}")
    return best[1] if best else None


# ---------------------------------------------------------------- terminal transforms


def annotate(cmd: str, text: str, root: str) -> str:
    if not SEARCH.search(cmd):
        return text
    paths = {p.removeprefix("./") for p in PY.findall(cmd)}
    single = next(iter(paths)) if len(paths) == 1 else None
    out, heading, changed = [], None, False
    for line in text.split("\n"):
        path = ln = None
        if m := HIT.match(line):
            path, ln = m["path"], int(m["ln"])
        elif m := HEADING.match(line):
            heading = m["path"]
        elif not line.strip():
            heading = None
        elif (cur := heading or single) and (m := NUM.match(line)):
            path, ln = cur, int(m["ln"])
        if path and (label := enclosing(entities(root, path), ln)):
            line = f"{line}  [in {label}]"
            changed = True
        out.append(line)
    return "\n".join(out) if changed else text


def outline(cmd: str, text: str, root: str) -> str:
    if SEARCH.search(cmd) or not READ.search(cmd):
        return text
    paths = {p.removeprefix("./") for p in PY.findall(cmd)}
    if len(paths) != 1 or text.count("\n") < OUTLINE_MIN_LINES:
        return text
    rel = next(iter(paths))
    ents = entities(root, rel)
    if not ents:
        return text
    try:
        total = sum(1 for _ in open(Path(root) / rel, errors="replace"))
    except OSError:
        return text
    lines = [f"[The output was {text.count(chr(10))} lines, so the outline of {rel} ({total} lines) is shown instead. "
             f"Read specific ranges with `sed -n 'START,ENDp' {rel}`.]"]
    for start, end, label, depth, kind in ents:
        name = label.rsplit(".", 1)[-1]
        lines.append(f"{start}-{end}: {'    ' * depth}{kind} {name}")
    return "\n".join(lines)


def _install_terminal(transform):
    from openhands.sdk.llm import TextContent
    from openhands.tools.terminal.impl import TerminalExecutor

    orig = TerminalExecutor.__call__

    def __call__(self, action, conversation=None):
        obs = orig(self, action, conversation)
        try:
            root = str(conversation.state.workspace.working_dir)
            new = transform(action.command or "", obs.text, root)
            if new != obs.text:
                obs = obs.model_copy(update={"content": [TextContent(text=new)]})
        except Exception:
            pass
        return obs

    TerminalExecutor.__call__ = __call__


# ---------------------------------------------------------------- localization_finish retry


def problems(locs: list[dict], root: str) -> list[str]:
    """Human-readable problems for locations the checker can't resolve. Gold-free: repo at HEAD only."""
    import src.checker as ck

    ck.REPOS = Path(root).parent
    name = Path(root).name
    out = []
    for loc in locs:
        _, _, actions = ck.check_location(loc, name, "HEAD")
        f, c, fn = loc.get("file") or "", loc.get("class_name") or "", loc.get("function_name") or ""
        shown = f"{f}:{c + '.' if c else ''}{fn}".rstrip(":")
        if "path_invalid" in actions:
            out.append(f"- {shown}: the file `{f}` does not exist in the repository.")
        elif "func_ambiguous" in actions:
            idx = ck.file_index(name, "HEAD", ck.resolve_path(f, ck.tree(name, "HEAD"))[0])
            fn_bare = fn.rsplit(".", 1)[-1]
            opts = ", ".join(sorted(idx.by_name[fn_bare]))
            out.append(f"- {shown}: `{fn_bare}` matches several definitions in that file ({opts}); give the class.")
        elif "func_invalid" in actions:
            out.append(f"- {shown}: no function or method `{fn}` is defined in that file"
                       f"{' (class `' + c + '`)' if c else ''}.")
        elif "class_invalid" in actions:
            out.append(f"- {shown}: no class `{c}` is defined in that file.")
    return out


def _install_retry():
    from benchmarks.agentic_code_search.localization_finish import (
        LocalizationFinishExecutor, LocalizationFinishObservation, locations_to_dict_list)

    orig = LocalizationFinishExecutor.__call__

    def __call__(self, action, conversation=None):
        if not getattr(self, "_cs593_retried", False):
            try:
                root = str(conversation.state.workspace.working_dir)
                bad = problems(locations_to_dict_list(action.locations), root)
            except Exception:
                bad = []
            if bad:
                self._cs593_retried = True
                return LocalizationFinishObservation.from_text(text=(
                    "Some submitted locations do not match the repository:\n" + "\n".join(bad) +
                    "\nIf a function or class is new (the fix would add it), submit the file (and class) only. "
                    "Fix or remove these entries and call localization_finish again with the complete list of "
                    "locations. This is your only chance to resubmit."))
        return orig(self, action, conversation)

    LocalizationFinishExecutor.__call__ = __call__


# Components combine with "+", e.g. "annotate+recall". "recall" is a system-prompt swap handled in
# live/modal_app.py (live/prompts/system_prompt_recall.j2), so it needs no patch here.
MODES = {m for m in MODE.split("+") if m}
if unknown := MODES - {"retry", "annotate", "outline", "recall"}:
    raise ValueError(f"unknown CS593_COMPONENT={MODE!r}: {unknown}")
if {"annotate", "outline"} <= MODES:
    raise ValueError("annotate and outline both rewrite terminal output; pick one")
if "retry" in MODES:
    _install_retry()
if "annotate" in MODES:
    _install_terminal(annotate)
if "outline" in MODES:
    _install_terminal(outline)

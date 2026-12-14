"""Management statements: CREATE, EDIT, MOVE, COPY, MERGE, DELETE, CHECK,
GC, PATH and REPORT, in English or Arabic, translated into the program's
own commands (see the command do).

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import re
import shlex

from .core import (
    FlowError,
)
from .providers import (
    BACKENDS,
)

# The words of management statements. They are a vocabulary of their own:
# none of them is reserved in the path language, so common Arabic words
# such as في and من stay free there.
OPS = {
    "CREATE": "CREATE", "أنشئ": "CREATE", "انشئ": "CREATE",
    "EDIT": "EDIT", "عدّل": "EDIT", "عدل": "EDIT",
    "MOVE": "MOVE", "انقل": "MOVE",
    "COPY": "COPY", "انسخ": "COPY",
    "MERGE": "MERGE", "ادمج": "MERGE",
    "DELETE": "DELETE", "احذف": "DELETE",
    "CHECK": "CHECK", "افحص": "CHECK",
    "GC": "GC", "نظّف": "GC", "نظف": "GC",
    "PATH": "PATH", "مسار": "PATH",
    "REPORT": "REPORT", "تقرير": "REPORT",
    "PAUSE": "PAUSE", "علّق": "PAUSE", "علق": "PAUSE",
    "RESUME": "RESUME", "استأنف": "RESUME", "استانف": "RESUME",
    "CANCEL": "CANCEL", "ألغ": "CANCEL", "ألغِ": "CANCEL", "الغ": "CANCEL",
    "STOP": "STOP", "أوقف": "STOP", "اوقف": "STOP",
    "SKIP": "SKIP", "تجاوز": "SKIP",
    "ROLLBACK": "ROLLBACK", "ارجع": "ROLLBACK", "استرجع": "ROLLBACK",
    "RESTART": "RESTART", "أعد": "RESTART", "اعد": "RESTART",
    "STATUS": "STATUS", "حالة": "STATUS",
}
# what a control statement acts on
TARGETS = {
    "RUN": "run", "تشغيل": "run", "SCHEDULE": "schedule", "جدول": "schedule",
    "JOB": "job", "مهمة": "job", "SERVER": "server", "خادم": "server",
    "FILE": "file", "ملف": "file", "RELEASE": "release", "إصدار": "release",
    "اصدار": "release", "PLAN": "plan", "خطة": "plan",
}
CONTROL_WORDS = {"IN": "IN", "في": "IN", "WITH": "WITH", "مع": "WITH",
                 "FROM": "FROM", "من": "FROM", "TO": "TO", "إلى": "TO",
                 "الى": "TO", "INPUT": "INPUT", "مدخل": "INPUT"}
REPORT_KINDS = {
    "PROJECT": "project", "مشروع": "project", "المشروع": "project",
    "ROUTES": "flow", "FLOW": "flow", "OUTPUTS": "flow",
    "مسارات": "flow", "المسارات": "flow", "تدفق": "flow",
    "DEPENDENCIES": "deps", "DEPS": "deps", "اعتماديات": "deps",
    "الاعتماديات": "deps",
    "BUILD": "build", "بناء": "build", "البناء": "build",
    "HARDWARE": "hardware", "عتاد": "hardware", "العتاد": "hardware",
    "AI": "ai", "ذكاء": "ai", "النماذج": "ai",
    "ERRORS": "errors", "أخطاء": "errors", "اخطاء": "errors",
    "الأخطاء": "errors", "الاخطاء": "errors",
    "HISTORY": "history", "سجل": "history", "السجل": "history",
    "FULL": "full", "شامل": "full",
    "COMPARE": "compare", "قارن": "compare", "مقارنة": "compare",
}
REPORT_WORDS = {
    "FOR": "FOR", "عن": "FOR", "FROM": "FROM", "من": "FROM",
    "FORMAT": "FORMAT", "بصيغة": "FORMAT", "صيغة": "FORMAT",
    "TO": "TO", "إلى": "TO", "الى": "TO",
}
LAST_RUN = {"last", "last_run", "latest", "آخر", "اخر", "الأخير", "الاخير"}
PLACES = {
    "UNDER": "UNDER", "تحت": "UNDER", "INTO": "INTO", "في": "INTO",
    "FROM": "FROM", "من": "FROM", "SIDE": "SIDE", "جانب": "SIDE",
    "USING": "USING", "بواسطة": "USING",
}
SIDE_WORDS = {
    "HUMAN": "human", "بشري": "human",
    "MACHINE": "instructions", "آلي": "instructions", "الي": "instructions",
    "INSTRUCTIONS": "instructions", "تعليمات": "instructions",
    "CODE": "code", "كود": "code",
    "READING": "reading", "قرائي": "reading",
    "EXAMPLES": "examples", "أمثلة": "examples", "امثلة": "examples",
}
SEPARATORS = ("/", ";", "؛")
DESTRUCTIVE = {"DELETE", "GC", "MERGE", "CANCEL", "ROLLBACK"}


class ScriptError(Exception):
    pass


def _word(table, tok):
    return table.get(tok.replace("ـ", "").upper())


def split_script(text):
    """Statements: one per line, or separated by '/', ';' or '؛' (outside
    quotes); a line starting with '#' is a comment. A ',' stays inside a statement: in PATH it separates the
    path's own statements."""
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        lex = shlex.shlex(line, posix=True, punctuation_chars=";؛")
        lex.whitespace_split = True
        lex.commenters = ""
        try:
            toks = list(lex)
        except ValueError as e:
            raise ScriptError("unreadable line (%s): %s" % (e, line))
        cur = []
        for t in toks:
            if t in SEPARATORS:
                if cur:
                    out.append(cur)
                cur = []
            else:
                cur.append(t)
        if cur:
            out.append(cur)
    return out


def translate(tokens, backend="dry", yes=False, providers=()):
    """One management statement as the argument list of a command, and
    whether it removes or overwrites something."""
    if not tokens:
        raise ScriptError("empty statement")
    text = " ".join(tokens)
    op = _word(OPS, tokens[0])
    if op is None:
        raise ScriptError(
            "a statement starts with CREATE, EDIT, MOVE, COPY, MERGE, "
            "DELETE, CHECK, GC or PATH (or their Arabic words); for a "
            "connection between files write: PATH name A TO B. Not "
            "understood: " + text)
    rest = tokens[1:]

    def need(n, what):
        if len(rest) < n:
            raise ScriptError("%s needs %s: %s" % (op, what, text))

    def place(i, allowed):
        if i >= len(rest) or _word(PLACES, rest[i]) not in allowed:
            raise ScriptError("%s expects %s after %s: %s" % (
                op, " or ".join(allowed), rest[i - 1], text))
        if i + 1 >= len(rest):
            raise ScriptError("%s needs a file after %s: %s" % (
                op, rest[i], text))
        return rest[i + 1]

    if op == "CREATE":
        need(1, "a title")
        title, parent, template, i = rest[0], None, None, 1
        while i < len(rest):
            w = _word(PLACES, rest[i])
            if w in ("UNDER", "INTO") and i + 1 < len(rest) and not parent:
                parent = rest[i + 1]
            elif w == "FROM" and i + 1 < len(rest) and not template:
                template = rest[i + 1]
            else:
                raise ScriptError("CREATE \"title\" [UNDER file] [FROM "
                                  "template]: " + text)
            i += 2
        if template:
            argv = ["scaffold", template, "--title", title]
        else:
            argv = ["new", title]
        return argv + (["--parent", parent] if parent else []), False
    if op == "EDIT":
        need(1, "a file")
        ref, side, model, i = rest[0], None, None, 1
        back = backend
        while i < len(rest) and _word(PLACES, rest[i]) in ("SIDE", "USING"):
            if i + 1 >= len(rest):
                raise ScriptError("%s needs a word after it: %s" % (
                    rest[i], text))
            if _word(PLACES, rest[i]) == "SIDE":
                side = _word(SIDE_WORDS, rest[i + 1])
                if side is None:
                    raise ScriptError("the side is HUMAN, MACHINE, CODE, "
                                      "READING or EXAMPLES: " + text)
            else:
                if rest[i + 1].lower() in BACKENDS:
                    back = rest[i + 1].lower()
                elif rest[i + 1] in providers:
                    back = rest[i + 1]
                else:
                    model = rest[i + 1]
            i += 2
        ask = " ".join(rest[i:]).strip()
        if not side:
            raise ScriptError("EDIT needs SIDE (HUMAN, MACHINE, CODE, "
                              "READING or EXAMPLES): " + text)
        if not ask:
            raise ScriptError("EDIT needs what to ask the model, after the "
                              "side: " + text)
        argv = ["edit", ref, "--side", side, "--ask", ask, "--backend",
                back] + (["--model", model] if model else [])
        return argv + (["--yes"] if yes else ["--stage"]), False
    if op in ("MOVE", "COPY"):
        need(3, "a file, UNDER and a file")
        if len(rest) != 3:
            raise ScriptError("%s file UNDER file: %s" % (op, text))
        dest = place(1, ("UNDER", "INTO"))
        return [op.lower(), rest[0], "--to", dest], False
    if op == "MERGE":
        if len(rest) != 3:
            raise ScriptError("MERGE b INTO a (b's human and reading sides "
                              "go to a, and b is removed): " + text)
        a = place(1, ("INTO",))
        return ["merge", a, rest[0]], True
    if op == "DELETE":
        if len(rest) != 1:
            raise ScriptError("DELETE takes one file: " + text)
        return ["rm", rest[0]] + (["--yes"] if yes else []), True
    if op == "CHECK":
        if len(rest) > 1:
            raise ScriptError("CHECK [file]: " + text)
        return ["check"] + (["--branch", rest[0]] if rest else []), False
    if op == "GC":
        if rest:
            raise ScriptError("GC takes nothing: " + text)
        return ["gc"] + (["--yes"] if yes else []), True
    if op == "REPORT":
        return _report_argv(rest, text), False
    if op in ("PAUSE", "RESUME", "CANCEL", "STOP", "SKIP", "ROLLBACK",
              "RESTART", "STATUS"):
        return _control_argv(op, rest, text, yes), op in DESTRUCTIVE
    # PATH
    need(2, "a name and its statements")
    name = rest[0]
    if not re.fullmatch(r"[\w\-]+", name):
        raise ScriptError("PATH needs a name first (letters, digits, '_', "
                          "'-'): " + text)
    return ["path", name] + rest[1:], False


def _report_argv(rest, text):
    """REPORT KIND [FOR path] [FROM run] [FORMAT f] [TO file];
    REPORT COMPARE run run [FORMAT f] [TO file]."""
    if not rest:
        raise ScriptError("REPORT needs what to report: PROJECT, ROUTES, "
                          "DEPENDENCIES, BUILD, HARDWARE, AI, ERRORS, "
                          "HISTORY, FULL or COMPARE: " + text)
    kind = _word(REPORT_KINDS, rest[0])
    if kind is None:
        raise ScriptError("unknown report '%s': " % rest[0] + text)
    argv, i = ["report", kind], 1
    if kind == "compare":
        if len(rest) < 3:
            raise ScriptError("REPORT COMPARE run run: " + text)
        argv += [_run_ref(rest[1]), _run_ref(rest[2])]
        i = 3
    while i < len(rest):
        w = _word(REPORT_WORDS, rest[i])
        if w is None or i + 1 >= len(rest):
            raise ScriptError("REPORT KIND [FOR path] [FROM run] [FORMAT "
                              "md|json|csv|html] [TO file]: " + text)
        v = rest[i + 1]
        if w == "FOR":
            if v.casefold() not in ("project", "المشروع", "مشروع"):
                argv += ["--path", v]
        elif w == "FROM":
            argv += ["--run", _run_ref(v)]
        elif w == "FORMAT":
            f = v.lower()
            if f == "pdf":
                raise ScriptError("PDF is not written here: FORMAT HTML, "
                                  "then print it to PDF from a browser: "
                                  + text)
            if f not in ("md", "markdown", "json", "csv", "html"):
                raise ScriptError("FORMAT is md, json, csv or html: " + text)
            argv += ["--format", "md" if f == "markdown" else f]
        else:
            argv += ["-o", v]
        i += 2
    return argv


def _control_argv(op, rest, text, yes):
    """PAUSE/RESUME [RUN|SCHEDULE] x; CANCEL [RUN|JOB|SCHEDULE] x;
    STOP [RUN|SERVER] x; SKIP step IN run [WITH "output"];
    ROLLBACK FILE ref [TO version] | RELEASE name | PLAN name;
    RESTART path FROM step [INPUT FROM run]; STATUS."""
    if op == "STATUS":
        if rest:
            raise ScriptError("STATUS takes nothing: " + text)
        return ["ps"]
    if op == "SKIP":
        if len(rest) not in (3, 5) or _word(CONTROL_WORDS, rest[1]) != "IN" \
                or (len(rest) == 5 and _word(CONTROL_WORDS, rest[3]) !=
                    "WITH"):
            raise ScriptError('SKIP step IN run [WITH "output"]: ' + text)
        argv = ["ctl", "skip", _run_ref(rest[2]), rest[0]]
        return argv + (["--with", rest[4]] if len(rest) == 5 else [])
    if op == "RESTART":
        if len(rest) < 3 or _word(CONTROL_WORDS, rest[1]) != "FROM":
            raise ScriptError("RESTART path FROM step [INPUT FROM run]: "
                              + text)
        src = "last"
        if len(rest) > 3:
            if len(rest) != 6 or _word(CONTROL_WORDS, rest[3]) != "INPUT" \
                    or _word(CONTROL_WORDS, rest[4]) != "FROM":
                raise ScriptError("RESTART path FROM step [INPUT FROM run]: "
                                  + text)
            src = _run_ref(rest[5])
        return ["run", rest[0], "--from", rest[2], "--input-from", src]
    kind, i = "run", 0
    if rest and _word(TARGETS, rest[0]):
        kind, i = _word(TARGETS, rest[0]), 1
    args = rest[i:]
    if op == "ROLLBACK":
        if kind == "file" and len(args) in (1, 3):
            argv = ["revert", args[0]]
            if len(args) == 3:
                if _word(CONTROL_WORDS, args[1]) != "TO":
                    raise ScriptError("ROLLBACK FILE ref [TO version]: "
                                      + text)
                argv += ["--version", args[2]]
            return argv
        if kind == "release" and len(args) == 1:
            return ["release", "rollback", args[0]] + (["--yes"] if yes
                                                       else [])
        if kind == "plan" and len(args) == 1:
            return ["hw", "plan", args[0], "--restore"]
        raise ScriptError("ROLLBACK FILE ref [TO version] | RELEASE name | "
                          "PLAN name: " + text)
    if len(args) != 1:
        raise ScriptError("%s [kind] name: " % op + text)
    name = args[0]
    allowed = {"PAUSE": ("run", "schedule"), "RESUME": ("run", "schedule"),
               "CANCEL": ("run", "job", "schedule"),
               "STOP": ("run", "server")}[op]
    if kind not in allowed:
        raise ScriptError("%s works on %s: " % (op, ", ".join(
            k.upper() for k in allowed)) + text)
    if kind == "run":
        argv = ["ctl", op.lower(), _run_ref(name)]
        return argv + (["--yes"] if op == "CANCEL" and yes else [])
    if kind == "schedule":
        return [op.lower(), name]
    if kind == "job":
        return ["runtime", "cancel", name]
    return ["server", "stop", name]


def _run_ref(v):
    return "last" if v.casefold() in LAST_RUN else v


def translate_script(text, backend="dry", yes=False, providers=()):
    """All statements of a script, each as (statement, argv, destructive);
    every statement is checked before anything runs."""
    out, problems = [], []
    try:
        statements = split_script(text)
    except ScriptError as e:
        return [], [str(e)]
    for k, st in enumerate(statements, 1):
        try:
            argv, bad = translate(st, backend, yes, providers)
            out.append((" ".join(st), argv, bad))
        except (ScriptError, FlowError) as e:
            problems.append("statement %d: %s" % (k, e))
    return out, problems


__all__ = [
    'DESTRUCTIVE', 'OPS', 'PLACES', 'SEPARATORS', 'SIDE_WORDS',
    'ScriptError', 'split_script', 'translate', 'translate_script',
]

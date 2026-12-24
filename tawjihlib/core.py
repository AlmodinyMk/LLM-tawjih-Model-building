"""Constants, the three-sided file model, examples and the Store.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import argparse
import contextlib
import difflib
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import unicodedata
import urllib.request
import uuid
from collections.abc import Mapping
from pathlib import Path



__version__ = "0.04.0"           # Tawjih AI; tawjih 0.20.0 is separate
__pypi__ = False   # numbered in the repository only: never uploaded to PyPI

DESCRIPTION = "tawjih - personal LLM command-directing (توجيه أوامر الآلة)."
LEVELS = ["general", "section", "chapter", "topic", "branch", "part"]
LEVELS_AR = {"عام": 1, "قسم": 2, "فصل": 3, "موضوع": 4, "فرع": 5, "جزء": 6}
SECTIONS = ["human", "instructions", "code", "reading"]
# Each file is a folder files/ID/ with its head and three face files that
# share its code (ID), number and title: human, machine (instructions,
# code and examples) and science (the reading side: sources and research).
HEAD_FILE = "head.json"
FACE_FILES = {"human": "human.md", "machine": "machine.md",
              "science": "science.md"}
FACE_WORDS = {"human": "human", "بشري": "human", "البشري": "human",
              "machine": "machine", "آلي": "machine", "الي": "machine",
              "الآلي": "machine", "science": "science", "علمي": "science",
              "العلمي": "science", "reading": "science",
              "قراءة": "science"}
FACE_SIDES = {"human": ("human",), "machine": ("instructions", "code",
                                               "examples"),
              "science": ("reading",)}


def face_of(word):
    """human, machine or science from a word in English or Arabic."""
    f = FACE_WORDS.get((word or "").strip().casefold())
    if not f:
        die("no type '%s'; use human, machine or science (بشري، آلي، علمي)"
            % word)
    return f
# a fifth, optional section: worked questions and answers, the material for
# evaluation cases and training data (never sent when a path runs)
EXTRA = ["examples"]
SPLITS = ("train", "eval", "ignore")
MARK = "=== {} ==="


class Die(SystemExit):
    """Exit with status 1; keeps the message for callers that catch it."""

    def __init__(self, msg):
        super().__init__(1)
        self.msg = msg


def die(msg):
    print("error: " + msg, file=sys.stderr)
    raise Die(msg)


def parse_level(text):
    text = text.strip()
    if text.isdigit() and 1 <= int(text) <= len(LEVELS):
        return int(text)
    if text.lower() in LEVELS:
        return LEVELS.index(text.lower()) + 1
    if text in LEVELS_AR:
        return LEVELS_AR[text]
    die("unknown level '%s' (use 1-6, %s)" % (text, ", ".join(LEVELS)))
    return None  # die() has exited


CONTRACT_HELP = "use json, json(key, ...), schema(NAME) or text"
SCHEMA_KEYWORDS = {
    "$schema", "$id", "$comment", "title", "description", "default",
    "examples", "type", "properties", "required", "additionalProperties",
    "items", "enum", "const", "minimum", "maximum", "exclusiveMinimum",
    "exclusiveMaximum", "minLength", "maxLength", "pattern", "minItems",
    "maxItems", "uniqueItems", "minProperties", "maxProperties"}
SCHEMA_TYPES = {"object", "array", "string", "number", "integer", "boolean",
                "null"}


def schema_file(root, name):
    return Path(root) / "schemas" / (name + ".json")


def schema_problems(schema, where="$"):
    """What in a JSON Schema this program does not check (it checks a subset:
    SCHEMA_KEYWORDS); an unsupported keyword is an error, never ignored."""
    if isinstance(schema, bool):
        return []
    if not isinstance(schema, dict):
        return ["%s: a schema is an object" % where]
    out = ["%s: '%s' is not supported" % (where, k) for k in schema
           if k not in SCHEMA_KEYWORDS]
    t = schema.get("type")
    for x in (t if isinstance(t, list) else [t] if t else []):
        if x not in SCHEMA_TYPES:
            out.append("%s: unknown type '%s'" % (where, x))
    for k, sub in (schema.get("properties") or {}).items():
        out += schema_problems(sub, "%s.%s" % (where, k))
    for key in ("items", "additionalProperties"):
        if isinstance(schema.get(key), dict):
            out += schema_problems(schema[key], where + "[]" if key == "items"
                                   else where + ".*")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except re.error as e:
            out.append("%s: bad pattern (%s)" % (where, e))
    return out


def schema_errors(value, schema, where="$", limit=10):
    """Where value breaks schema (the subset in SCHEMA_KEYWORDS)."""
    out = []

    def add(msg):
        if len(out) < limit:
            out.append("%s: %s" % (where, msg))
    if schema is True or schema == {}:
        return out
    if schema is False:
        return ["%s: nothing is allowed here" % where]
    t = schema.get("type")
    if t:
        kinds = t if isinstance(t, list) else [t]

        def is_(k):
            return {"object": isinstance(value, dict),
                    "array": isinstance(value, list),
                    "string": isinstance(value, str),
                    "boolean": isinstance(value, bool),
                    "null": value is None,
                    "integer": isinstance(value, int) and not isinstance(
                        value, bool) or (isinstance(value, float) and
                                         value.is_integer()),
                    "number": isinstance(value, (int, float)) and
                    not isinstance(value, bool)}[k]
        if not any(is_(k) for k in kinds):
            add("expected %s, found %s" % (" or ".join(kinds),
                                            type(value).__name__))
            return out
    if "enum" in schema and value not in schema["enum"]:
        add("must be one of %s" % json.dumps(schema["enum"],
                                             ensure_ascii=False))
    if "const" in schema and value != schema["const"]:
        add("must be %s" % json.dumps(schema["const"], ensure_ascii=False))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        for k, ok in (("minimum", lambda b: value >= b),
                      ("maximum", lambda b: value <= b),
                      ("exclusiveMinimum", lambda b: value > b),
                      ("exclusiveMaximum", lambda b: value < b)):
            if k in schema and not ok(schema[k]):
                add("%s is outside %s %s" % (value, k, schema[k]))
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            add("shorter than %d characters" % schema["minLength"])
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            add("longer than %d characters" % schema["maxLength"])
        if "pattern" in schema and not re.search(schema["pattern"], value):
            add("does not match %s" % schema["pattern"])
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            add("fewer than %d items" % schema["minItems"])
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            add("more than %d items" % schema["maxItems"])
        if schema.get("uniqueItems") and len({json.dumps(v, sort_keys=True)
                                              for v in value}) < len(value):
            add("items are not unique")
        if isinstance(schema.get("items"), (dict, bool)):
            for i, v in enumerate(value):
                out += schema_errors(v, schema["items"], "%s[%d]" % (where, i),
                                     limit - len(out))
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                add("missing key '%s'" % k)
        props = schema.get("properties") or {}
        for k, v in value.items():
            if k in props:
                out += schema_errors(v, props[k], "%s.%s" % (where, k),
                                     limit - len(out))
            elif schema.get("additionalProperties") is False:
                add("key '%s' is not allowed" % k)
            elif isinstance(schema.get("additionalProperties"), dict):
                out += schema_errors(v, schema["additionalProperties"],
                                     "%s.%s" % (where, k), limit - len(out))
        if len(value) < schema.get("minProperties", 0):
            add("fewer than %d keys" % schema["minProperties"])
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            add("more than %d keys" % schema["maxProperties"])
    return out[:limit]


def load_schema(root, name):
    """The schema schemas/NAME.json of a project, checked; or an error."""
    if root is None:
        return None, "schema(%s) needs the project's schemas/ folder" % name
    f = schema_file(root, name)
    if not f.is_file():
        return None, "no schema %s (schemas/%s.json)" % (name, name)
    try:
        schema = json.loads(f.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        return None, "schemas/%s.json is not JSON (%s)" % (name, e)
    probs = schema_problems(schema)
    if probs:
        return None, "schemas/%s.json: %s" % (name, "; ".join(probs[:3]))
    return schema, None


def _parse_contract(spec):
    """Parse a contract: 'json', 'json(a, b)', 'schema(NAME)' or 'text'.
    Anything else is returned as ('unknown', [spec]) so that a typo is
    reported, not ignored."""
    spec = (spec or "").strip()
    if not spec:
        return None
    m = re.fullmatch(r"schema\s*\(\s*([\w\-]+)\s*\)", spec, re.I)
    if m:
        return ("schema", [m.group(1)])
    m = re.fullmatch(r"json\s*(?:\(([^)]*)\))?", spec, re.I)
    if m:
        keys = [k.strip() for k in (m.group(1) or "").split(",") if k.strip()]
        return ("json", keys)
    if spec.lower() == "text":
        return ("text", [])
    return ("unknown", [spec])


def _fenced(t):
    """The inside of the first ``` code fence: from the line after the
    opening fence to the next ```. Linear in the length of the text: a
    regular expression here took quadratic time on an answer full of
    unclosed fences."""
    i = t.find("```")
    if i < 0:
        return None
    nl = t.find("\n", i + 3)
    if nl < 0:
        return None
    j = t.find("```", nl + 1)
    if j < 0:
        return None
    return t[nl + 1:j]


def _json_in(text):
    """The JSON object in an answer: the whole text, the inside of a code
    fence, or the span from the first '{' to the last '}' (models often add
    a sentence before or after). Returns (object, its JSON text)."""
    t = text.strip()
    cands = [t]
    fenced = _fenced(t)
    if fenced is not None:
        cands.append(fenced.strip())
    i, j = t.find("{"), t.rfind("}")
    if 0 <= i < j:
        cands.append(t[i:j + 1])
    for c in cands:
        try:
            return json.loads(c), c
        except ValueError:
            continue
    return None, None


FALSE_WORDS = {"", "false", "no", "0", "none", "null", "لا", "خطأ"}


def _same(v, want):
    """Whether a JSON value equals the text of 'key=value'."""
    w = want.strip()
    if isinstance(v, bool) or w.casefold() in ("true", "false"):
        return str(v).casefold() == w.casefold() or (
            isinstance(v, str) and v.strip().casefold() == w.casefold())
    if v is None:
        return w.casefold() in ("null", "none", "")
    if isinstance(v, (int, float)):
        try:
            return float(w) == float(v)
        except ValueError:
            return False
    return str(v).strip().casefold() == w.casefold()


# size conditions: IF tokens > 16000, IF lines <= 40 (Arabic words too)
MEASURES = {"tokens": "tokens", "token": "tokens", "الرموز": "tokens",
            "رموز": "tokens", "chars": "chars", "characters": "chars",
            "الأحرف": "chars", "أحرف": "chars", "الاحرف": "chars",
            "احرف": "chars", "lines": "lines", "الأسطر": "lines",
            "أسطر": "lines", "الاسطر": "lines", "اسطر": "lines"}
SIZE_RE = re.compile(r"(tokens|chars|lines)(>=|<=|>|<)(\d+)")


def size_condition(tokens):
    """A size condition at the start of tokens, as its one-word form
    ('tokens>16000') and how many tokens it took; or (None, 0)."""
    if not tokens or tokens[0].casefold().split(">")[0].split("<")[0] \
            not in MEASURES:
        return None, 0
    head = re.split(r"(?=[<>])", tokens[0], 1)
    measure = MEASURES[head[0].casefold()]
    joined, used = "".join(head[1:]), 1
    while used < len(tokens) and used <= 2 and \
            not re.fullmatch(r"(>=|<=|>|<)\d+", joined):
        joined += tokens[used]
        used += 1
    m = re.fullmatch(r"(>=|<=|>|<)(\d+)", joined)
    if not m:
        return None, 0
    return measure + m.group(1) + m.group(2), used


def text_size(text, measure):
    """tokens: an estimate of about 4 characters a token (a model's own
    count differs, more so for Arabic); chars and lines: counted."""
    if measure == "lines":
        return len(text.splitlines())
    if measure == "chars":
        return len(text)
    return (len(text) + 3) // 4


def condition_holds(text, word):
    """Whether 'IF word' holds for a step's output. 'key=value': the output
    is a JSON object whose key has that value (a missing key or no JSON:
    false). A word: when the output is a JSON object with the word as a
    top-level key, the key's value decides: true, non-zero and non-empty
    hold; false, 0, null, empty, and the strings "false", "no", "0", "none",
    "null", "لا" and "خطأ" do not. Otherwise the word must appear in the
    text (case-insensitive). 'tokens>N', 'chars<=N', 'lines>N': the size
    of the output."""
    m = SIZE_RE.fullmatch(word)
    if m:
        size, n = text_size(text, m.group(1)), int(m.group(3))
        return {">": size > n, "<": size < n, ">=": size >= n,
                "<=": size <= n}[m.group(2)]
    obj, _ = _json_in(text)
    if "=" in word.strip("="):
        key, want = word.split("=", 1)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.casefold() == key.strip().casefold():
                    return _same(v, want)
        return False
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.casefold() == word.casefold():
                if isinstance(v, str):      # models write "false" as text too
                    return v.strip().casefold() not in FALSE_WORDS
                return bool(v)
    return word.casefold() in text.casefold()


def conform(text, spec, label, root=None):
    """Check text against a contract. Returns (text to pass on, error).
    For a JSON contract the text passed on is the bare JSON, without the
    fence or the sentences around it. A schema contract needs the project
    root, where schemas/ is."""
    parsed = _parse_contract(spec)
    if not parsed:
        return text, None
    kind, keys = parsed
    if kind == "unknown":
        return text, "%s has an unknown contract '%s' (%s)" % (
            label, keys[0], CONTRACT_HELP)
    if kind == "text":
        return text, None
    if kind == "schema":
        schema, err = load_schema(root, keys[0])
        if err:
            return text, "%s: %s" % (label, err)
        obj, raw = _json_in(text)
        if raw is None:
            try:
                obj, raw = json.loads(text), text.strip()
            except ValueError:
                return text, "%s expected JSON for schema %s and none was " \
                    "found" % (label, keys[0])
        errs = schema_errors(obj, schema)
        if errs:
            return text, "%s does not match schema %s: %s" % (
                label, keys[0], "; ".join(errs[:5]))
        return raw, None
    obj, raw = _json_in(text)
    if raw is None:
        return text, "%s expected JSON and none was found" % label
    if not isinstance(obj, dict):
        return text, "%s expected a JSON object" % label
    missing = [k for k in keys if k not in obj]
    if missing:
        return text, "%s is missing JSON key(s): %s" % (label, ", ".join(missing))
    return raw, None


def _validate_contract(text, spec, label, root=None):
    """The error of conform(), or None."""
    return conform(text, spec, label, root)[1]


# ---------------------------------------------------------------- file model
class Node:
    def __init__(self, id="", title="", level=1, parent="", order=0,
                 links=None, model="", expects="", produces="", built_sha="",
                 human="", instructions="", code="", reading="", tags=None,
                 retries="", fallback="", approve="", examples="",
                 split="", weight="", examples_sha="", locked="",
                 aliases=None, each="", reviewed_sha="", reviewed_on="",
                 reviewed_by=""):
        self.id, self.title, self.level = id, title, int(level)
        self.parent, self.order = parent, int(order)
        self.links = links or []          # [(target_id, type)]
        self.model = model.strip()
        self.expects = expects.strip()
        self.produces = produces.strip()
        self.built_sha = built_sha.strip()
        self.human, self.instructions, self.code = human, instructions, code
        self.reading = reading
        self.tags = list(tags or [])          # cross-tree labels
        self.retries = str(retries).strip()   # model answers asked again
        self.fallback = fallback.strip()      # file run instead on failure
        self.approve = approve.strip()        # before | after | both
        self.examples = examples
        self.split = split.strip()            # train | eval | ignore
        self.weight = str(weight).strip()     # importance in training data
        self.examples_sha = examples_sha.strip()
        self.locked = locked.strip()          # "yes": content may not change
        self.aliases = list(aliases or [])    # other names usable as REF
        self.each = each.strip()              # run once per item of a list
        self.reviewed_sha = reviewed_sha.strip()
        self.reviewed_on = reviewed_on.strip()
        self.reviewed_by = reviewed_by.strip()  # who, by whoami
        self.mount = ""                       # set for a mounted project's file

    def source_digest(self):
        """SHA-256 prefix of build-time material (human + reading)."""
        blob = (self.human.strip("\n") + "\n" + MARK.format("reading") + "\n"
                + self.reading.strip("\n"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def is_stale(self):
        """True if human/reading changed after machine side was built."""
        if not self.built_sha:
            return False
        if not (self.instructions.strip() or self.code.strip()):
            return False
        return self.source_digest() != self.built_sha

    def content_key(self):
        """Everything a lock protects: the sides and what they mean. Not
        the place in the tree, review marks or build digests."""
        return json.dumps([getattr(self, k) for k in (
            "title", "human", "instructions", "code", "reading", "examples",
            "expects", "produces", "model", "retries", "fallback", "approve",
            "split", "weight", "each", "tags", "links")], ensure_ascii=False)

    def content_digest(self):
        return hashlib.sha256(self.content_key().encode("utf-8")).hexdigest()[:16]

    def examples_stale(self):
        """True if the human or reading side changed after the examples
        were written through the program."""
        return bool(self.examples.strip() and self.examples_sha
                    and self.source_digest() != self.examples_sha)

    def dump(self):
        links = ", ".join("%s:%s" % (t, ty) for t, ty in self.links)
        out = ["---", "id: " + self.id, "title: " + self.title,
               "level: %d" % self.level, "parent: " + self.parent,
               "order: %d" % self.order, "links: " + links]
        if self.model:
            out.append("model: " + self.model)
        if self.expects:
            out.append("expects: " + self.expects)
        if self.produces:
            out.append("produces: " + self.produces)
        if self.built_sha:
            out.append("built_sha: " + self.built_sha)
        if self.tags:
            out.append("tags: " + ", ".join(self.tags))
        if self.aliases:
            out.append("aliases: " + ", ".join(self.aliases))
        for k in ("retries", "fallback", "approve", "split", "weight",
                  "examples_sha", "each", "locked", "reviewed_sha",
                  "reviewed_on", "reviewed_by"):
            if getattr(self, k):
                out.append("%s: %s" % (k, getattr(self, k)))
        out.append("---")
        for s in SECTIONS:
            out += [MARK.format(s), getattr(self, s).strip("\n")]
        if self.examples.strip():
            out += [MARK.format("examples"), self.examples.strip("\n")]
        return "\n".join(out) + "\n"

    HEAD_KEYS = ("id", "title", "level", "parent", "order", "links", "model",
                 "expects", "produces", "built_sha", "tags", "aliases",
                 "retries", "fallback", "approve", "split", "weight",
                 "examples_sha", "each", "locked", "reviewed_sha",
                 "reviewed_on", "reviewed_by")

    def head(self):
        """The header as a dict for head.json; empty fields left out."""
        out = {}
        for k in self.HEAD_KEYS:
            v = getattr(self, k)
            if k == "links":
                v = [[t, ty] for t, ty in v]
            if v or k in ("id", "title", "level", "parent", "order"):
                out[k] = v
        return out

    def faces(self):
        """{file name: text} of the folder files/ID/."""
        def banner(face):
            return "<!-- tawjih %s %s: %s -->\n" % (self.id, face,
                                                    self.title)
        machine = [MARK.format("instructions"),
                   self.instructions.strip("\n"), MARK.format("code"),
                   self.code.strip("\n")]
        if self.examples.strip():
            machine += [MARK.format("examples"), self.examples.strip("\n")]
        body = {"human": self.human.strip("\n"),
                "machine": "\n".join(machine),
                "science": self.reading.strip("\n")}
        out = {HEAD_FILE: json.dumps(self.head(), ensure_ascii=False,
                                     indent=1) + "\n"}
        for face, name in FACE_FILES.items():
            out[name] = banner(face) + body[face] + "\n"
        return out

    @staticmethod
    def from_faces(folder):
        """A file read from its folder: head.json and the three faces (a
        missing face is empty)."""
        folder = Path(folder)
        try:
            meta = json.loads((folder / HEAD_FILE).read_text(
                encoding="utf-8-sig"))
        except FileNotFoundError:
            raise ValueError("%s is missing" % HEAD_FILE)
        except ValueError as e:
            raise ValueError("%s is not readable JSON (%s)" % (HEAD_FILE, e))
        if not isinstance(meta, dict) or not meta.get("id"):
            raise ValueError("%s has no id" % HEAD_FILE)

        def face(name):
            f = folder / FACE_FILES[name]
            if not f.is_file():
                return ""
            lines = f.read_text(encoding="utf-8-sig").splitlines()
            if lines and lines[0].startswith("<!-- tawjih "):
                lines = lines[1:]
            return "\n".join(lines).strip("\n")
        sec = {s: [] for s in ("instructions", "code", "examples")}
        cur = None
        machine = face("machine")
        if machine and not any(line.strip() in (MARK.format(s) for s in sec)
                               for line in machine.splitlines()):
            sec["instructions"] = machine.splitlines()    # written by hand
        else:
            for line in machine.splitlines():
                if line.strip() == MARK.format("anti_examples"):
                    line = MARK.format("examples")
                hit = [s for s in sec if line.strip() == MARK.format(s)]
                if hit:
                    cur = hit[0]
                elif cur:
                    sec[cur].append(line)
        kw = {k: meta.get(k, "") for k in Node.HEAD_KEYS
              if k not in ("links", "tags", "aliases")}
        kw["level"] = kw["level"] or 1
        kw["order"] = kw["order"] or 0
        n = Node(links=[tuple(x) for x in meta.get("links", [])],
                 tags=list(meta.get("tags", [])),
                 aliases=list(meta.get("aliases", [])),
                 human=face("human"), reading=face("science"),
                 **{k: "\n".join(v).strip("\n") for k, v in sec.items()},
                 **{k: str(v) if k not in ("level", "order") else v
                    for k, v in kw.items()})
        return n

    @staticmethod
    def parse(text):
        lines = text.splitlines()
        if not lines or lines[0].strip() != "---":
            raise ValueError("missing '---' header")
        end = next((i for i in range(1, len(lines))
                    if lines[i].strip() == "---"), None)
        if end is None:
            raise ValueError("header is not closed with '---'")
        meta = {}
        for line in lines[1:end]:
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        if not meta.get("id"):
            raise ValueError("header has no id")
        sec, cur = {s: [] for s in SECTIONS + EXTRA}, None
        for line in lines[end + 1:]:
            if line.strip() == MARK.format("anti_examples"):
                line = MARK.format("examples")    # one section holds both
            hit = [s for s in SECTIONS + EXTRA
                   if line.strip() == MARK.format(s)]
            if hit:
                cur = hit[0]
            elif cur:
                sec[cur].append(line)
        links = []
        for part in meta.get("links", "").split(","):
            if part.strip():
                t, _, ty = part.strip().partition(":")
                links.append((t.strip(), ty.strip() or "related"))
        return Node(id=meta["id"], title=meta.get("title", ""),
                    level=meta.get("level", "1") or 1,
                    parent=meta.get("parent", ""),
                    order=meta.get("order", "0") or 0, links=links,
                    model=meta.get("model", ""),
                    expects=meta.get("expects", ""),
                    produces=meta.get("produces", ""),
                    built_sha=meta.get("built_sha", ""),
                    tags=[t.strip() for t in meta.get("tags", "").split(",")
                          if t.strip()],
                    retries=meta.get("retries", ""),
                    fallback=meta.get("fallback", ""),
                    approve=meta.get("approve", ""),
                    split=meta.get("split", ""),
                    weight=meta.get("weight", ""),
                    examples_sha=meta.get("examples_sha", ""),
                    locked=meta.get("locked", ""),
                    aliases=[t.strip() for t in meta.get("aliases", "")
                             .split(",") if t.strip()],
                    each=meta.get("each", ""),
                    reviewed_sha=meta.get("reviewed_sha", ""),
                    reviewed_on=meta.get("reviewed_on", ""),
                    reviewed_by=meta.get("reviewed_by", ""),
                    examples="\n".join(sec["examples"]).strip("\n"),
                    **{s: "\n".join(sec[s]).strip("\n") for s in SECTIONS})


# ----------------------------------------------------------------- examples
EXAMPLE_KEYS = {"q": "q", "س": "q", "question": "q",
                "a": "a", "ج": "a", "answer": "a",
                "e": "e", "expect": "e", "متوقع": "e",
                "bad": "bad", "خطأ": "bad"}


def parse_examples(text):
    """The examples section: blocks that start with 'Q:' (or 'س:'), then
    'A:' ('ج:') the good answer, optional 'E:' a short text the answer must
    contain (for evaluation), and any number of 'BAD:' ('خطأ:') wrong
    answers. A line without a key continues the line before it.
    Returns (examples, problems)."""
    out, problems, cur, field = [], [], None, None
    for k, line in enumerate(text.split("\n"), 1):
        m = re.match(r"\s*([A-Za-z]+|[؀-ۿ]+)\s*[:：]\s?(.*)", line)
        key = EXAMPLE_KEYS.get(m.group(1).casefold()) if m else None
        if key == "q":
            cur = {"q": m.group(2).strip(), "a": "", "e": "", "bad": [],
                   "line": k}
            out.append(cur)
            field = "q"
        elif key:
            if cur is None:
                problems.append("line %d: '%s' before any question" % (
                    k, m.group(1)))
                continue
            if key == "bad":
                cur["bad"].append(m.group(2).strip())
            else:
                cur[key] = m.group(2).strip()
            field = key
        elif line.strip() and cur is not None and field:
            if field == "bad":
                cur["bad"][-1] += "\n" + line.rstrip()
            else:
                cur[field] += "\n" + line.rstrip()
        elif line.strip() and not line.lstrip().startswith("#"):
            problems.append("line %d: text before any question" % k)
    for ex in out:
        if not ex["q"]:
            problems.append("line %d: empty question" % ex["line"])
        if not ex["a"] and not ex["e"]:
            problems.append("line %d: question without an answer (A:) or an "
                            "expected text (E:)" % ex["line"])
    return out, problems


def _norm_q(q):
    return " ".join(re.findall(r"\w+", q.casefold()))


def examples_lint(st, ids=None):
    """(errors, warnings) about the examples of the given files: unreadable
    blocks, the same question in train and eval files (leakage), the same
    question with different answers (a contradiction), duplicates."""
    errors, warns, seen = [], [], {}
    for i in ids if ids is not None else st.nodes:
        n = st.nodes[i]
        if n.split and n.split not in SPLITS:
            errors.append("%s (%s): split must be train, eval or ignore"
                          % (i, n.title))
        if n.weight:
            try:
                if float(n.weight) < 0:
                    raise ValueError
            except ValueError:
                errors.append("%s (%s): weight must be a number of 0 or more"
                              % (i, n.title))
        if not n.examples.strip():
            continue
        exs, probs = parse_examples(n.examples)
        errors += ["%s (%s): examples %s" % (i, n.title, p) for p in probs]
        if n.examples_stale():
            warns.append("%s (%s): examples are older than the human or "
                         "reading side" % (i, n.title))
        for ex in exs:
            if n.split == "ignore":
                continue
            seen.setdefault(_norm_q(ex["q"]), []).append(
                (i, n.split or "train", ex["a"].strip()))
    for q, where in seen.items():
        if len(where) < 2:
            continue
        splits = {w[1] for w in where}
        ids_ = ", ".join(sorted({w[0] for w in where}))
        if {"train", "eval"} <= splits:
            errors.append("the same question is in train and eval files (%s): "
                          "evaluation would measure memory" % ids_)
        if len({w[2] for w in where if w[2]}) > 1:
            warns.append("the same question has different answers in %s"
                         % ids_)
        else:
            warns.append("duplicate question in %s" % ids_)
    return errors, warns


# --------------------------------------------------------------------- store
class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.fdir = self.root / "files"
        self.pdir = self.root / "paths"
        self.rdir = self.root / "runs"
        if not self.fdir.is_dir():
            die("not a tawjih project here (run: tawjih.py init)")
        self.nodes, self.legacy = {}, set()
        for n, single in self._read_dir(self.fdir, ""):
            self.nodes[n.id] = n
            if single:
                self.legacy.add(n.id)
        # mounted projects: their files take part, read-only
        self.mounts = {}
        mf = self.root / "mounts.json"
        if mf.is_file():
            try:
                self.mounts = json.loads(mf.read_text(encoding="utf-8-sig"))
            except ValueError:
                die("mounts.json is not readable JSON")
        self._mount_dirs = {}
        for name, where in self.mounts.items():
            mdir = (self.root / where).resolve() / "files"
            if not mdir.is_dir():
                print("warning: mounted project %s is not found at %s"
                      % (name, where), file=sys.stderr)
                continue
            for n, single in self._read_dir(mdir, "mounted %s, " % name):
                if n.id in self.nodes:
                    die("mounted project %s has file %s, which is also here; "
                        "unmount it" % (name, n.id))
                n.mount = name
                self.nodes[n.id] = n
                self._mount_dirs[n.id] = mdir

    @staticmethod
    def _read_dir(fdir, where):
        """[(node, True if a single .md file)] of a files/ folder: each file
        is a folder ID/ with head.json and its faces, or, as made before
        0.15, one file ID.md."""
        out, seen = [], set()
        for f in sorted(fdir.iterdir()):
            single = f.suffix == ".md" and f.is_file()
            if not (single or (f.is_dir() and re.fullmatch(r"[0-9a-f]{6}",
                                                            f.name))):
                continue
            try:
                n = Node.parse(f.read_text(encoding="utf-8-sig")) if single \
                    else Node.from_faces(f)
            except Exception as e:
                die("%s%s: %s" % (where, f.name, e))
            stem = f.stem if single else f.name
            if n.id != stem:
                die("%s%s: the id in the header (%s) does not match the "
                    "name" % (where, f.name, n.id))
            if n.id in seen:
                die("%sfiles/%s is there both as a folder and as %s.md; "
                    "keep one" % (where, n.id, n.id))
            seen.add(n.id)
            out.append((n, single))
        return out

    def file_of(self, nid):
        """The folder files/ID/ of a file, or files/ID.md for one made
        before 0.15 that was not saved since."""
        base = self._mount_dirs.get(nid, self.fdir) \
            if hasattr(self, "_mount_dirs") else self.fdir
        single = base / (nid + ".md")
        return single if single.is_file() else base / nid

    def face_file(self, nid, face):
        f = self.file_of(nid)
        return f if f.suffix == ".md" else f / FACE_FILES[face]

    def load_node(self, nid):
        """The file as it is on disk now, or None."""
        f = self.file_of(nid)
        try:
            if f.suffix == ".md":
                return Node.parse(f.read_text(encoding="utf-8-sig")) \
                    if f.is_file() else None
            return Node.from_faces(f) if (f / HEAD_FILE).is_file() else None
        except ValueError:
            return None

    def node_bytes(self, nid):
        """The file's content as bytes, for digests: the single file as it
        is, or the standard text of a folder."""
        f = self.file_of(nid)
        if f.suffix == ".md":
            return f.read_bytes() if f.is_file() else b""
        n = self.load_node(nid)
        return n.dump().encode("utf-8") if n else b""

    def write(self, n):
        """Write n as its folder, replacing a single .md file if any."""
        folder = self.fdir / n.id
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in n.faces().items():
            target = folder / name
            if not target.is_file() or target.read_text(
                    encoding="utf-8-sig") != text:
                target.write_text(text, encoding="utf-8")
        old = self.fdir / (n.id + ".md")
        if old.is_file():
            old.unlink()
        self.legacy.discard(n.id)

    def remove_file(self, nid):
        f = self.file_of(nid)
        if f.suffix == ".md":
            f.unlink()
        elif f.is_dir():
            shutil.rmtree(f)

    # The digests of each file's sides as Tawjih last wrote them, so that
    # edits made outside the program can be found (sync, status).
    @property
    def state(self):
        if not hasattr(self, "_state"):
            f = self.root / "state.json"
            try:
                self._state = json.loads(f.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                self._state = {}
        return self._state

    @staticmethod
    def side_digests(n):
        def d(t):
            return hashlib.sha256(t.strip("\n").encode("utf-8")).hexdigest()[:16]
        return {"human": d(n.human), "machine": d(n.instructions + "\0" + n.code),
                "reading": d(n.reading)}

    def _write_state(self):
        (self.root / "state.json").write_text(
            json.dumps(self.state, indent=0, sort_keys=True), encoding="utf-8")

    def record(self, n):
        if not (self.root / "state.json").exists():
            # the first write in a project made before 0.7: every file as
            # it is now is the starting point
            self._state = {i: self.side_digests(m)
                           for i, m in self.nodes.items() if not m.mount}
        self.state[n.id] = self.side_digests(n)
        self._write_state()

    def record_all(self):
        self._state = {i: self.side_digests(n) for i, n in self.nodes.items()
                       if not n.mount}
        self._write_state()

    def forget(self, nid):
        if self.state.pop(nid, None) is not None:
            self._write_state()

    def outside_changes(self, nid):
        """Sides changed since Tawjih last wrote the file ([] if unknown)."""
        old = self.state.get(nid)
        if not old:
            return []
        new = self.side_digests(self.nodes[nid])
        return [k for k in ("human", "machine", "reading") if old.get(k) != new[k]]

    def guard(self, n):
        """Refuse to change a mounted file, or the content of a locked one."""
        if n.mount:
            die("%s [%s] belongs to the mounted project %s and is read-only"
                % (n.title, n.id, n.mount))
        old = self.load_node(n.id)
        if old is not None:
            if old.locked and n.locked and \
                    old.content_key() != n.content_key():
                die("%s [%s] is locked; unlock it first (unlock %s)"
                    % (old.title, n.id, n.id))

    def save(self, n):
        self.guard(n)
        self.write(n)
        self.nodes[n.id] = n
        self.record(n)

    def children(self, pid):
        # mounted trees come after this project's own, so mounting another
        # project never changes the numbers of local files
        return sorted((n for n in self.nodes.values() if n.parent == pid),
                      key=lambda n: (bool(n.mount), n.mount or "", n.order,
                                     n.id))

    def subtree_ids(self, root_id=""):
        """All node ids in preorder under root_id (inclusive if root_id given)."""
        out = []

        def walk(pid):
            for k in self.children(pid):
                out.append(k.id)
                walk(k.id)

        if root_id:
            out.append(root_id)
        walk(root_id)
        return out

    def number(self, nid):
        """Positional number such as 1.2.3 (changes when files move)."""
        parts, seen = [], set()
        while nid in self.nodes and nid not in seen:
            seen.add(nid)
            n = self.nodes[nid]
            sibs = [s.id for s in self.children(n.parent)]
            parts.append(str(sibs.index(nid) + 1))
            nid = n.parent
        return ".".join(reversed(parts))

    def resolve(self, ref):
        """Accept a stable id or a positional number."""
        if ref in self.nodes:
            return ref
        if re.fullmatch(r"\d+(\.\d+)*", ref):
            cur = ""
            for idx in ref.split("."):
                kids = self.children(cur)
                if not 1 <= int(idx) <= len(kids):
                    die("no file numbered " + ref)
                cur = kids[int(idx) - 1].id
            return cur
        low = ref.casefold()
        hits = [n.id for n in self.nodes.values()
                if any(x.casefold() == low for x in n.aliases)]
        if len(hits) == 1:
            return hits[0]
        die("unknown file '%s'" % ref)
        return None  # die() has exited

    def ancestors(self, nid):
        """Root-first chain ending at nid."""
        chain, seen = [], set()
        while nid in self.nodes and nid not in seen:
            seen.add(nid)
            chain.append(self.nodes[nid])
            nid = self.nodes[nid].parent
        return list(reversed(chain))

    def new_node(self, title, level, parent):
        nid = uuid.uuid4().hex[:6]
        while nid in self.nodes or (self.root / "archive" / (
                nid + ".md")).exists() or (self.fdir / nid).exists():
            nid = uuid.uuid4().hex[:6]
        order = max([s.order for s in self.children(parent)] + [0]) + 1
        title = " ".join(title.split())
        if not title:
            die("the title is empty")
        n = Node(id=nid, title=title, level=level, parent=parent, order=order)
        self.save(n)
        return n

    def load_path(self, name, whole_lines=False):
        f = path_file(self.pdir, name, ".path")
        if not f.is_file():
            die("no path named '%s'" % name)
        lines = [l.split("#", 1)[0].strip()
                 for l in f.read_text(encoding="utf-8-sig").splitlines()]
        lines = [l for l in lines if l]
        return lines if whole_lines else [l.split()[0] for l in lines]

    def load_flow(self, name):
        """Read paths/NAME.path as a Flow (see the flow section)."""
        def known(ref):
            if ref not in self.nodes:
                raise FlowError("file %s does not exist" % ref)
            return ref
        try:
            stmts = self.path_statements(name)
        except ValueError as e:
            raise FlowError("unreadable line (%s)" % e)
        return build_flow(stmts, known, self.path_statements, (name,))

    def path_statements(self, name):
        """The statements of paths/NAME.path, for building or for CALL."""
        try:
            f = path_file(self.pdir, name, ".path")
        except Die as e:
            raise FlowError(getattr(e, "msg", "a bad path name"))
        if not f.is_file():
            raise FlowError("no path named '%s'" % name)
        try:
            return [shlex.split(line) for line in self.load_path(name, True)]
        except ValueError as e:
            raise FlowError("unreadable line in path %s (%s)" % (name, e))

    def check(self, branch_id=""):
        errors, warns = [], []
        scope = set(self.subtree_ids(branch_id)) if branch_id else set(self.nodes)
        for nid in scope:
            n = self.nodes[nid]
            tag = "%s (%s)" % (n.id, n.title)
            if n.parent:
                p = self.nodes.get(n.parent)
                if p is None:
                    errors.append(tag + ": parent %s does not exist" % n.parent)
                elif n.level <= p.level:
                    errors.append(tag + ": level %d is not deeper than parent "
                                  "level %d" % (n.level, p.level))
            seen, cur = set(), n.id
            while cur in self.nodes:
                if cur in seen:
                    errors.append(tag + ": parent chain contains a cycle")
                    break
                seen.add(cur)
                cur = self.nodes[cur].parent
            for t, _ in n.links:
                if t not in self.nodes:
                    errors.append(tag + ": link target %s does not exist" % t)
            if not n.human.strip():
                warns.append(tag + ": human side is empty")
            if n.is_stale():
                warns.append(tag + ": machine side is stale (human/reading "
                             "changed since last build)")
            if n.retries and not re.fullmatch(r"\d", n.retries):
                errors.append(tag + ": retries must be a number from 0 to 9")
            if n.locked and n.locked != "yes":
                errors.append(tag + ": locked must be yes")
            if n.each and not re.fullmatch(r"yes|[\w\-]+", n.each):
                errors.append(tag + ": each must be yes or a JSON key")
            if n.approve and n.approve not in ("before", "after", "both"):
                errors.append(tag + ": approve must be before, after or both")
            if n.fallback:
                fb = self.nodes.get(n.fallback)
                if fb is None:
                    errors.append(tag + ": fallback %s does not exist"
                                  % n.fallback)
                elif not (fb.instructions.strip() or fb.code.strip()):
                    errors.append(tag + ": fallback %s has no machine side"
                                  % n.fallback)
                elif n.produces and fb.produces and contract_fits(
                        fb.produces, n.produces, self.root):
                    errors.append(tag + ": fallback %s produces %s, but this "
                                  "file promises %s" % (n.fallback,
                                                        fb.produces,
                                                        n.produces))
            for field in ("expects", "produces"):
                pc = _parse_contract(getattr(n, field))
                if pc and pc[0] == "unknown":
                    errors.append(tag + ": unknown %s contract '%s' (%s)" % (
                        field, pc[1][0], CONTRACT_HELP))
                if pc and pc[0] == "schema":
                    err = load_schema(self.root, pc[1][0])[1]
                    if err:
                        errors.append(tag + ": %s: %s" % (field, err))
            if n.code.strip():
                try:
                    compile(n.code, n.id + ".code", "exec")
                except SyntaxError as e:
                    errors.append(tag + ": code has a syntax error (%s)" % e)
        if self.pdir.is_dir():
            for f in sorted(self.pdir.glob("*.path")):
                try:
                    flow = self.load_flow(f.stem)
                    flow.order()
                except FlowError as e:
                    errors.append("path %s: %s" % (f.stem, e))
                    continue
                if branch_id and not (set(flow.nodes) & scope):
                    continue
                for nid in flow.nodes:
                    n = self.nodes[nid]
                    if not n.instructions.strip() and not n.code.strip():
                        warns.append("path %s: step %s has an empty machine "
                                     "side" % (f.stem, nid))
                errors += ["path %s: %s" % (f.stem, m)
                           for m in flow_contract_errors(self, flow)]
                warns += ["path %s: %s" % (f.stem, m)
                          for m in flow_condition_notes(self, flow)]
        e2, w2 = examples_lint(self, sorted(scope))
        return errors + e2, warns + w2


# ---------------------------------------------------------------------- flow
class FlowError(Exception):
    pass


KEYWORDS = {
    # connecting words
    "TO": "TO", "PASS": "TO", "AND": "AND", "IF": "IF", "NOT": "NOT",
    "ELSE": "ELSE", "AMONG": "AMONG", "THROUGH": "THROUGH", "LINK": "LINK",
    # what a step is
    "EACH": "EACH", "APPROVE": "APPROVE", "CALL": "CALL",
    # how a step runs in this path
    "USING": "USING", "RETRY": "RETRY", "UNTIL": "UNTIL", "PICK": "PICK",
    "BY": "BY",
    # the whole path, again and again
    "ITERATE": "ITERATE", "كرر": "ITERATE", "كرّر": "ITERATE",
    # reserved, with a reason (see UNSUPPORTED)
    "PARALLEL": "PARALLEL", "CACHE": "CACHE",
    "إلى": "TO", "الى": "TO", "مرر": "TO", "مرّر": "TO", "و": "AND",
    "إذا": "IF", "اذا": "IF", "ليس": "NOT", "وإلا": "ELSE", "والا": "ELSE",
    "بين": "AMONG", "عبر": "THROUGH", "ارتبط": "LINK", "إرتبط": "LINK",
    "اربط": "LINK", "لكل": "EACH", "اعتمد": "APPROVE", "نفذ": "CALL",
    "نفّذ": "CALL", "بواسطة": "USING", "أعد": "RETRY", "اعد": "RETRY",
    "حتى": "UNTIL", "انتق": "PICK", "انتقِ": "PICK", "توازي": "PARALLEL",
    "بالتوازي": "PARALLEL", "مخزن": "CACHE", "حسب": "BY"}
CONNECTING = {"TO", "AND", "IF", "NOT", "ELSE", "AMONG", "THROUGH", "LINK"}
UNSUPPORTED = {
    "PARALLEL": "PARALLEL is not a word of the path language: files joined "
                "by AND (A TO B AND C) are already independent branches; "
                "run them at the same time with --max-workers N",
    "CACHE": "CACHE is not a word of the path language: every model answer "
             "is kept already, and --resume reuses them"}
STEP_KEYS = ("using", "retry", "until", "pick", "each", "approve")


def _kw(tok):
    return KEYWORDS.get(tok.replace("\u0640", "").upper())


class Flow:
    def __init__(self):
        self.nodes, self.edges, self.lines, self._groups = [], [], [], 0
        self.steps, self.calls = {}, []    # per-file settings; CALLed paths
        self.among_by = {}                 # AMONG group -> JSON key (BY)
        self.iterate = None                # (rounds, (negated, word) or None)

    def add_node(self, nid):
        if nid not in self.nodes:
            self.nodes.append(nid)

    def add_edge(self, src, dst, cond=None, among=None, order=False):
        if src == dst:
            raise FlowError("file %s cannot feed itself" % src)
        for e in self.edges:
            if e["src"] == src and e["dst"] == dst:
                if e["cond"] == cond and among is None and e["among"] is None \
                        and e.get("order", False) == order:
                    return
                raise FlowError("%s is connected to %s twice in different "
                                "ways" % (src, dst))
        self.edges.append({"src": src, "dst": dst, "cond": cond,
                           "among": among, "order": order})

    def setting(self, nid, key, value):
        s = self.steps.setdefault(nid, {})
        if key in s and s[key] != value:
            raise FlowError("%s is given %s twice, differently" % (
                nid, key.upper()))
        s[key] = value

    def call(self, name, resolve, load, calling):
        """Splice the path NAME into this one: (its first files, its last
        files)."""
        if load is None:
            raise FlowError("CALL %s: other paths cannot be read here" % name)
        if name in calling:
            raise FlowError("path %s calls itself (through %s)" % (
                name, " -> ".join(calling)))
        sub = build_flow(load(name), resolve, load, calling + (name,))
        if sub.iterate:
            raise FlowError("path %s has ITERATE, which repeats a whole path; "
                            "it cannot be CALLed" % name)
        for nid in sub.nodes:
            if nid in self.nodes:
                raise FlowError("file %s is in this path and in the called "
                                "path %s; a file appears in a path once"
                                % (nid, name))
            self.add_node(nid)
        for e in sub.edges:
            e = dict(e)
            if e["among"] is not None:
                e["among"] += self._groups
            self.edges.append(e)
        for g, key in sub.among_by.items():
            self.among_by[g + self._groups] = key
        self._groups += sub._groups
        for nid, st in sub.steps.items():
            self.steps[nid] = dict(st)
        self.calls += [name] + [c for c in sub.calls if c not in self.calls]
        ins = [n for n in sub.nodes if not sub.incoming(n)]
        return ins, sub.terminals()

    def statement(self, tokens, resolve, load=None, calling=()):
        pos, norm = 0, []
        text = " ".join(tokens)

        def peek():
            return _kw(tokens[pos]) if pos < len(tokens) else None

        def take(k):
            nonlocal pos
            pos += 1
            norm.append(k)

        def refuse():
            k = peek()
            if k in UNSUPPORTED:
                raise FlowError(UNSUPPORTED[k])

        def word(what):
            nonlocal pos
            if pos >= len(tokens) or _kw(tokens[pos]):
                raise FlowError("%s needs a word after it in: %s" % (what,
                                                                     text))
            w = tokens[pos]
            pos += 1
            norm.append(shlex.quote(w))
            return w

        def test(what):
            """A word, or key=value (also written key = value)."""
            nonlocal pos
            if pos >= len(tokens) or _kw(tokens[pos]):
                raise FlowError("%s needs a word in: %s" % (what, text))
            sized, used = size_condition(tokens[pos:])
            if sized:
                pos += used
                norm.append(sized)
                return sized
            w = tokens[pos]
            pos += 1
            # after '=' comes a value, even one spelled like a keyword
            # (status = pass)
            if pos + 1 < len(tokens) and tokens[pos] == "=":
                w, pos = w + "=" + tokens[pos + 1], pos + 2
            elif w.endswith("=") and pos < len(tokens):
                w, pos = w + tokens[pos], pos + 1
            elif "=" not in w and pos < len(tokens) and \
                    tokens[pos].startswith("=") and len(tokens[pos]) > 1:
                w, pos = w + tokens[pos], pos + 1
            if "#" in w:
                raise FlowError("the %s word cannot contain '#'" % what)
            if w.startswith("=") or w.endswith("="):
                raise FlowError("%s key=value needs both in: %s" % (what,
                                                                    text))
            norm.append(shlex.quote(w))
            return w

        def ref():
            nonlocal pos
            if pos >= len(tokens):
                raise FlowError("a file is missing at the end of: " + text)
            refuse()
            if _kw(tokens[pos]):
                raise FlowError("expected a file but found '%s' in: %s"
                                % (tokens[pos], text))
            nid = resolve(tokens[pos])
            pos += 1
            self.add_node(nid)
            norm.append(nid)
            return nid

        def step():
            """[EACH] [APPROVE] file [USING m] [RETRY n] [UNTIL [NOT] w]
            [PICK key], or CALL path. Returns (first files, last files)."""
            refuse()
            if peek() == "CALL":
                take("CALL")
                name = word("CALL")
                if not re.fullmatch(r"[\w\-]+", name):
                    raise FlowError("CALL takes the name of a saved path")
                return self.call(name, resolve, load, calling)
            prefix = []
            while peek() in ("EACH", "APPROVE"):
                prefix.append(peek())
                take(peek())
            nid = ref()
            for k in prefix:
                self.setting(nid, k.lower(), "yes" if k == "EACH"
                             else "before")
            while True:
                refuse()
                k = peek()
                if k not in ("USING", "RETRY", "UNTIL", "PICK"):
                    break
                take(k)
                if k == "USING":
                    self.setting(nid, "using", word("USING"))
                elif k == "PICK":
                    self.setting(nid, "pick", word("PICK"))
                elif k == "RETRY":
                    n = word("RETRY")
                    if not (n.isdigit() and 1 <= int(n) <= 20):
                        raise FlowError("RETRY takes a number from 1 to 20 "
                                        "in: " + text)
                    self.setting(nid, "retry", int(n))
                else:
                    neg = peek() == "NOT"
                    if neg:
                        take("NOT")
                    self.setting(nid, "until", [neg, test("UNTIL")])
            return [nid], [nid]

        def group():                       # A AND B AND C
            g = [step()]
            while peek() == "AND":
                take("AND")
                g.append(step())
            return g

        def listing():                     # A B C   (AND optional)
            g = [step()]
            while pos < len(tokens) and peek() in (None, "AND", "EACH",
                                                   "APPROVE", "CALL"):
                if peek() == "AND":
                    take("AND")
                g.append(step())
            return g

        def outs(steps):
            return [x for s in steps for x in s[1]]

        def connect(cur, tgt, via, cond, order=False):
            if via:
                for src in outs(cur):
                    for dst in via[0][0]:
                        self.add_edge(src, dst, cond)
                for a, b in zip(via, via[1:]):
                    for src in a[1]:
                        for dst in b[0]:
                            self.add_edge(src, dst)
                cur, cond = [via[-1]], None
            for src in outs(cur):
                for t in tgt:
                    for dst in t[0]:
                        self.add_edge(src, dst, cond, order=order)

        cur = group()
        while pos < len(tokens):
            refuse()
            k = peek()
            if (k == "TO" and pos + 1 < len(tokens)
                    and _kw(tokens[pos + 1]) == "AMONG"):
                pos += 1
                k = "AMONG"
            if k == "AMONG":
                take("AMONG")
                if len(cur) != 1 or len(cur[0][1]) != 1:
                    raise FlowError("AMONG needs exactly one deciding file "
                                    "before it in: " + text)
                cands = listing()
                if len(cands) < 2:
                    raise FlowError("AMONG needs at least two files to "
                                    "choose from in: " + text)
                if any(len(c[0]) != 1 or c[0] != c[1] for c in cands):
                    raise FlowError("AMONG chooses among files, not called "
                                    "paths, in: " + text)
                self._groups += 1
                for c in cands:
                    self.add_edge(cur[0][1][0], c[0][0], None, self._groups)
                if peek() == "BY":
                    take("BY")
                    self.among_by[self._groups] = word("BY")
                cur = cands
            elif k in ("TO", "LINK"):
                take(k)
                tgt, via, cond, other = group(), [], None, None
                while peek() in ("THROUGH", "IF", "ELSE"):
                    if other is not None:
                        raise FlowError("nothing but TO, LINK or AMONG may "
                                        "follow the files after ELSE, in: "
                                        + text)
                    if peek() == "THROUGH":
                        take("THROUGH")
                        via = listing()
                    elif peek() == "IF":
                        take("IF")
                        neg = peek() == "NOT"
                        if neg:
                            take("NOT")
                        cond = [neg, test("IF")]
                    else:
                        if cond is None or other is not None:
                            raise FlowError("ELSE comes once, after an IF, "
                                            "in: " + text)
                        take("ELSE")
                        other = group()
                if k == "LINK" and (cond or via):
                    raise FlowError("LINK only orders two files (the second "
                                    "runs after the first, without its "
                                    "output); it takes no IF or THROUGH")
                if other is not None and via:
                    raise FlowError("ELSE cannot be used with THROUGH in: "
                                    + text)
                connect(cur, tgt, via, cond, order=k == "LINK")
                if other is not None:
                    connect(cur, other, [], [not cond[0], cond[1]])
                    tgt = tgt + other
                cur = tgt
            elif _kw(tokens[pos]) == "ITERATE":
                raise FlowError("ITERATE starts a statement of its own: "
                                "separate it with a comma (1 TO 2, ITERATE "
                                "3 UNTIL ok)")
            else:
                raise FlowError("expected TO, LINK or AMONG but found '%s' "
                                "in: %s" % (tokens[pos], text))
        self.lines.append(norm)

    def order(self):
        """Execution order: every file after all the files that feed it."""
        indeg = {n: 0 for n in self.nodes}
        for e in self.edges:
            indeg[e["dst"]] += 1
        out, left = [], list(self.nodes)
        while left:
            ready = [n for n in left if indeg[n] == 0]
            if not ready:
                raise FlowError("the connections form a loop through: "
                                + ", ".join(left))
            n = ready[0]
            left.remove(n)
            out.append(n)
            for e in self.edges:
                if e["src"] == n:
                    indeg[e["dst"]] -= 1
        return out

    def incoming(self, nid):
        return [e for e in self.edges if e["dst"] == nid]

    def upstream(self, nid):
        """Every file whose output can reach nid, directly or through
        others: exactly the files certain to have run (or been skipped)
        before it."""
        seen, todo = set(), [nid]
        while todo:
            cur = todo.pop()
            for e in self.edges:
                if e["dst"] == cur and e["src"] not in seen:
                    seen.add(e["src"])
                    todo.append(e["src"])
        return seen

    def terminals(self):
        return [n for n in self.nodes
                if not any(e["src"] == n for e in self.edges)]


def parse_iterate(tokens):
    """ITERATE n [UNTIL [NOT] word | key = value]: the whole path runs at
    most n times, each round on the result of the one before, until the
    result meets the condition (as for IF). Returns (n, cond or None)."""
    t = list(tokens[1:])
    if not t or not t[0].isdigit() or not 1 <= int(t[0]) <= 50:
        raise FlowError("ITERATE needs a number of rounds from 1 to 50 "
                        "(ITERATE 5 UNTIL ok)")
    n, t = int(t[0]), t[1:]
    if not t:
        return n, None
    if _kw(t[0]) != "UNTIL":
        raise FlowError("after ITERATE %d comes UNTIL, or nothing" % n)
    t = t[1:]
    neg = bool(t) and _kw(t[0]) == "NOT"
    t = t[1:] if neg else t
    sized, used = size_condition(t)
    if sized and used == len(t):
        return n, (neg, sized)
    word = "".join(t)
    if not word or ("=" not in word and len(t) > 1) or \
            word.startswith("=") or word.endswith("="):
        raise FlowError("ITERATE ... UNTIL takes one word, or key = value")
    return n, (neg, word)


def build_flow(statements, resolve, load=None, calling=()):
    """Statements without any connecting word are a plain sequence.
    load(name) gives the statements of a saved path, for CALL."""
    flow = Flow()
    rest = []
    for st in statements:
        if st and _kw(st[0]) == "ITERATE":
            if flow.iterate:
                raise FlowError("ITERATE is given twice")
            flow.iterate = parse_iterate(st)
            n, cond = flow.iterate
            flow.lines.append(["ITERATE", str(n)] + (
                ["UNTIL"] + (["NOT"] if cond[0] else []) + [cond[1]]
                if cond else []))
        else:
            rest.append(st)
    if flow.iterate and not rest:
        raise FlowError("ITERATE repeats a path; give its files too")
    statements = rest
    words = {_kw(t) for st in statements for t in st} - {None}
    if not words:
        ids = [resolve(t) for st in statements for t in st]
        for nid in ids:
            flow.add_node(nid)
            flow.lines.append([nid])
        if len(set(ids)) != len(ids):
            raise FlowError("a file appears twice in the sequence")
        for x, y in zip(ids, ids[1:]):
            flow.add_edge(x, y)
    elif not words & CONNECTING:
        # a sequence of steps with settings or CALLs: one after another
        joined = []
        for st in statements:
            joined += (["TO"] if joined else []) + list(st)
        flow.statement(joined, resolve, load, calling)
    else:
        for st in statements:
            flow.statement(st, resolve, load, calling)
    if not flow.nodes:
        raise FlowError("no files given")
    for nid, st in flow.steps.items():
        if "until" in st and "retry" not in st:
            raise FlowError("UNTIL needs RETRY n on the same file (%s), to "
                            "bound the number of tries" % nid)
    return flow


def _as_keys(parsed, root, side):
    """A schema contract seen as json(keys): the keys a produced object
    promises (its properties), or those an expected one needs (required)."""
    if not parsed or parsed[0] != "schema":
        return parsed
    schema, err = load_schema(root, parsed[1][0]) if root else (None, "x")
    if err or not isinstance(schema, dict) or schema.get("type") not in (
            None, "object"):
        return None                         # no evidence
    keys = list(schema.get("properties") or {}) if side == "produces" else \
        list(schema.get("required") or [])
    return ("json", keys)


def contract_fits(produces, expects, root=None):
    """None if an output under contract `produces` may go to a step that
    expects `expects`, else the reason it may not. Undeclared or unknown
    contracts give no evidence either way (None)."""
    sp = _as_keys(_parse_contract(produces), root, "produces")
    de = _as_keys(_parse_contract(expects), root, "expects")
    if not (sp and de) or "unknown" in (sp[0], de[0]) or de[0] == "text":
        return None                         # any output is text
    if sp[0] != de[0]:
        return "produces '%s' but the next step expects '%s'" % (produces,
                                                                expects)
    if sp[0] == "json" and de[1] and sp[1]:
        missing = [k for k in de[1] if k not in sp[1]]
        if missing:
            return "produces %s but the next step expects keys %s" % (
                produces, ", ".join(missing))
    return None


def flow_contract_errors(store, flow):
    out = []
    for e in flow.edges:
        if e.get("order") or flow.steps.get(e["src"], {}).get("pick"):
            continue                    # no output, or only one key of it
        src, dst = store.nodes[e["src"]], store.nodes[e["dst"]]
        why = contract_fits(src.produces, dst.expects, store.root)
        if why:
            out.append("contract mismatch %s -> %s: %s %s" % (
                src.id, dst.id, src.id, why))
    return out


def flow_condition_notes(store, flow):
    """IF words that will be looked for in the text of a JSON output
    because they are not among the keys its file promises: often a slip,
    since the word may also occur inside a key or a value."""
    out = []
    for e in flow.edges:
        if not e["cond"]:
            continue
        kind, keys = _parse_contract(store.nodes[e["src"]].produces) or ("", [])
        word = e["cond"][1].split("=", 1)[0].strip()
        if "=" in e["cond"][1] or SIZE_RE.fullmatch(e["cond"][1]):
            continue            # key=value and sizes never search the text
        if kind == "json" and keys and word.casefold() not in (
                k.casefold() for k in keys):
            out.append("IF %s on %s: not one of its JSON keys (%s), so it is "
                       "looked for anywhere in the output text" % (
                           word, e["src"], ", ".join(keys)))
    return out


# -------------------------------------------------------------------- names
NAME_RE = r"[\w\-]+"


def inside(folder, filename):
    """folder / filename, refused unless it stays inside folder: a name from
    the command line or a client never reaches another folder ('..', '/',
    a drive letter)."""
    base = os.path.normpath(os.path.abspath(str(folder)))
    full = os.path.normpath(os.path.join(base, filename))
    if full.startswith(base + os.sep):
        return Path(full)
    die("'%s' would be outside %s" % (filename, folder))
    return None  # die() has exited


def path_file(folder, name, suffix):
    """The file of a path, evaluation or record named NAME: letters, digits,
    '_' and '-' only, inside folder."""
    if not isinstance(name, str) or not re.fullmatch(NAME_RE, name):
        die("path names may contain only letters, digits, '_' and '-'")
    return inside(folder, name + suffix)


# ------------------------------------------------------------------ process
def key_values(items, flag="--set"):
    """KEY=VALUE pairs given on the command line, as a dict: a value that
    reads as JSON (a number, true, a list, an object) is that value, any
    other is text, and an empty value or null is None (removes the key)."""
    out = {}
    for item in items or []:
        key, eq, value = str(item).partition("=")
        key = key.strip()
        if not eq or not re.fullmatch(r"[A-Za-z_][\w.\-]*", key):
            die("%s takes KEY=VALUE, not %s" % (flag, item))
        value = value.strip()
        if value in ("", "null"):
            out[key] = None
            continue
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def kill_tree(pid):
    """Stop a process and what it started: its process group (it was
    started in a session of its own), or taskkill /T on Windows."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                           capture_output=True, timeout=30)
        else:
            import signal
            signal_tree(int(pid), signal.SIGTERM)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass    # already ended, or not ours to stop: nothing more to do


def signal_tree(pid, sig):
    """A signal to a process's group when it leads one (Tawjih starts its
    workers and servers in sessions of their own), else to it alone."""
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, sig)
            return
    except OSError:
        pass        # no group to read: signal the process itself
    os.kill(pid, sig)


def spawn_detached(argv, cwd=None, log=None, env=None):
    """Start a program in a session of its own (a detached process on
    Windows), so it goes on after Tawjih ends; its output goes to log."""
    out = open(log, "ab") if log else subprocess.DEVNULL
    kw = {"stdin": subprocess.DEVNULL, "stdout": out,
          "stderr": subprocess.STDOUT if log else subprocess.DEVNULL,
          "close_fds": True, "cwd": cwd, "env": env}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200   # detached, new group
    else:
        kw["start_new_session"] = True
    try:
        return subprocess.Popen([str(x) for x in argv], **kw)
    finally:
        if log:
            out.close()


def alive(pid):
    """Whether a process still runs."""
    if not pid:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False
    try:                        # an ended child not yet reaped is not alive
        with open("/proc/%d/stat" % int(pid)) as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


# ----------------------------------------------------------------- identity
RECORD_WHO = ("name", "id", "email", "none")


def user_config_dir():
    """The person's own settings folder (not the project's)."""
    base = os.environ.get("XDG_CONFIG_HOME") or (
        os.environ.get("APPDATA") if os.name == "nt" else None) or \
        str(Path.home() / ".config")
    return Path(base) / "tawjih"


def identity_file():
    env = os.environ.get("TAWJIH_IDENTITY")
    return Path(env) if env else user_config_dir() / "identity.json"


def load_identity():
    """The identity set with whoami set: {id, name, email, record}; {} if
    none is set or the file cannot be read."""
    f = identity_file()
    try:
        data = json.loads(f.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _git_name():
    try:
        r = subprocess.run(["git", "config", "--get", "user.name"],
                           capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def _system_name():
    try:
        import getpass
        return getpass.getuser()
    except (OSError, KeyError, ImportError):
        return ""


def first_identity():
    """The identity made the first time this person's records need one: a
    permanent id (u- and eight random hex digits), and the name from git's
    user.name, else the system's user name; no email. Kept in the person's
    settings, said once on standard error. {} when it cannot be written."""
    name, origin = _git_name(), "git"
    if not name:
        name, origin = _system_name(), "system"
    me = {"id": "u-" + os.urandom(4).hex(), "name": name[:100],
          "record": "name", "from": origin,
          "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    f = identity_file()
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(f), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:            # made meanwhile by another process
        return load_identity()
    except OSError:
        return {}
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(json.dumps(me, ensure_ascii=False, indent=2) + "\n")
    print("tawjih: your id is %s, with the name %r from %s; records of "
          "runs, approvals and reviews note them. Change them with "
          "`tawjih whoami set`, or keep names out with `tawjih whoami set "
          "--record id` (or none)." % (me["id"], me["name"], origin),
          file=sys.stderr)
    return me


def who():
    """Who a record notes as having run, approved or reviewed something:
    the person's identity (made by first_identity the first time, or set
    with whoami set), as much of it as its 'record' setting allows (name:
    id and name; id: the id only; email: id, name and email; none:
    nothing). An email is never taken from git or the system. When no
    identity can be kept, the name from git, else the system. None when
    nothing may be recorded."""
    me = load_identity() or first_identity()
    if me:
        mode = me.get("record", "name")
        if mode == "none":
            return None
        out = {"id": me.get("id", "")}
        if mode in ("name", "email") and me.get("name"):
            out["name"] = me["name"]
        if mode == "email" and me.get("email"):
            out["email"] = me["email"]
        return {k: v for k, v in out.items() if v} or None
    name = _git_name()
    if name:
        return {"name": name, "from": "git"}
    name = _system_name()
    return {"name": name, "from": "system"} if name else None


def who_label(by):
    """A short label for a record's 'by': 'Name (id)', 'Name' or 'id'."""
    if not isinstance(by, dict):
        return ""
    name, uid = by.get("name", ""), by.get("id", "")
    return "%s (%s)" % (name, uid) if name and uid else name or uid


__all__ = [
    'NAME_RE', 'inside', 'path_file', 'alive', 'key_values', 'kill_tree', 'signal_tree', 'spawn_detached', 'RECORD_WHO', 'user_config_dir', 'identity_file', 'load_identity',
    'first_identity', 'who', 'who_label',
    'FACE_FILES', 'FACE_SIDES', 'FACE_WORDS', 'HEAD_FILE', 'face_of',
    'parse_iterate',
    'SCHEMA_KEYWORDS', 'SCHEMA_TYPES', '_as_keys', '_same', 'load_schema',
    'schema_errors', 'schema_file', 'schema_problems', 'CONNECTING', 'STEP_KEYS', 'UNSUPPORTED', 'CONTRACT_HELP', 'DESCRIPTION', 'Die', 'EXAMPLE_KEYS', 'EXTRA',
    'FALSE_WORDS', 'Flow', 'FlowError', 'KEYWORDS', 'LEVELS', 'LEVELS_AR',
    'MARK', 'Mapping', 'Node', 'Path', 'SECTIONS', 'SPLITS', 'Store',
    '__version__', '_json_in', '_kw', '_norm_q', '_parse_contract',
    '_validate_contract', 'argparse', 'build_flow', 'condition_holds',
    'conform', 'contextlib', 'contract_fits', 'die', 'difflib',
    'examples_lint', 'flow_condition_notes', 'flow_contract_errors',
    'hashlib', 'io', 'json', 'math', 'os', 'parse_examples',
    'parse_level', 're', 'shlex', 'shutil', 'subprocess', 'sys',
    'textwrap', 'threading', 'time', 'unicodedata', 'urllib', 'uuid',
]

"""tawjih research: looking things up outside this computer, with sources.

    research web QUERY       the web: Wikipedia (no key), SearXNG, Brave or
                             Tavily (with their address or key)
    research papers QUERY    arXiv, Crossref and OpenAlex (no key)
    research fetch URL       one page, as text
    research cite DOI        a reference for a DOI (Crossref)
    research list / show ID  what was looked up, by whom, from where

Three rules hold for every one:

- **Explicit permission.** The project's policy must say allow_web: true
  (`tawjih policy set --allow-web true --yes`), and allow_network must be true.
  The default is false.
- **Sources recorded.** Every lookup is kept in history/research/ (what was
  asked, the addresses of what came back, who asked, when), and
  `tawjih report history` lists it.
- **No private files sent.** What leaves is checked first: a query or a
  URL that carries text of a file tagged private (five words or more in a
  row), its id or its long title, is refused before anything is sent.

Results are only shown, never written to a file; --save REF stages them
for REF's reading side, which a person applies with tawjih stage --apply.

Part of Tawjih. Copyright (c) 2026 Mohammed Khalid Almodiny
SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""

import html
import html.parser
import ipaddress
import json
import os
import re
import secrets
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .core import Store, __version__, die
from .providers import POLICY_FILE, load_policy
from .commands import stage_change
from .router import PRIVATE_TAGS
from .tasks import actor

RESEARCH_SCHEMA = "tawjih.research.v1"
UA = "tawjih/%s (+https://github.com/AlmodinyMk/LLM-tawjih-Model-building)" \
    % __version__
TIMEOUT = 20
MIN_PIECE = 24
URLS = {  # each can be moved with TAWJIH_<NAME>_URL (a mirror, or a test)
    "wikipedia": "https://{lang}.wikipedia.org/w/api.php",
    "arxiv": "https://export.arxiv.org/api/query",
    "crossref": "https://api.crossref.org/works",
    "openalex": "https://api.openalex.org/works",
    "brave": "https://api.search.brave.com/res/v1/web/search",
    "tavily": "https://api.tavily.com/search",
}
SEARCH_ENGINES = ("wikipedia", "searxng", "brave", "tavily")


def url_of(name, **kv):
    return os.environ.get("TAWJIH_%s_URL" % name.upper(),
                          URLS[name]).format(**kv)


# ------------------------------------------------------------ permission
def require_web(root):
    pol = load_policy(root)
    if pol.get("allow_web") is not True:
        die("the project's policy (%s) does not allow looking things up "
            "outside this computer; a person allows it with: tawjih policy "
            "set --allow-web true --yes" % POLICY_FILE)
    if pol["allow_network"] is not True:
        die("the project's policy (%s) has allow_network %s: nothing may "
            "leave this computer" % (POLICY_FILE,
                                     json.dumps(pol["allow_network"])))


def _norm(text):
    return re.sub(r"\s+", " ", text or "").strip().casefold()


GRAM = 5          # words in a row that, found in what leaves, are a leak


def _words(text):
    return re.findall(r"\w+", _norm(text))


def _grams(words):
    return {" ".join(words[i:i + GRAM])
            for i in range(max(0, len(words) - GRAM + 1))}


def private_pieces(st):
    """(file number, set of 5-word runs, ids and long titles) of every file
    tagged private."""
    out = []
    for n in st.nodes.values():
        if not {t.lower() for t in n.tags} & PRIVATE_TAGS:
            continue
        marks = {n.id.casefold()}
        if len(n.title) >= 12:
            marks.add(" ".join(_words(n.title)))
        grams = set()
        for side in ("human", "instructions", "code", "reading"):
            grams |= {g for g in _grams(_words(getattr(n, side, "") or ""))
                      if len(g) >= MIN_PIECE}
        out.append((st.number(n.id), marks, grams))
    return out


def private_leak(st, *texts):
    """The number of a private file whose text (five words or more in a
    row, of 24 characters or more), id or long title is in what would be
    sent, else None."""
    sent = _norm(" ".join(urllib.parse.unquote_plus(str(t)) for t in texts))
    if not sent:
        return None
    words = _words(sent)
    joined = " ".join(words)
    sent_grams = _grams(words)
    for num, marks, grams in private_pieces(st):
        for m in marks:
            if re.search(r"(?<!\w)%s(?!\w)" % re.escape(m), joined):
                return num
        if grams & sent_grams:
            return num
    return None


def guard(st, *texts):
    num = private_leak(st, *texts)
    if num:
        die("refused: what would be sent carries text of %s, a private "
            "file; nothing was sent" % num)


def _local_host(host):
    if os.environ.get("TAWJIH_RESEARCH_ALLOW_LOCAL") == "1":
        return False                          # tests, a local mirror
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False                          # the request will say so
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or \
                ip.is_reserved or ip.is_multicast:
            return True
    return False


def check_url(url):
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        die("research reaches http and https addresses only, not %s" % url)
    if _local_host(u.hostname):
        die("%s is on this computer or its local network: research is for "
            "outside it" % u.hostname)


# ------------------------------------------------------------- requests
def get(url, params=None, headers=None, data=None):
    if params:
        url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
    check_url(url)
    h = {"User-Agent": UA, "Accept": "*/*"}
    h.update(headers or {})
    body = None
    if data is not None:
        body = json.dumps(data).encode()
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            raw = r.read(4 * 1024 * 1024)
            ctype = r.headers.get("Content-Type", "")
            final = r.geturl()
    except urllib.error.HTTPError as e:
        die("%s answered %s %s" % (urllib.parse.urlparse(url).hostname,
                                   e.code, e.reason))
    except (urllib.error.URLError, OSError) as e:
        die("could not reach %s (%s)" % (urllib.parse.urlparse(url).hostname,
                                        getattr(e, "reason", e)))
    m = re.search(r"charset=([\w-]+)", ctype)
    return raw.decode(m.group(1) if m else "utf-8", "replace"), ctype, final


def get_json(url, params=None, headers=None, data=None):
    text, _, _ = get(url, params, headers, data)
    try:
        return json.loads(text)
    except ValueError:
        die("%s did not answer JSON" % urllib.parse.urlparse(url).hostname)


class _Text(html.parser.HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header",
            "form", "aside"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6",
             "tr", "section", "article", "blockquote", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.title, self._in_title = [], 0, "", False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.out.append(data)


def html_text(text):
    p = _Text()
    p.feed(text)
    body = re.sub(r"[ \t\r\f\v]+", " ", "".join(p.out))
    body = re.sub(r"\n\s*\n+", "\n\n", body).strip()
    return p.title.strip(), body


# -------------------------------------------------------------- lookups
def fetch(url, limit=6000):
    text, ctype, final = get(url)
    if "html" in ctype or text.lstrip()[:15].lower().startswith(
            ("<!doctype", "<html")):
        title, body = html_text(text)
    else:
        title, body = "", text
    return {"title": title or final, "url": final,
            "text": body[:limit], "chars": len(body)}


def web(query, engine=None, top=5, lang="en"):
    engine = engine or os.environ.get("TAWJIH_SEARCH") or (
        "searxng" if os.environ.get("SEARXNG_URL") else
        "brave" if os.environ.get("BRAVE_API_KEY") else
        "tavily" if os.environ.get("TAVILY_API_KEY") else "wikipedia")
    if engine == "wikipedia":
        d = get_json(url_of("wikipedia", lang=lang), {
            "action": "query", "list": "search", "srsearch": query,
            "srlimit": top, "format": "json", "utf8": 1})
        base = "https://%s.wikipedia.org/wiki/" % lang
        return engine, [{"title": r["title"],
                         "url": base + urllib.parse.quote(
                             r["title"].replace(" ", "_")),
                         "snippet": html.unescape(re.sub(
                             r"<[^>]+>", "", r.get("snippet", "")))}
                        for r in d.get("query", {}).get("search", [])]
    if engine == "searxng":
        base = os.environ.get("SEARXNG_URL")
        if not base:
            die("searxng needs SEARXNG_URL, the address of your instance")
        d = get_json(base.rstrip("/") + "/search",
                     {"q": query, "format": "json"})
        return engine, [{"title": r.get("title"), "url": r.get("url"),
                         "snippet": r.get("content", "")}
                        for r in d.get("results", [])[:top]]
    if engine == "brave":
        key = os.environ.get("BRAVE_API_KEY")
        if not key:
            die("brave needs BRAVE_API_KEY")
        d = get_json(url_of("brave"), {"q": query, "count": top},
                     {"X-Subscription-Token": key,
                      "Accept": "application/json"})
        return engine, [{"title": r.get("title"), "url": r.get("url"),
                         "snippet": re.sub(r"<[^>]+>", "",
                                           r.get("description", ""))}
                        for r in d.get("web", {}).get("results", [])[:top]]
    if engine == "tavily":
        key = os.environ.get("TAVILY_API_KEY")
        if not key:
            die("tavily needs TAVILY_API_KEY")
        d = get_json(url_of("tavily"), headers={
            "Authorization": "Bearer " + key},
            data={"query": query, "max_results": top})
        return engine, [{"title": r.get("title"), "url": r.get("url"),
                         "snippet": r.get("content", "")}
                        for r in d.get("results", [])[:top]]
    die("engine is one of: " + ", ".join(SEARCH_ENGINES))
    return engine, []


def _arxiv(query, top):
    text, _, _ = get(url_of("arxiv"), {"search_query": "all:" + query,
                                       "max_results": top})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        die("arXiv did not answer Atom")
    out = []
    for e in root.findall("a:entry", ns):
        out.append({
            "title": _norm_space(e.findtext("a:title", "", ns)),
            "authors": [_norm_space(a.findtext("a:name", "", ns))
                        for a in e.findall("a:author", ns)],
            "year": (e.findtext("a:published", "", ns) or "")[:4],
            "url": e.findtext("a:id", "", ns), "source": "arxiv",
            "doi": e.findtext("{http://arxiv.org/schemas/atom}doi", "")})
    return out


def _crossref(query, top):
    d = get_json(url_of("crossref"), {"query": query, "rows": top})
    return [_crossref_item(i) for i in d.get("message", {}).get("items", [])]


def _crossref_item(i):
    year = ""
    for k in ("published-print", "published-online", "issued", "created"):
        parts = (i.get(k) or {}).get("date-parts") or [[None]]
        if parts[0] and parts[0][0]:
            year = str(parts[0][0])
            break
    doi = i.get("DOI", "")
    return {"title": _norm_space(" ".join(i.get("title") or [""])),
            "authors": [" ".join(x for x in (a.get("given"), a.get("family"))
                                 if x) or a.get("name", "")
                        for a in i.get("author", [])],
            "year": year, "doi": doi, "source": "crossref",
            "url": "https://doi.org/" + doi if doi else i.get("URL", ""),
            "venue": " ".join(i.get("container-title") or []),
            "volume": i.get("volume", ""), "issue": i.get("issue", ""),
            "pages": i.get("page", ""), "publisher": i.get("publisher", "")}


def _openalex(query, top):
    d = get_json(url_of("openalex"), {"search": query, "per-page": top})
    out = []
    for w in d.get("results", []):
        doi = (w.get("doi") or "").replace("https://doi.org/", "")
        out.append({"title": w.get("display_name") or w.get("title") or "",
                    "authors": [a.get("author", {}).get("display_name", "")
                                for a in w.get("authorships", [])],
                    "year": str(w.get("publication_year") or ""),
                    "doi": doi, "source": "openalex",
                    "url": "https://doi.org/" + doi if doi else w.get("id"),
                    "cited_by": w.get("cited_by_count")})
    return out


PAPER_SOURCES = {"arxiv": _arxiv, "crossref": _crossref,
                 "openalex": _openalex}


def papers(query, sources=("arxiv", "crossref", "openalex"), top=5):
    out, failed = [], []
    for s in sources:
        try:
            out += PAPER_SOURCES[s](query, top)
        except SystemExit as e:
            failed.append("%s: %s" % (s, e.code))
    seen, kept = set(), []
    for p in out:                              # one paper, one line
        key = (p.get("doi") or "").lower() or _norm(p["title"])
        if key and key not in seen:
            seen.add(key)
            kept.append(p)
    if not kept and failed:
        die("; ".join(failed))
    return kept, failed


def cite(doi):
    doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", doi.strip(),
                 flags=re.I)
    if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        die("not a DOI: %s" % doi)
    d = get_json(url_of("crossref") + "/" + urllib.parse.quote(doi, safe=""))
    return _crossref_item(d.get("message", {}))


def _norm_space(t):
    return re.sub(r"\s+", " ", t or "").strip()


def reference(p):
    """One reference line (author, year, title, venue, DOI)."""
    names = p.get("authors") or []
    who_ = ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")
    bits = ["%s (%s)" % (who_ or "(no author)", p.get("year") or "n.d."),
            (p.get("title") or "").rstrip(".")]
    venue = p.get("venue") or ""
    if p.get("volume"):
        venue += " %s" % p["volume"]
        if p.get("issue"):
            venue += "(%s)" % p["issue"]
    if p.get("pages"):
        venue += ", %s" % p["pages"]
    line = ". ".join(b for b in bits if b) + "."
    if venue.strip():
        line += " " + venue.strip() + "."
    if p.get("doi"):
        line += " https://doi.org/" + p["doi"]
    elif p.get("url"):
        line += " " + p["url"]
    return line


def bibtex(p):
    first = (p.get("authors") or ["anon"])[0].split()[-1:] or ["anon"]
    key = re.sub(r"\W", "", first[0].lower()) + (p.get("year") or "")
    fields = [("title", p.get("title")), ("author", " and ".join(
        p.get("authors") or [])), ("year", p.get("year")),
        ("journal", p.get("venue")), ("volume", p.get("volume")),
        ("number", p.get("issue")), ("pages", p.get("pages")),
        ("doi", p.get("doi")), ("url", p.get("url"))]
    body = ",\n".join("  %s = {%s}" % (k, v) for k, v in fields if v)
    return "@article{%s,\n%s\n}" % (key or "ref", body)


# -------------------------------------------------------------- records
def record(root, kind, asked, sources, **extra):
    d = root / "history" / "research"
    d.mkdir(parents=True, exist_ok=True)
    rid = "R-%s-%s" % (time.strftime("%Y%m%d-%H%M%S"), secrets.token_hex(2))
    rec = {"schema": RESEARCH_SCHEMA, "id": rid, "kind": kind,
           "asked": asked, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "by": actor(), "sources": sources}
    rec.update(extra)
    (d / (rid + ".json")).write_text(json.dumps(rec, ensure_ascii=False,
                                                indent=2), encoding="utf-8")
    return rid


def research_records(root):
    d = Path(root) / "history" / "research"
    out = []
    for f in sorted(d.glob("R-*.json")) if d.is_dir() else []:
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except ValueError:
            pass                        # a broken record is left out
    return out


def research_events(root):
    return [{"time": r.get("at"), "kind": "research",
             "name": "%s %s" % (r.get("kind"), r.get("asked")),
             "status": r.get("status", "ok"), "by": r.get("by"),
             "ref": r.get("id"),
             "details": {"sources": [s.get("url") for s in r.get("sources",
                                                                 [])][:20]}}
            for r in research_records(root)]


def _save(st, ref, text, why):
    n = st.nodes[st.resolve(ref)]
    base = (n.reading or "").rstrip()
    f = stage_change(st, n, "reading", (base + "\n\n" if base else "") +
                     text.rstrip() + "\n", why)
    print("staged for the reading side of %s (%s); a person applies it "
          "with: tawjih stage --apply %s" % (st.number(n.id), f.name,
                                            st.number(n.id)))


# ------------------------------------------------------------------ CLI
def cmd_research(a):
    st = Store(a.project)
    root = st.root
    if a.action == "list":
        for r in research_records(root)[-(a.top or 30):]:
            print("%s  %-6s  %s  (%d sources)" % (
                r["id"], r["kind"], r["asked"], len(r.get("sources", []))))
        return 0
    if a.action == "show":
        rid = (a.words or [""])[0]
        for r in research_records(root):
            if r["id"] == rid:
                print(json.dumps(r, ensure_ascii=False, indent=2))
                return 0
        die("no research record %s (research list)" % rid)
    asked = " ".join(a.words).strip()
    if not asked:
        die("research %s needs %s" % (a.action, {
            "fetch": "a URL", "cite": "a DOI"}.get(a.action, "a query")))
    require_web(root)
    guard(st, asked)
    top = a.top or 5
    text = saved = ""
    if a.action == "fetch":
        page = fetch(asked, a.max)
        srcs = [{"title": page["title"], "url": page["url"]}]
        rid = record(root, "fetch", asked, srcs, chars=page["chars"])
        text = "# %s\n%s\n\n%s%s" % (page["title"], page["url"], page["text"],
                                     "\n\n[... %d more characters]" % (
                                         page["chars"] - len(page["text"]))
                                     if page["chars"] > len(page["text"])
                                     else "")
        saved = "## %s\nSource: %s (%s)\n\n%s" % (
            page["title"], page["url"], time.strftime("%Y-%m-%d"),
            page["text"])
    elif a.action == "web":
        engine, hits = web(asked, a.engine, top, a.lang)
        srcs = [{"title": h["title"], "url": h["url"]} for h in hits]
        rid = record(root, "web", asked, srcs, engine=engine)
        text = "\n".join("%d. %s\n   %s\n   %s" % (i, h["title"], h["url"],
                                                  _norm_space(h["snippet"])
                                                  [:300])
                         for i, h in enumerate(hits, 1)) or "nothing found"
        saved = "## Web: %s (%s, %s)\n\n" % (asked, engine,
                                             time.strftime("%Y-%m-%d")) + \
            "\n".join("- [%s](%s)" % (h["title"], h["url"]) for h in hits)
    elif a.action == "papers":
        srcs_ = tuple(a.source) if a.source else ("arxiv", "crossref",
                                                  "openalex")
        found, failed = papers(asked, srcs_, top)
        srcs = [{"title": p["title"], "url": p["url"], "doi": p.get("doi"),
                 "source": p["source"]} for p in found]
        rid = record(root, "papers", asked, srcs, failed=failed)
        text = "\n".join("%d. %s\n   [%s]" % (i, reference(p), p["source"])
                         for i, p in enumerate(found, 1)) or "nothing found"
        if failed:
            text += "\n(not reached: %s)" % "; ".join(failed)
        saved = "## References: %s\n\n" % asked + "\n".join(
            "- " + reference(p) for p in found)
    elif a.action == "cite":
        p = cite(asked)
        srcs = [{"title": p["title"], "url": p["url"], "doi": p["doi"]}]
        rid = record(root, "cite", asked, srcs)
        text = reference(p) + "\n\n" + bibtex(p)
        saved = "- " + reference(p)
    print(text)
    print("\n(recorded as %s)" % rid)
    if a.save:
        _save(st, a.save, saved, "research %s: %s (%s)" % (a.action, asked,
                                                          rid))
    return 0


def add_research_parser(sub):
    s = sub.add_parser(
        "research", aliases=["بحث"],
        help="look things up outside this computer (the web, papers, a "
        "page, a DOI) with the policy's allow_web; sources are recorded; "
        "private files are never sent")
    s.add_argument("action", choices=["web", "papers", "fetch", "cite",
                                      "list", "show"])
    s.add_argument("words", nargs="*", metavar="QUERY|URL|DOI|ID")
    s.add_argument("--engine", choices=SEARCH_ENGINES,
                   help="web: default the first set up of SEARXNG_URL, "
                   "BRAVE_API_KEY, TAVILY_API_KEY, else Wikipedia")
    s.add_argument("--lang", default="en", help="web with Wikipedia: its "
                   "language (en, ar ...)")
    s.add_argument("--source", action="append",
                   choices=sorted(PAPER_SOURCES),
                   help="papers: only these (repeat)")
    s.add_argument("--top", type=int, help="results (default 5)")
    s.add_argument("--max", type=int, default=6000,
                   help="fetch: characters shown (default 6000)")
    s.add_argument("--save", metavar="REF",
                   help="stage the result for REF's reading side")
    s.set_defaults(fn=cmd_research)


__all__ = ["SEARCH_ENGINES", "PAPER_SOURCES", "RESEARCH_SCHEMA", "add_research_parser",
           "bibtex", "check_url", "cite", "cmd_research", "fetch", "guard",
           "html_text", "papers", "private_leak", "record", "reference",
           "require_web", "research_events", "research_records", "web"]

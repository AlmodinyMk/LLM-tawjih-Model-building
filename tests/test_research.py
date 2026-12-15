"""tawjih task, research and mcpc, and the assistant's use of them: no real
network; a stand-in server answers as Wikipedia, arXiv, Crossref, OpenAlex
and a web page would."""

import json
import os
import sys
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from test_tawjih import Base, tawjih

from tawjihlib import assistant as A
from tawjihlib.cli import _rerun

ATOM = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2401.00001</id><title>Trees of
 knowledge</title><published>2024-01-01T00:00:00Z</published>
<author><name>A. Writer</name></author></entry></feed>"""
CROSSREF_ITEM = {"DOI": "10.1234/abc", "title": ["Hierarchical files"],
                 "author": [{"given": "Mohammed", "family": "Almodiny"}],
                 "issued": {"date-parts": [[2026]]},
                 "container-title": ["Journal of Trees"], "volume": "3",
                 "issue": "2", "page": "10-20"}
SEEN = []


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(
            body).encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        SEEN.append(self.path)
        if u.path == "/wiki":
            self._send({"query": {"search": [
                {"title": "Knowledge tree", "snippet": "a <b>tree</b>"}]}})
        elif u.path == "/arxiv":
            self._send(ATOM, "application/atom+xml")
        elif u.path == "/crossref/10.1234%2Fabc":
            self._send({"message": CROSSREF_ITEM})
        elif u.path == "/crossref":
            self._send({"message": {"items": [CROSSREF_ITEM]}})
        elif u.path == "/openalex":
            self._send({"results": [{"display_name": "Hierarchical files",
                                     "doi": "https://doi.org/10.1234/abc",
                                     "publication_year": 2026}]})
        elif u.path == "/page":
            self._send("<html><head><title>A page</title><script>x()"
                       "</script></head><body><p>Hello <b>world</b>.</p>"
                       "</body></html>", "text/html")
        else:
            self.send_response(404)
            self.end_headers()
        del q


class Outside(Base):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), Stub)
        cls.base = "http://127.0.0.1:%d" % cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.env = {"TAWJIH_RESEARCH_ALLOW_LOCAL": "1",
                   "TAWJIH_WIKIPEDIA_URL": cls.base + "/wiki",
                   "TAWJIH_ARXIV_URL": cls.base + "/arxiv",
                   "TAWJIH_CROSSREF_URL": cls.base + "/crossref",
                   "TAWJIH_OPENALEX_URL": cls.base + "/openalex",
                   "TAWJIH_SEARCH": "wikipedia"}
        cls.old = {k: os.environ.get(k) for k in cls.env}
        os.environ.update(cls.env)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        for k, v in cls.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def setUp(self):
        super().setUp()
        self.cli("new", "Chapter one")
        self.cli("new", "Diary", "--parent", "1")
        SEEN.clear()

    def allow(self):
        self.cli("policy", "set", "--allow-web", "true", "--yes")


class TestTasks(Base):
    def test_life_of_a_task(self):
        self.cli("new", "Chapter one")
        out = self.cli("task", "add", "Edit the opening", "--ref", "1",
                       "--priority", "high", "--due", "2000-01-01")[1]
        self.assertIn("T1", out)
        self.cli("task", "add", "Find sources")
        self.cli("task", "start", "T1", "--note", "begun")
        self.cli("task", "done", "2")
        out = self.cli("task", "list")[1]
        self.assertIn("late", out)
        self.assertNotIn("Find sources", out)
        self.assertIn("Find sources", self.cli("task", "list", "--all")[1])
        data = json.loads((self.root / "tasks.json").read_text("utf-8"))
        t1 = data["tasks"][0]
        self.assertEqual(t1["status"], "doing")
        self.assertEqual([h["action"] for h in t1["history"]],
                         ["add", "start"])
        self.assertIn("## Late", self.cli("task", "report")[1])
        hist = self.cli("report", "history", "--format", "json")[1]
        self.assertIn("T1 start", hist)
        self.assertEqual(self.cli("task", "rm", "T2")[0], 1)
        self.cli("task", "rm", "T2", "--yes")
        self.assertNotIn("Find sources",
                         self.cli("task", "list", "--all")[1])


class TestResearch(Outside):
    def test_off_until_a_person_allows_it(self):
        code, out, err = self.cli("research", "web", "trees")
        self.assertEqual(code, 1)
        self.assertIn("allow-web", err)
        self.assertEqual(SEEN, [])
        self.assertEqual(self.cli("policy", "set", "--allow-web", "true")[0],
                         1)                         # loosening needs --yes

    def test_network_off_wins(self):
        self.allow()
        self.cli("policy", "set", "--allow-network", "local")
        code, _, err = self.cli("research", "web", "trees")
        self.assertEqual(code, 1)
        self.assertIn("allow_network", err)

    def test_web_papers_fetch_cite_recorded(self):
        self.allow()
        out = self.cli("research", "web", "trees")[1]
        self.assertIn("Knowledge tree", out)
        self.assertIn("wikipedia.org/wiki/Knowledge_tree", out)
        out = self.cli("research", "papers", "hierarchical files")[1]
        self.assertIn("Trees of knowledge", out)
        self.assertEqual(out.count("Hierarchical files"), 1)  # one DOI
        out = self.cli("research", "fetch", self.base + "/page")[1]
        self.assertIn("Hello world.", out)
        self.assertNotIn("x()", out)
        out = self.cli("research", "cite", "doi:10.1234/abc")[1]
        self.assertIn("Mohammed Almodiny (2026). Hierarchical files. Journal of "
                      "Trees 3(2), 10-20. https://doi.org/10.1234/abc", out)
        self.assertIn("@article{almodiny2026", out)
        recs = list((self.root / "history" / "research").glob("R-*.json"))
        self.assertEqual(len(recs), 4)
        kinds = {json.loads(f.read_text("utf-8"))["kind"] for f in recs}
        self.assertEqual(kinds, {"web", "papers", "fetch", "cite"})
        self.assertIn("4 sources" if False else "papers",
                      self.cli("research", "list")[1])
        self.assertIn("research", self.cli("report", "history", "--format",
                                           "json")[1])

    def test_private_text_is_never_sent(self):
        self.allow()
        self.fill("1.1", human="My secret plan is to finish the novel by "
                  "the end of winter.")
        self.cli("tag", "1.1", "private")
        code, _, err = self.cli("research", "web", "secret plan is to finish "
                                "the novel by the end of winter please")
        self.assertEqual(code, 1)
        self.assertIn("private", err)
        st = tawjih.Store(self.dir)
        nid = st.resolve("1.1")
        self.assertEqual(self.cli("research", "fetch", self.base + "/page?x="
                                  + nid)[0], 1)
        self.assertEqual(SEEN, [])
        self.assertEqual(self.cli("research", "web", "winter novels")[0], 0)

    def test_only_outside_addresses(self):
        self.allow()
        os.environ.pop("TAWJIH_RESEARCH_ALLOW_LOCAL")
        try:
            code, _, err = self.cli("research", "fetch", self.base + "/page")
            self.assertEqual(code, 1)
            self.assertIn("outside", err)
            code, _, err = self.cli("research", "fetch", "file:///etc/passwd")
            self.assertEqual(code, 1)
        finally:
            os.environ["TAWJIH_RESEARCH_ALLOW_LOCAL"] = "1"

    def test_save_is_staged(self):
        self.allow()
        self.cli("research", "cite", "10.1234/abc", "--save", "1")
        f = next((self.root / "stage").glob("*.reading.json"))
        self.assertIn("Hierarchical files", json.loads(
            f.read_text("utf-8"))["text"])


class TestMcpClient(Outside):
    def test_tawjih_as_client_of_tawjih(self):
        tj = str(Path(tawjih.__file__).resolve())
        self.cli("mcpc", "add", "tw", "--tool", "tawjih_tree", "--",
                 sys.executable, tj, "-p", self.dir, "mcp")
        code, _, err = self.cli("mcpc", "call", "tw", "tawjih_tree")
        self.assertEqual(code, 1)
        self.assertIn("allow-mcp", err)
        self.cli("policy", "set", "--allow-mcp", "true", "--yes")
        out = self.cli("mcpc", "tools", "tw")[1]
        self.assertIn("tawjih_tree", out)
        self.assertNotIn("tawjih_show", out)
        code, out, _ = self.cli("mcpc", "call", "tw", "tawjih_tree")
        self.assertEqual(code, 0)
        self.assertIn("Chapter one", out)
        self.assertEqual(self.cli("mcpc", "call", "tw", "tawjih_show",
                                  "ref=1")[0], 1)
        rec = json.loads(next((self.root / "history" / "research").glob(
            "R-*.json")).read_text("utf-8"))
        self.assertEqual(rec["kind"], "mcp")
        self.fill("1.1", human="A private line that is long enough to see.")
        self.cli("tag", "1.1", "private")
        code, _, err = self.cli("mcpc", "call", "tw", "tawjih_tree",
                                "branch=A private line that is long enough")
        self.assertEqual(code, 1)
        self.assertIn("private", err)


class TestAssistantScope(Outside):
    def setUp(self):
        super().setUp()
        self.runner = A.captured(_rerun)

    def tool(self, *args):
        return A.run_tool(self.root, list(args), self.runner)

    def test_tasks_reports_reviews_setup(self):
        self.assertEqual(self.tool("task", "add", "Edit", "--ref", "1")[0], 0)
        self.assertEqual(self.tool("task", "done", "T1")[0], 0)
        self.assertEqual(self.tool("task", "rm", "T1", "--yes")[0], 2)
        self.assertEqual(self.tool("review")[0], 0)
        self.assertEqual(self.tool("review", "--ok", "1")[0], 2)
        self.assertEqual(self.tool("doctor")[0], 0)
        self.assertEqual(self.tool("provider", "list")[0], 0)
        self.assertEqual(self.tool("provider", "rm", "x")[0], 2)
        self.assertEqual(self.tool("policy", "set", "--allow-web",
                                   "true")[0], 2)
        self.assertEqual(self.tool("schedule")[0], 0)
        self.assertEqual(self.tool("schedule", "p", "--every", "1h")[0], 2)

    def test_research_follows_the_policy(self):
        code, out = self.tool("research", "web", "trees")
        self.assertNotEqual(code, 0)
        self.assertIn("allow-web", out)
        self.allow()
        code, out = self.tool("research", "web", "trees")
        self.assertEqual(code, 0, out)
        self.assertIn("Knowledge tree", out)
        rec = json.loads(next((self.root / "history" / "research").glob(
            "R-*.json")).read_text("utf-8"))
        self.assertTrue(rec["sources"])
        self.assertEqual(self.tool("mcpc", "add", "x", "--", "sh")[0], 2)

    def test_do_statements_checked_one_by_one(self):
        code, out = self.tool("do", 'CREATE "Notes" UNDER 1')
        self.assertEqual(code, 0, out)
        self.assertIn("nothing was run", out)
        code, out = self.tool("do", 'CREATE "Notes" UNDER 1', "--run")
        self.assertEqual(code, 0, out)
        self.assertIn("Notes", self.cli("tree")[1])
        code, out = self.tool("do", "DELETE 1.1", "--run")
        self.assertEqual(code, 2)
        self.assertIn("person", out)


if __name__ == "__main__":
    unittest.main()

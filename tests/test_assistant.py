"""tawjih assist: the allowlist, staged writing, the built-in assistant and
the Agent Zero Lite plugin."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from test_tawjih import Base, tawjih

from tawjihlib import assistant as A
from tawjihlib.cli import _rerun


class Assist(Base):
    def setUp(self):
        super().setUp()
        self.cli("new", "Chapter one")
        self.cli("new", "Notes", "--parent", "1")
        self.runner = A.captured(_rerun)

    def tool(self, *args):
        return A.run_tool(self.root, list(args), self.runner)


class TestAllowlist(Assist):
    def test_reading_and_managing_pass(self):
        code, out = self.tool("tree")
        self.assertEqual(code, 0)
        self.assertIn("Chapter one", out)
        code, out = self.tool("new", "Draft")
        self.assertEqual(code, 0)
        self.assertIn("Draft", self.tool("tree")[1])
        code, _ = self.tool("rename", "2", "Second draft")
        self.assertEqual(code, 0)

    def test_refused(self):
        for args in (["run", "1"], ["policy"], ["provider"], ["hw", "probe"],
                     ["ctl", "stop"], ["accept", "x"], ["rm", "1"],
                     ["stage", "--apply"], ["move", "1.1", "--yes"],
                     ["show", "1", "--type", "machine"], ["show", "1",
                                                          "--raw"],
                     ["edit", "1", "--side", "code", "--ask", "x"],
                     ["edit", "1", "--side", "instructions"],
                     ["ingest", "a.pdf", "-o", "/tmp/x.md"],
                     ["tree", "--backend", "x"], ["report", "audit"],
                     ["report"], ["show"], ["tree", "-p", "/"], [], "tree",
                     [1, 2]):
            code, out = A.run_tool(self.root, args, self.runner)
            self.assertEqual(code, 2, args)
            self.assertTrue(out.startswith("refused:"), (args, out))

    def test_edit_is_always_staged(self):
        st = tawjih.Store(self.dir)
        self.assertEqual(A.check_args(st, ["edit", "1", "--side", "human",
                                           "--ask", "x"])[-1], "--stage")
        args = A.check_args(st, ["show", "1"])
        self.assertIn("human", args)
        self.assertNotIn("machine", args)

    def test_private_file_kept_from_an_outside_model(self):
        self.cli("tag", "1.1", "private")
        st = tawjih.Store(self.dir)
        self.assertEqual(A.check_args(st, ["show", "1"])[0], "show")
        with self.assertRaises(A.Refused):
            A.check_args(st, ["show", "1.1"], tier="cloud")
        self.assertEqual(A.check_args(st, ["show", "1.1"], tier="local")[0],
                         "show")


class TestPropose(Assist):
    def test_staged_not_written(self):
        code, out = self.tool("propose", "1", "--side", "human", "--text",
                              "A gentle opening.", "--why", "clearer")
        self.assertEqual(code, 0, out)
        st = tawjih.Store(self.dir)
        n = st.nodes[st.resolve("1")]
        self.assertNotIn("gentle", n.human)
        f = self.root / "stage" / ("%s.human.json" % n.id)
        d = json.loads(f.read_text(encoding="utf-8"))
        self.assertEqual(d["text"], "A gentle opening.\n")
        self.assertIn("assistant", d["why"])
        self.cli("stage", "--apply", "1")
        self.assertIn("gentle", tawjih.Store(self.dir).nodes[n.id].human)

    def test_reading_side_and_arabic_name(self):
        code, _ = self.tool("propose", "1", "--side", "علمي", "--text", "نص")
        self.assertEqual(code, 0)
        self.assertTrue(list((self.root / "stage").glob("*.reading.json")))

    def test_no_machine_side(self):
        code, out = self.tool("propose", "1", "--side", "code", "--text", "x")
        self.assertEqual(code, 2)


class TestBuiltin(Assist):
    def test_loop_calls_the_tool_then_answers(self):
        replies = ['{"tawjih": ["tree"]}',
                   ('I will propose: {"tawjih": ["propose", "1", "--side", '
                    '"human", "--text", "Opening.", "--why", "asked"]}'),
                   '{"answer": "Staged an opening for 1."}']
        bot = A.Assistant(self.root, self.runner, backend="fake",
                          ask=lambda p: replies.pop(0))
        seen = []
        out = bot.ask("write an opening for chapter one", show=seen.append)
        self.assertEqual(out, "Staged an opening for 1.")
        self.assertEqual(len(seen), 2)
        rec = json.loads(bot.file.read_text(encoding="utf-8"))
        self.assertEqual(rec["schema"], A.ASSIST_SCHEMA)
        calls = rec["messages"][0]["calls"]
        self.assertEqual([c["code"] for c in calls], [0, 0])
        self.assertIn("Chapter one", calls[0]["output"])

    def test_refusal_goes_back_to_the_model(self):
        prompts = []
        replies = ['{"tawjih": ["run", "1"]}', '{"answer": "I cannot run."}']

        def ask(p):
            prompts.append(p)
            return replies.pop(0)
        bot = A.Assistant(self.root, self.runner, backend="fake", ask=ask)
        self.assertEqual(bot.ask("run it"), "I cannot run.")
        self.assertIn("refused", prompts[1])

    def test_turns_capped_and_repeats_stopped(self):
        bot = A.Assistant(self.root, self.runner, backend="fake",
                          ask=lambda p: '{"tawjih": ["tree"]}')
        self.assertIn("same call", bot.ask("loop"))
        n = [0]

        def ask(p):
            n[0] += 1
            return '{"tawjih": ["search", "w%d"]}' % n[0]
        bot = A.Assistant(self.root, self.runner, backend="fake", ask=ask)
        self.assertIn("max_agent_turns", bot.ask("loop"))
        self.assertEqual(n[0], bot.turns)

    def test_plain_text_is_an_answer(self):
        bot = A.Assistant(self.root, self.runner, backend="fake",
                          ask=lambda p: "مرحباً")
        self.assertEqual(bot.ask("hi"), "مرحباً")

    def test_cli_one_message_with_the_fake_provider(self):
        self.replies[:] = ['{"tawjih": ["tree"]}', '{"answer": "Two files."}']
        out = self.cli("assist", "--backend", "fake", "how", "many")[1]
        self.assertIn("Two files.", out)
        self.assertIn("· tawjih tree", out)
        out = self.cli("assist", "history")[1]
        self.assertIn("1 messages, 1 calls", out)

    def test_cli_tool(self):
        code, out, _ = self.cli("assist", "tool", "--", "run", "1")
        self.assertEqual(code, 2)
        self.assertIn("refused", out)


class TestA0Plugin(Assist):
    def setUp(self):
        super().setUp()
        self.home = tempfile.mkdtemp(prefix="a0home-")
        self.old = os.environ.get("A0LITE_HOME")
        os.environ["A0LITE_HOME"] = self.home

    def tearDown(self):
        if self.old is None:
            os.environ.pop("A0LITE_HOME", None)
        else:
            os.environ["A0LITE_HOME"] = self.old
        super().tearDown()

    def test_install_for_this_project_only(self):
        out = self.cli("assist", "install")[1]
        d = A.a0_plugin_dir(self.root)
        self.assertIn(str(d), out)
        self.assertTrue(str(d).startswith(self.home))
        rel = Path(self.root).resolve()
        self.assertIn(str(rel.relative_to(rel.anchor)), str(d))
        meta = json.loads((d / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["name"], "tawjih/assistant")
        code = (d / "extensions" / "tawjih.py").read_text(encoding="utf-8")
        compile(code, "tawjih.py", "exec")
        self.assertIn('TAWJIH_ASSIST") == "1"', code)
        self.assertIn(repr(sys.executable), code)
        self.assertIn('"assist", "tool"', code)
        self.cli("assist", "uninstall")
        self.assertFalse(d.exists())

    def test_rules(self):
        out = self.cli("assist", "rules")[1]
        self.assertIn("propose", out)
        self.assertIn("stage --apply", out)

    @unittest.skipIf(os.name == "nt", "A0 Lite does not run on Windows")
    def test_a_copy_named_by_tawjih_a0lite(self):
        d = Path(self.home) / "a0lite"
        d.mkdir()
        (d / "__main__.py").write_text("", encoding="utf-8")
        old = os.environ.get("TAWJIH_A0LITE")
        os.environ["TAWJIH_A0LITE"] = str(d)
        try:
            cmd = A.a0_command()
            if sys.version_info >= (3, 12):
                self.assertEqual(cmd, [sys.executable, str(d / "__main__.py")])
            else:
                self.assertIsNone(cmd)
        finally:
            if old is None:
                os.environ.pop("TAWJIH_A0LITE")
            else:
                os.environ["TAWJIH_A0LITE"] = old

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_no_a0lite_on_windows(self):
        self.assertIsNone(A.a0_command())


if __name__ == "__main__":
    unittest.main()

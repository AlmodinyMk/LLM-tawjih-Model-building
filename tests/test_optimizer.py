"""Tests for `tawjih optimize` (tawjihlib/optimizer.py): the split, the
candidates, the measurement through a stand-in model, the recommendation,
and the approval that stages and never writes."""

import json
import unittest

from test_tawjih import Base, tawjih

CASES = [("I love it", "positive"), ("This is awful", "negative"),
         ("Great job", "positive"), ("Terrible service", "negative"),
         ("Wonderful day", "positive"), ("I hate waiting", "negative"),
         ("Great food", "positive"), ("Awful noise", "negative")]
POSITIVE = ("love", "great", "wonderful")


def chatty(prompt):
    """A stand-in model: says one word only when told to, else a sentence;
    asked for a rewrite, it writes instructions that ask for one word."""
    if prompt.startswith("You improve the instructions"):
        return "```\nClassify the sentiment. Answer with one word only: " \
               "positive or negative.\n```"
    text = prompt.rsplit("# Input\n", 1)[-1].lower()
    label = "positive" if any(w in text for w in POSITIVE) else "negative"
    if "## Output" in prompt or "one word only" in prompt:
        return label
    return "The sentiment here is %s." % label


class TestOptimize(Base):
    def setUp(self):
        super().setUp()
        self.cli("new", "Sentiment")
        self.nid = self.fill("1", instructions="Classify the sentiment of the "
                             "text.\n")
        self.cases = self.root / "cases.jsonl"
        self.write_cases(CASES)

    def write_cases(self, rows):
        self.cases.write_text("\n".join(json.dumps(
            {"input": i, "expect": e, "match": "equals"}) for i, e in rows),
            encoding="utf-8")

    def run_opt(self, **kw):
        kw.setdefault("execute", True)
        kw.setdefault("answer", chatty)
        return tawjih.run_prompt_optimization(self.root, "1", self.cases,
                                              **kw)

    def test_split_is_fixed_and_keeps_train(self):
        cases = [{"name": "c%d" % k, "input": k, "expect": k}
                 for k in range(10)]
        a = tawjih.split_cases(cases, 0.3)
        b = tawjih.split_cases(cases, 0.3)
        self.assertEqual(a, b)
        self.assertEqual((len(a[0]), len(a[1])), (7, 3))
        self.assertNotEqual(tawjih.split_cases(cases, 0.3, "other")[1], a[1])
        self.assertEqual(tawjih.split_cases(cases[:3], 0.3)[1], [])

    def test_plan_asks_nothing_and_writes_nothing(self):
        code, out, err = self.cli("optimize", "run", "1", "--cases",
                                  str(self.cases))
        self.assertEqual(code, 0, err)
        self.assertIn("planned", out)
        self.assertIn("baseline, constraints, examples, model-1, model-2",
                      out)
        self.assertEqual(self.prompts, [])
        self.assertFalse(tawjih.optimize_dir(self.root).exists())

    def test_run_recommends_and_never_writes(self):
        rec, f = self.run_opt()
        self.assertEqual(rec["status"], "pending")
        base = rec["candidates"][0]
        self.assertEqual(base["id"], "baseline")
        self.assertEqual(base["train"]["passed"], 0)
        ids = [c["id"] for c in rec["candidates"]]
        self.assertIn("constraints", ids)
        self.assertIn("model-1", ids)
        rec_c = next(c for c in rec["candidates"]
                     if c["id"] == rec["recommended"])
        self.assertGreater(rec_c["delta_train"], 0)
        self.assertGreaterEqual(rec_c["delta_holdout"], 0)
        # the file is unchanged, and the run is recorded
        st = self.store()
        self.assertEqual(st.nodes[self.nid].instructions.strip(),
                         "Classify the sentiment of the text.")
        self.assertTrue(f.is_file())
        self.assertIn(rec["id"], (f.parent / "log.md").read_text("utf-8"))

    def test_examples_come_from_train_only(self):
        rec, _ = self.run_opt(propose=0)
        ex = next(c for c in rec["candidates"] if c["id"] == "examples")
        held = set(rec["split"]["holdout_cases"])
        by_name = {"case %d" % (k + 1): CASES[k][0] for k in range(len(CASES))}
        for name in held:
            self.assertNotIn(by_name[name], ex["text"])

    def test_proposer_never_sees_holdout(self):
        seen = []

        def spy(prompt):
            if prompt.startswith("You improve"):
                seen.append(prompt)
            return chatty(prompt)
        rec, _ = self.run_opt(answer=spy, propose=1)
        self.assertEqual(len(seen), 1)
        held = rec["split"]["holdout_cases"]
        for k, (text, _) in enumerate(CASES):
            if "case %d" % (k + 1) in held:
                self.assertNotIn(text, seen[0])

    def test_few_cases_note_and_no_examples(self):
        self.write_cases(CASES[:3])
        rec, _ = self.run_opt(propose=0)
        self.assertEqual(rec["split"]["holdout_cases"], [])
        self.assertTrue(any("no cases held out" in n for n in rec["notes"]))
        self.assertNotIn("examples", [c["id"] for c in rec["candidates"]])

    def test_arabic_instructions_get_arabic_constraints(self):
        self.fill("1", instructions="صنّف المشاعر في النص.\n")
        rec, _ = self.run_opt(execute=False, propose=0)
        cands = tawjih.mechanical_candidates("صنّف المشاعر في النص.\n", [],
                                             False)
        self.assertIn("## الإخراج", cands[0][2])
        self.assertEqual(rec["status"], "planned")

    def test_approve_stages_then_stage_apply_writes(self):
        rec, _ = self.run_opt()
        code, out, err = self.cli("optimize", "approve", rec["id"])
        self.assertEqual(code, 0, err)
        self.assertIn("staged", out)
        st = self.store()
        self.assertEqual(st.nodes[self.nid].instructions.strip(),
                         "Classify the sentiment of the text.")
        again = json.loads((tawjih.optimize_dir(self.root) /
                            ("%s.json" % rec["id"])).read_text("utf-8"))
        self.assertEqual(again["status"], "staged")
        self.assertEqual(again["decision"]["candidate"], rec["recommended"])
        code, out, err = self.cli("stage", "--apply")
        self.assertEqual(code, 0, err)
        chosen = next(c for c in rec["candidates"]
                      if c["id"] == rec["recommended"])
        self.assertEqual(self.store().nodes[self.nid].instructions.strip(),
                         chosen["text"].strip())
        # a decided run cannot be decided again
        code, out, err = self.cli("optimize", "reject", rec["id"])
        self.assertNotEqual(code, 0)

    def test_approve_refuses_changed_or_locked(self):
        rec, _ = self.run_opt()
        self.cli("lock", "1")
        code, _, err = self.cli("optimize", "اعتمد", rec["id"])
        self.assertNotEqual(code, 0)
        self.assertIn("locked", err)
        self.cli("unlock", "1")
        self.fill("1", instructions="Something else.\n")
        code, _, err = self.cli("optimize", "approve", rec["id"])
        self.assertNotEqual(code, 0)
        self.assertIn("changed since run", err)

    def test_reject_records_and_stages_nothing(self):
        rec, _ = self.run_opt()
        code, out, err = self.cli("optimize", "ارفض", rec["id"])
        self.assertEqual(code, 0, err)
        self.assertFalse((self.root / "stage").exists())
        code, out, _ = self.cli("optimize", "list")
        self.assertIn("rejected", out)

    def test_private_file_strict_policy_refuses(self):
        st = self.store()
        n = st.nodes[self.nid]
        n.tags = ["private"]
        st.save(n)
        (self.root / "tawjih.policy.json").write_text(
            json.dumps({"sandbox_isolation": "strict"}), encoding="utf-8")
        code, _, err = self.cli("optimize", "run", "1", "--cases",
                                str(self.cases))
        self.assertNotEqual(code, 0)
        self.assertIn("strict", err)

    def test_max_calls_stops_before_starting(self):
        code, _, err = self.cli("optimize", "run", "1", "--cases",
                                str(self.cases), "--max-calls", "5",
                                "--execute")
        self.assertNotEqual(code, 0)
        self.assertIn("--max-calls", err)
        self.assertEqual(self.prompts, [])

    def test_cli_execute_with_provider(self):
        self.replies = []      # the fake answers "ok": nothing passes
        code, out, err = self.cli("optimize", "run", "1", "--cases",
                                  str(self.cases), "--execute",
                                  "--provider", "fake", "--propose", "1")
        self.assertEqual(code, 0, err)
        self.assertIn("pending", out)
        self.assertIn("nothing is recommended", out)
        self.assertTrue(self.prompts)
        self.assertTrue(all("# Instructions" in p or p.startswith(
            "You improve") for p in self.prompts))


if __name__ == "__main__":
    unittest.main()

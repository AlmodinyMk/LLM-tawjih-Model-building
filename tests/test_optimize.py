# SPDX-License-Identifier: CC-BY-NC-SA-4.0
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tawjihlib import optimize


class TestOptimizePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

        self.machine_path = self.root / "machine.md"
        self.original_machine = "Extract coefficients a, b, c as JSON."
        self.machine_path.write_text(self.original_machine, encoding="utf-8")

        self.dataset_path = self.root / "cases.jsonl"
        cases = [
            {
                "id": "q1",
                "input": "2x^2 - 4x = 6",
                "expected": {"a": 2, "b": -4, "c": -6},
                "contract": {"type": "json", "required_keys": ["a", "b", "c"]},
                "weight": 1.0,
            },
            {
                "id": "q2",
                "input": "x^2 + 3x + 2 = 0",
                "expected": {"a": 1, "b": 3, "c": 2},
                "contract": {"type": "json", "required_keys": ["a", "b", "c"]},
                "weight": 1.0,
            },
        ]
        self.dataset_path.write_text(
            "\n".join(json.dumps(item) for item in cases) + "\n",
            encoding="utf-8",
        )

        self.history_dir = self.root / "history"
        self.history_dir.mkdir()
        (self.history_dir / "approved_01.json").write_text(
            json.dumps(
                {
                    "approval_status": "APPROVED",
                    "input": "x^2 - 1 = 0",
                    "output": {"a": 1, "b": 0, "c": -1},
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @staticmethod
    def _mock_runner(machine_text: str, user_input: str) -> dict:
        if "## Output Constraints" in machine_text:
            mapping = {
                "2x^2 - 4x = 6": {"a": 2, "b": -4, "c": -6},
                "x^2 + 3x + 2 = 0": {"a": 1, "b": 3, "c": 2},
            }
            return {"output": mapping[user_input], "tokens": 24, "cost": 0.001, "latency_ms": 12.0}
        if user_input == "2x^2 - 4x = 6":
            return {"output": {"a": 2, "b": -4, "c": -6}, "tokens": 20, "cost": 0.001, "latency_ms": 15.0}
        return {"output": "not valid json", "tokens": 18, "cost": 0.001, "latency_ms": 18.0}

    def test_optimization_preserves_machine_until_approved(self) -> None:
        run = optimize.run_optimization(
            target="files/e1d13b",
            machine_path=self.machine_path,
            dataset_path=self.dataset_path,
            runner=self._mock_runner,
            history_dir=self.history_dir,
        )

        self.assertEqual(run.approval_status, "PENDING")
        self.assertIsNotNone(run.recommended_candidate_id)
        self.assertEqual(self.machine_path.read_text(encoding="utf-8"), self.original_machine)

        json_path, md_path = optimize.save_run_artifacts(
            run=run,
            runs_dir=self.root / "runs",
            markdown_log_path=self.root / "eval_log.md",
        )
        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())

        updated = optimize.apply_approval_decision(
            run_json_path=json_path,
            decision="اعتمد",
            reviewer="AlmodinyMk",
            markdown_log_path=md_path,
        )
        self.assertEqual(updated["approval_status"], "APPROVED")
        self.assertIn("## Output Constraints", self.machine_path.read_text(encoding="utf-8"))
        self.assertIn("APPROVED", md_path.read_text(encoding="utf-8"))

    def test_reject_decision_does_not_overwrite_machine(self) -> None:
        run = optimize.run_optimization(
            target="files/e1d13b",
            machine_path=self.machine_path,
            dataset_path=self.dataset_path,
            runner=self._mock_runner,
        )
        json_path, md_path = optimize.save_run_artifacts(run, self.root / "runs", self.root / "eval_log.md")

        rejected = optimize.apply_approval_decision(
            run_json_path=json_path,
            decision="ارفض",
            reviewer="AlmodinyMk",
            markdown_log_path=md_path,
        )
        self.assertEqual(rejected["approval_status"], "REJECTED")
        self.assertEqual(self.machine_path.read_text(encoding="utf-8"), self.original_machine)

    def test_approval_without_candidate_or_unknown_candidate_raises(self) -> None:
        run = optimize.run_optimization(
            target="files/e1d13b",
            machine_path=self.machine_path,
            dataset_path=self.dataset_path,
            runner=lambda _m, _i: {"output": {"a": 2, "b": -4, "c": -6}},
        )
        self.assertIsNone(run.recommended_candidate_id)
        json_path, _ = optimize.save_run_artifacts(run, self.root / "runs", self.root / "eval_log.md")

        with self.assertRaises(ValueError):
            optimize.apply_approval_decision(json_path, "APPROVE")

        with self.assertRaises(ValueError):
            optimize.apply_approval_decision(json_path, "APPROVE", candidate_id="nonexistent")

        with self.assertRaises(ValueError):
            optimize.apply_approval_decision(json_path, "INVALID_TOKEN")

    def test_contract_validation_and_similarity(self) -> None:
        ok, err = optimize.validate_contract('{"a": 1, "b": 2}', {"type": "json", "required_keys": ["a", "b"]})
        self.assertTrue(ok)
        self.assertIsNone(err)

        bad, bad_err = optimize.validate_contract('{"a": 1}', {"type": "json", "required_keys": ["a", "b"]})
        self.assertFalse(bad)
        self.assertIn("b", bad_err or "")

        exact_ok, _ = optimize.validate_contract("null", {"exact": None})
        self.assertTrue(exact_ok)

        self.assertEqual(optimize.compute_similarity({"x": 1, "y": 2}, {"y": 2, "x": 1}), 1.0)
        self.assertGreater(optimize.compute_similarity("abc", "abd"), 0.5)

    def test_runner_exception_is_recorded_without_crashing_run(self) -> None:
        def _flaky_runner(machine_text: str, user_input: str) -> dict:
            if "2x^2" in user_input:
                raise RuntimeError("backend timeout")
            return {"output": {"a": 1, "b": 3, "c": 2}, "tokens": 10, "cost": 0.0, "latency_ms": 5.0}

        run = optimize.run_optimization(
            target="files/e1d13b",
            machine_path=self.machine_path,
            dataset_path=self.dataset_path,
            runner=_flaky_runner,
            history_dir=self.history_dir,
        )
        labels = {c.label for c in run.candidates}
        self.assertIn("strict-and-few-shot", labels)
        self.assertTrue(any("Runner error: backend timeout" in f["reason"] for f in run.failures))

    def test_empty_cases_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            optimize.evaluate_candidate(
                candidate_id="baseline",
                label="baseline",
                machine_text=self.original_machine,
                baseline_text=self.original_machine,
                cases=[],
                runner=self._mock_runner,
            )

    def test_cli_rendering_no_color_env_and_markdown_append(self) -> None:
        run = optimize.run_optimization(
            target="files/e1d13b",
            machine_path=self.machine_path,
            dataset_path=self.dataset_path,
            runner=self._mock_runner,
        )
        md_log = self.root / "eval_log.md"
        optimize.save_run_artifacts(run, self.root / "runs", md_log)
        optimize.save_run_artifacts(run, self.root / "runs", md_log)

        md_text = md_log.read_text(encoding="utf-8")
        self.assertEqual(md_text.count(f"## Run `{run.run_id}`"), 2)

        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            cli_text = optimize.render_cli_report(run, markdown_log_path=md_log, terminal_width=90)
        self.assertNotIn("\033[", cli_text)
        self.assertIn("TAWJIḤ EVALUATION & OPTIMIZATION", cli_text)
        self.assertIn("PENDING", cli_text)

        cli_json = optimize.render_cli_report(run, as_json=True)
        parsed = json.loads(cli_json)
        self.assertEqual(parsed["run_id"], run.run_id)

    def test_platform_gui_backend_selection(self) -> None:
        self.assertEqual(optimize.detect_linux_gui_backend(platform_name="win32"), "cli")

        class FakeGi:
            @staticmethod
            def require_version(name: str, ver: str) -> None:
                return None

        def importer_with_gtk(mod_name: str):
            if mod_name == "gi":
                return FakeGi()
            if mod_name == "gi.repository.Gtk":
                return object()
            raise ImportError(mod_name)

        self.assertEqual(
            optimize.detect_linux_gui_backend(platform_name="linux", importer=importer_with_gtk),
            "gtk",
        )

        def importer_only_tk(mod_name: str):
            if mod_name == "tkinter":
                return object()
            raise ImportError(mod_name)

        self.assertEqual(
            optimize.detect_linux_gui_backend(platform_name="linux", importer=importer_only_tk),
            "tkinter",
        )

    def test_launch_offline_viewer_tkinter_approve_flow(self) -> None:
        run = optimize.run_optimization(
            target="files/e1d13b",
            machine_path=self.machine_path,
            dataset_path=self.dataset_path,
            runner=self._mock_runner,
        )
        json_path, md_path = optimize.save_run_artifacts(run, self.root / "runs", self.root / "eval_log.md")

        captured_commands: list[tuple[str, object]] = []

        class FakeVar:
            def __init__(self, value: str = "") -> None:
                self.value = value

            def set(self, v: str) -> None:
                self.value = v

        class FakeWidget:
            def __init__(self, *args, **kwargs) -> None:
                if "command" in kwargs:
                    captured_commands.append((kwargs.get("text", ""), kwargs["command"]))

            def pack(self, *args, **kwargs) -> None:
                return None

            def insert(self, *args, **kwargs) -> None:
                return None

            def configure(self, *args, **kwargs) -> None:
                return None

            def title(self, *args, **kwargs) -> None:
                return None

            def geometry(self, *args, **kwargs) -> None:
                return None

            def destroy(self) -> None:
                return None

            def mainloop(self) -> None:
                for label, cb in captured_commands:
                    if label.startswith("Approve"):
                        cb()
                        break

        fake_scrolled_mod = type("FakeScrolledMod", (), {"ScrolledText": FakeWidget})
        fake_tk = type(
            "FakeTk",
            (),
            {
                "Tk": FakeWidget,
                "Label": FakeWidget,
                "Frame": FakeWidget,
                "Button": FakeWidget,
                "StringVar": FakeVar,
                "scrolledtext": fake_scrolled_mod,
                "BOTH": "both",
                "X": "x",
                "LEFT": "left",
                "NONE": "none",
            },
        )

        with mock.patch.dict("sys.modules", {"tkinter": fake_tk, "tkinter.scrolledtext": fake_scrolled_mod}):
            used = optimize.launch_offline_viewer(
                run_json_path=json_path,
                markdown_log_path=md_path,
                preferred_backend="tkinter",
            )

        self.assertEqual(used, "tkinter")
        updated = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(updated["approval_status"], "APPROVED")


if __name__ == "__main__":
    unittest.main()

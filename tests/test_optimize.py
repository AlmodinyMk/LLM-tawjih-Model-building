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

        fake_tk = type("FakeTk", (), {
            "Tk": FakeWidget,
            "Label": FakeWidget,
            "Frame": FakeWidget,
            "Button": FakeWidget,
            "StringVar": FakeVar,
            "BOTH": "both",
            "X": "x",
            "LEFT": "left",
            "NONE": "none",
        })
        fake_scrolled = type("FakeScrolled", (), {"ScrolledText": FakeWidget})

        with mock.patch.dict("sys.modules", {"tkinter": fake_tk, "tkinter.scrolledtext": fake_scrolled}):
            used = optimize.launch_offline_viewer(
                run_json_path=json_path,
                markdown_log_path=md_path,
                preferred_backend="tkinter",
            )

        self.assertEqual(used, "tkinter")
        updated = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(updated["approval_status"], "APPROVED")
      

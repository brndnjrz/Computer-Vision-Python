from __future__ import annotations

from pathlib import Path

from vision.service import OPTIONAL_MODEL_RETRY_S, OptionalModel


class FakeEngine:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.closed = False

    def detect(self) -> str:
        return "seen"

    def close(self) -> None:
        self.closed = True


def test_switched_off(tmp_path: Path) -> None:
    model = OptionalModel("Face", False, tmp_path / "face.task", FakeEngine)
    assert model.poll(0.0) is None
    assert model.state == "off"


def test_missing_then_downloaded_while_running(tmp_path: Path) -> None:
    path = tmp_path / "face.task"
    model = OptionalModel("Face", True, path, FakeEngine)
    assert model.poll(0.0) is None
    assert model.state == "missing"

    path.write_bytes(b"model")
    assert model.poll(1.0) is None  # not looked for again yet
    engine = model.poll(OPTIONAL_MODEL_RETRY_S + 0.1)
    assert isinstance(engine, FakeEngine)
    assert model.state == "ready"
    assert model.run(lambda e: e.detect()) == "seen"


def test_load_failure_is_reported_not_raised(tmp_path: Path) -> None:
    path = tmp_path / "face.task"
    path.write_bytes(b"broken")

    def broken(_: Path) -> FakeEngine:
        raise RuntimeError("bad model file")

    model = OptionalModel("Face", True, path, broken)
    assert model.poll(0.0) is None
    assert model.state == "error"


def test_failure_while_running_switches_it_off(tmp_path: Path) -> None:
    path = tmp_path / "face.task"
    path.write_bytes(b"model")
    model = OptionalModel("Face", True, path, FakeEngine)
    engine = model.poll(0.0)

    def explode(_: FakeEngine) -> None:
        raise RuntimeError("detector crashed")

    assert model.run(explode) is None
    assert model.state == "error"
    assert model.engine is None
    assert engine.closed

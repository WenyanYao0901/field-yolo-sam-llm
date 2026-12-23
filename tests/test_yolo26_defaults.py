from __future__ import annotations

import inspect
import unittest
from pathlib import Path

from main import build_parser
from src.detect.infer import load_detector, run_detect
from src.pipeline.run import run_pipeline
from src.train.train_yolo import train_yolo
from src.utils.common import flatten_default_config


class Yolo26DefaultTests(unittest.TestCase):
    def test_config_and_cli_use_yolo26s(self) -> None:
        root = Path(__file__).resolve().parents[1]
        defaults = flatten_default_config(root / "configs/default.yaml")
        self.assertEqual(defaults["weights"], "yolo26s.pt")
        parser = build_parser(defaults)
        for command in ("run", "detect", "train"):
            with self.subTest(command=command):
                self.assertEqual(parser.parse_args([command]).weights, "yolo26s.pt")

    def test_public_python_entry_points_use_yolo26s(self) -> None:
        for function in (load_detector, run_detect, run_pipeline, train_yolo):
            with self.subTest(function=function.__name__):
                self.assertEqual(
                    inspect.signature(function).parameters["weights"].default,
                    "yolo26s.pt",
                )


if __name__ == "__main__":
    unittest.main()

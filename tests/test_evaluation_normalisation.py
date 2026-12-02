import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from asr.evaluation.evaluator import ASREvaluator
from asr.evaluation.normalisation import normalize_prediction_for_metrics, normalize_reference_for_metrics


class FakeModel:
    def __init__(self, prediction):
        self.prediction = prediction
        self.training = True

    def eval(self):
        self.training = False

    def train(self, mode):
        self.training = mode

    def transcribe(self, audio):
        return [self.prediction]


class NormalizationTests(unittest.TestCase):
    def test_normalizes_gt_pronunciation_aliases_only(self):
        self.assertEqual(
            normalize_reference_for_metrics("NINER tree, fife fower."),
            "NINE three, five four.",
        )

    def test_normalizes_prediction_digits_and_decimal_points_to_words(self):
        self.assertEqual(
            normalize_prediction_for_metrics(
                "RUZYNE, RUNWAY 1-3; SQUAWK 121.9!"
            ),
            "ruzyne runway one three squawk one two one decimal nine",
        )
        self.assertEqual(
            normalize_prediction_for_metrics("Time 4.5."),
            "time four decimal five",
        )
        self.assertEqual(
            normalize_prediction_for_metrics("Correct."),
            "correct",
        )
        self.assertEqual(
            normalize_prediction_for_metrics("Ruzyně"),
            "ruzyne",
        )
        self.assertEqual(
            normalize_prediction_for_metrics("CSA 37A"),
            "csa three seven a",
        )
        self.assertEqual(
            normalize_prediction_for_metrics("one hundred"),
            "one hundred",
        )
        self.assertEqual(
            normalize_reference_for_metrics("one two one decimal nine"),
            normalize_prediction_for_metrics("121.9"),
        )
        self.assertNotEqual(
            normalize_reference_for_metrics("time four five"),
            normalize_prediction_for_metrics("time 4.5"),
        )

    def test_evaluator_writes_raw_and_normalized_metrics_and_predictions(self):
        reference = "runway niner"
        prediction = "RUNWAY 9."
        sample = SimpleNamespace(
            id="sample-1",
            text=reference,
            dataset="test",
            metadata={},
        )
        batch = {"audio": ["audio"], "samples": [sample]}
        model = FakeModel(prediction)
        evaluator = ASREvaluator(model)

        with tempfile.TemporaryDirectory() as output_dir:
            metrics = evaluator.evaluate([batch], Path(output_dir))
            prediction_path = Path(output_dir) / "predictions.jsonl"
            with prediction_path.open(encoding="utf-8") as file:
                record = json.loads(file.readline())
            metrics_path = Path(output_dir) / "metrics.json"
            with metrics_path.open(encoding="utf-8") as file:
                saved_metrics = json.load(file)

        self.assertGreater(metrics["WER"], 0)
        self.assertEqual(metrics["WER_normalized"], 0)
        self.assertEqual(metrics["CER_normalized"], 0)
        self.assertEqual(saved_metrics["WER_normalized"], 0)
        self.assertEqual(saved_metrics["CER_normalized"], 0)
        self.assertEqual(record["reference"], reference)
        self.assertEqual(record["prediction"], prediction)
        self.assertEqual(record["reference_normalized"], "runway nine")
        self.assertEqual(record["prediction_normalized"], "runway nine")
        self.assertTrue(model.training)

import unittest
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from digital_canary.data import FEATURES, TARGET, generate_telemetry
from digital_canary.live import (
    counter_delta,
    live_assessment,
    live_summary,
    parse_packet_line,
    resolve_target_ipv4,
    validate_target,
)
from digital_canary.models import predict_one, train_and_compare


class DigitalCanarySmokeTests(unittest.TestCase):
    def test_data_is_reproducible_and_labeled(self):
        first = generate_telemetry(240, seed=7)
        second = generate_telemetry(240, seed=7)
        self.assertTrue(first.equals(second))
        self.assertTrue(set(FEATURES + [TARGET, "timestamp_utc", "data_origin"]).issubset(first.columns))
        self.assertEqual(set(first[TARGET].unique()), {0, 1})
        self.assertEqual(set(first["data_origin"].unique()), {"synthetic_demo"})

    def test_training_metrics_and_prediction(self):
        data = generate_telemetry(600, seed=21)
        runs, scores, _ = train_and_compare(data)
        self.assertEqual(set(runs), {"Logistic Regression", "Decision Tree", "Random Forest"})
        self.assertTrue(scores.notna().all().all())
        for metric in ["Accuracy", "Precision", "Recall", "F1 score", "ROC AUC"]:
            self.assertTrue(scores[metric].between(0, 1).all())
        sample = {feature: float(data.iloc[0][feature]) for feature in FEATURES}
        prediction = predict_one(runs["Decision Tree"].model, sample)
        self.assertGreaterEqual(prediction, 0.0)
        self.assertLessEqual(prediction, 1.0)

    def test_live_counter_math_and_ping_summary(self):
        before = {"bytes_sent": 1000, "bytes_recv": 2000, "packets_sent": 10, "packets_recv": 20,
                  "errin": 0, "errout": 0, "dropin": 0, "dropout": 0}
        after = {**before, "bytes_sent": 2000, "bytes_recv": 4000, "packets_sent": 12, "packets_recv": 25}
        rates = counter_delta(before, after, 2.0)
        self.assertAlmostEqual(rates["tx_mbps"], 0.004)
        self.assertAlmostEqual(rates["rx_mbps"], 0.008)
        summary = live_summary([
            {"rtt_ms": 10.0, "ping_ok": 1, "rx_mbps": .2, "tx_mbps": .1},
            {"rtt_ms": 14.0, "ping_ok": 1, "rx_mbps": .4, "tx_mbps": .3},
            {"rtt_ms": None, "ping_ok": 0, "rx_mbps": .0, "tx_mbps": .0},
        ])
        self.assertAlmostEqual(summary["rtt_avg_ms"], 12.0)
        self.assertAlmostEqual(summary["jitter_ms"], 4.0)
        self.assertAlmostEqual(summary["packet_loss_pct"], 100 / 3)
        self.assertEqual(validate_target("1.1.1.1"), "1.1.1.1")
        self.assertEqual(validate_target("Example.COM."), "example.com")
        with patch("digital_canary.live.socket.getaddrinfo", return_value=[(2, 2, 17, "", ("203.0.113.8", 0))]):
            self.assertEqual(resolve_target_ipv4("example.com"), "203.0.113.8")
        with self.assertRaises(ValueError):
            validate_target("-c 5; bad-host")

    def test_packet_metadata_parser_and_live_assessment(self):
        packet = parse_packet_line('"1700000000.250000","128","TCP"')
        self.assertEqual(packet["frame_length_bytes"], 128)
        self.assertEqual(packet["protocol"], "TCP")
        self.assertEqual(packet["epoch_second"], 1700000000)
        self.assertIsNone(parse_packet_line('"","",""'))
        sample = [
            {"rtt_ms": 20.0, "ping_ok": 1, "rx_mbps": .1, "tx_mbps": .05},
            {"rtt_ms": 22.0, "ping_ok": 1, "rx_mbps": .2, "tx_mbps": .07},
            {"rtt_ms": None, "ping_ok": 0, "rx_mbps": .0, "tx_mbps": .0},
        ]
        result = live_assessment(sample)
        self.assertIsInstance(result["score"], int)
        self.assertIn(result["label"], {
            "Few warning signs in this sample",
            "Some warning signs in this sample",
            "Strong warning signs in this sample",
        })
        self.assertIsNone(live_assessment([])["score"])


if __name__ == "__main__":
    unittest.main()

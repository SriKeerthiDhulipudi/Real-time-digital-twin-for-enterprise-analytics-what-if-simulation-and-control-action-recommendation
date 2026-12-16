import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from prepare_creditcard_sample import prepare_sample

from enterprise_twin import (
    CLIENT_COUNT,
    FEATURE_NAMES,
    EnterpriseTwin,
    TwinError,
    generate_clients,
    load_creditcard_clients,
    pairwise_masked_sum,
    client_level_privacy_bound,
    recommend_action,
    scenario_metrics,
    train_federated,
)


class EnterpriseTwinTests(unittest.TestCase):
    def setUp(self):
        self.twin = EnterpriseTwin(seed=77)

    def test_federated_training_uses_local_partitions_and_reports_holdout_metrics(self):
        clients = generate_clients(seed=91)
        model, details = train_federated(clients, rounds=4, noise_multiplier=0.0)
        self.assertEqual(len(clients), CLIENT_COUNT)
        self.assertEqual(len(FEATURE_NAMES), 6)
        self.assertEqual(model.weights.shape, (6,))
        self.assertEqual(details["participants"], CLIENT_COUNT)
        self.assertGreater(details["training_records"], details["heldout_records"])
        self.assertGreaterEqual(details["metrics"]["roc_auc"], 0)
        self.assertLessEqual(details["metrics"]["roc_auc"], 1)
        self.assertGreater(details["metrics"]["recall"], 0)
        self.assertIn("no model-update differential-privacy bound", details["privacy_note"].lower())
        self.assertIn("in-process simulation", details["secure_aggregation"])
        self.assertIsNone(details["privacy_accounting"])

    def test_clipping_and_noise_settings_are_validated(self):
        clients = generate_clients(seed=16)
        _, private = train_federated(clients, rounds=2, noise_multiplier=0.2)
        self.assertEqual(private["noise_multiplier"], 0.2)
        self.assertGreater(private["clipped_client_updates"], 0)
        self.assertIsNotNone(private["privacy_accounting"])
        self.assertGreater(private["privacy_accounting"]["epsilon"], 0)
        self.assertIn("held-out metrics", private["privacy_note"].lower())
        with self.assertRaises(TwinError):
            train_federated(clients, rounds=31)
        with self.assertRaises(TwinError):
            train_federated(clients, noise_multiplier=-0.1)

    def test_pairwise_masks_cancel_without_exposing_unmasked_client_updates(self):
        updates = [
            np.asarray([0.25, -0.75, 1.25]),
            np.asarray([-0.5, 0.5, 0.25]),
            np.asarray([0.125, -0.25, -0.125]),
        ]
        originals = [update.copy() for update in updates]
        expected_sum = np.sum(updates, axis=0)
        actual_sum = pairwise_masked_sum(updates)
        self.assertTrue(np.allclose(actual_sum, expected_sum, atol=1e-12))
        self.assertTrue(all(np.array_equal(update, original) for update, original in zip(updates, originals)))
        with self.assertRaises(TwinError):
            pairwise_masked_sum([])
        with self.assertRaises(TwinError):
            pairwise_masked_sum([np.asarray([1.0]), np.asarray([float("nan")])])

    def test_client_level_accounting_uses_round_composition_and_zero_noise_disables_bound(self):
        clients = generate_clients(seed=91)
        single_round = client_level_privacy_bound(1, 0.4, clients)
        four_rounds = client_level_privacy_bound(4, 0.4, clients)
        self.assertEqual(four_rounds["zcdp_rho"], round(4 * single_round["zcdp_rho"], 9))
        self.assertGreater(four_rounds["epsilon"], single_round["epsilon"])
        self.assertIsNone(client_level_privacy_bound(4, 0.0, clients))

    def test_scenario_intervention_reduces_expected_loss_without_mutating_baseline(self):
        before = self.twin.risk_scores.copy()
        scenario = self.twin.simulate(0.35, 0.2, 0.4)
        self.assertGreater(scenario["scenario"]["review_count"], 0)
        self.assertLessEqual(scenario["scenario"]["review_count"], int(len(before) * 0.2))
        self.assertLessEqual(
            scenario["scenario"]["expected_loss_after"],
            scenario["scenario"]["expected_loss_before"],
        )
        self.assertTrue(np.array_equal(before, self.twin.risk_scores))
        self.assertIn("no client data", scenario["isolation"])

    def test_capacity_zero_and_full_controls_have_expected_queue_sizes(self):
        scores = np.asarray([0.2, 0.4, 0.7, 0.9])
        labels = np.asarray([0, 0, 1, 1])
        exposure = np.ones(4) * 100
        no_review = scenario_metrics(scores, labels, exposure, 0.3, 0.0, 0.4)
        capacity = scenario_metrics(scores, labels, exposure, 0.3, 0.5, 0.4)
        self.assertEqual(no_review["review_count"], 0)
        self.assertEqual(capacity["review_count"], 2)
        self.assertEqual(no_review["throughput_rate"], 1)

    def test_policy_optimizer_returns_explainable_valid_action(self):
        scores = self.twin.risk_scores
        recommendation = recommend_action(
            scores,
            self.twin.test_labels,
            self.twin.test_exposure,
            "risk_reduction",
        )
        metrics = recommendation["metrics"]
        self.assertIn(metrics["risk_threshold"], {0.25, 0.35, 0.45, 0.55, 0.65, 0.75})
        self.assertIn(metrics["review_capacity_percent"], {5, 10, 15, 20, 30})
        self.assertIn("risk reduction", recommendation["why"])
        with self.assertRaises(TwinError):
            recommend_action(scores, self.twin.test_labels, self.twin.test_exposure, "unknown")

    def test_invalid_control_ranges_are_rejected(self):
        with self.assertRaises(TwinError):
            self.twin.simulate(0.95, 0.1, 0.1)
        with self.assertRaises(TwinError):
            self.twin.simulate(0.5, 0.8, 0.1)
        with self.assertRaises(TwinError):
            self.twin.simulate(0.5, 0.1, float("nan"))

    def test_bundled_public_cohort_has_documented_shape_and_trains(self):
        sample_path = Path(__file__).resolve().parents[1] / "data" / "public" / "creditcard-twin-sample.csv"
        clients = load_creditcard_clients(sample_path)
        self.assertEqual(len(clients), 5)
        self.assertEqual(sum(len(client.labels) for client in clients), 10_332)
        self.assertEqual(sum(int(client.labels.sum()) for client in clients), 492)
        for client in clients:
            self.assertEqual(client.features.shape[1], 30)
            self.assertTrue(np.isfinite(client.features).all())
            self.assertTrue(np.all(client.features[client.train_indices, -1] < client.features[client.test_indices, -1].min()))

        model, details = train_federated(clients, rounds=2, noise_multiplier=0.0)
        self.assertEqual(model.weights.shape, (30,))
        self.assertEqual(details["training_records"] + details["heldout_records"], 10_332)
        self.assertGreaterEqual(details["metrics"]["roc_auc"], 0)
        self.assertLessEqual(details["metrics"]["roc_auc"], 1)

    def test_public_loader_rejects_non_chronological_client_rows(self):
        sample_path = Path(__file__).resolve().parents[1] / "data" / "public" / "creditcard-twin-sample.csv"
        with sample_path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.reader(source)
            header = next(reader)
            rows = list(reader)

        client_id = rows[0][0]
        positions = [index for index, row in enumerate(rows) if row[0] == client_id]
        self.assertGreaterEqual(len(positions), 2)
        rows[positions[0]], rows[positions[1]] = rows[positions[1]], rows[positions[0]]
        with TemporaryDirectory() as temporary_directory:
            malformed_path = Path(temporary_directory) / "non-chronological.csv"
            with malformed_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output, lineterminator="\n")
                writer.writerow(header)
                writer.writerows(rows)
            with self.assertRaisesRegex(TwinError, "not ordered by time"):
                load_creditcard_clients(malformed_path)

    def test_arff_sample_preparation_is_bounded_and_deterministic(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "creditcard.arff"
            first_output = root / "first.csv"
            second_output = root / "second.csv"
            rows = []
            for index in range(104):
                label = 1 if index < 4 else 0
                rows.append(",".join([str(index), *["0"] * 28, "100.0", str(label)]))
            source.write_text("@relation creditcard\n@data\n" + "\n".join(rows), encoding="utf-8")

            summary = prepare_sample(source, first_output, seed=9)
            prepare_sample(source, second_output, seed=9)

            self.assertEqual({key: summary[key] for key in (
                "source_rows", "sample_rows", "positive_rows", "negative_rows"
            )}, {
                "source_rows": 104,
                "sample_rows": 84,
                "positive_rows": 4,
                "negative_rows": 80,
            })
            self.assertEqual(summary["client_count"], 5)
            self.assertEqual(first_output.read_bytes(), second_output.read_bytes())


if __name__ == "__main__":
    unittest.main()

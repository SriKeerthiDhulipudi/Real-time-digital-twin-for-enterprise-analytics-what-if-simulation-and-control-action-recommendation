"""Enterprise decision twin with synthetic test data and public-cohort support."""

from __future__ import annotations

import csv
import math
import random
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


FEATURE_NAMES = [
    "income_ratio",
    "credit_utilization",
    "late_payments",
    "credit_history",
    "transaction_anomaly",
    "loan_to_income",
]
CREDIT_CARD_FEATURE_NAMES = [f"V{index}" for index in range(1, 29)] + ["log_amount", "relative_time"]
CLIENT_COUNT = 5
RECORDS_PER_CLIENT = 240
EXPOSURE_SCALE = 10_000.0


class TwinError(ValueError):
    """Raised when a model or scenario option is invalid."""


@dataclass
class LocalClientData:
    client_id: str
    features: np.ndarray
    labels: np.ndarray
    exposure: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray


@dataclass
class LogisticModel:
    weights: np.ndarray
    bias: float

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        logits = np.clip(features @ self.weights + self.bias, -35, 35)
        return 1.0 / (1.0 + np.exp(-logits))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -35, 35)))


def generate_clients(seed: int = 77) -> list[LocalClientData]:
    clients = []
    for client_index in range(CLIENT_COUNT):
        rng = np.random.default_rng(seed + client_index * 19)
        count = RECORDS_PER_CLIENT
        income = np.clip(rng.lognormal(0.0, 0.38, count), 0.25, 2.2)
        utilization = np.clip(rng.beta(2.2, 2.8, count) + client_index * 0.018, 0.01, 0.99)
        late_payments = np.clip(rng.poisson(0.7 + client_index * 0.12, count), 0, 8)
        credit_history = np.clip(rng.gamma(2.4, 4.0, count) / 25.0, 0.01, 1.0)
        transaction_anomaly = np.clip(rng.beta(1.1 + client_index * 0.08, 8.0, count), 0.0, 1.0)
        loan_to_income = np.clip(rng.beta(2.0, 3.0, count) * (0.8 + client_index * 0.07), 0.01, 1.8)
        features = np.column_stack(
            (income, utilization, late_payments / 8.0, credit_history, transaction_anomaly, loan_to_income / 1.8)
        ).astype(float)
        logits = (
            -5.7
            - 0.7 * features[:, 0]
            + 6.0 * features[:, 1]
            + 5.0 * features[:, 2]
            - 0.8 * features[:, 3]
            + 8.0 * features[:, 4]
            + 4.2 * features[:, 5]
            + client_index * 0.08
        )
        probabilities = _sigmoid(logits)
        labels = (rng.random(count) < probabilities).astype(float)
        exposure = np.clip(rng.lognormal(math.log(EXPOSURE_SCALE), 0.35, count), 1_000, 35_000)
        order = rng.permutation(count)
        split = int(count * 0.8)
        clients.append(
            LocalClientData(
                f"enterprise-{client_index + 1}",
                features,
                labels,
                exposure,
                order[:split],
                order[split:],
            )
        )
    return clients


def load_creditcard_clients(csv_path: Path) -> list[LocalClientData]:
    columns = ["client_id", "Time", "Amount", "Class", *[f"V{index}" for index in range(1, 29)]]
    grouped: dict[str, list[dict[str, str]]] = {}
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != columns:
                raise TwinError("Public fraud sample has an unexpected CSV schema.")
            for row_number, row in enumerate(reader, start=2):
                grouped.setdefault(row["client_id"], []).append(row)
    except OSError as error:
        raise TwinError(f"Could not open the local public fraud sample: {error}") from error
    if len(grouped) != CLIENT_COUNT:
        raise TwinError(f"Public fraud sample must have {CLIENT_COUNT} simulated client partitions.")

    clients = []
    for client_id, rows in sorted(grouped.items()):
        features = []
        labels = []
        exposure = []
        previous_elapsed = -math.inf
        for row_number, row in enumerate(rows, start=2):
            try:
                amount = float(row["Amount"])
                elapsed = float(row["Time"])
                label = float(row["Class"])
                pca_values = [float(row[f"V{index}"]) for index in range(1, 29)]
            except (TypeError, ValueError) as error:
                raise TwinError(f"Invalid number in the public fraud sample near row {row_number}.") from error
            values = pca_values + [math.log1p(max(0.0, amount)) / 10.0, elapsed / 172800.0]
            if amount < 0 or not math.isfinite(amount) or not math.isfinite(elapsed) or elapsed < 0:
                raise TwinError(f"Non-finite or negative amount/time in the public fraud sample near row {row_number}.")
            if elapsed < previous_elapsed:
                raise TwinError(
                    f"Public client partition {client_id} is not ordered by time near row {row_number}; "
                    "the chronological holdout cannot be trusted."
                )
            previous_elapsed = elapsed
            if label not in {0.0, 1.0} or not all(math.isfinite(value) for value in values):
                raise TwinError(f"Invalid feature or class in the public fraud sample near row {row_number}.")
            features.append([max(-10.0, min(10.0, value)) / 10.0 for value in pca_values] + values[-2:])
            labels.append(label)
            exposure.append(amount)
        split = int(len(rows) * 0.8)
        if split < 1 or split >= len(rows):
            raise TwinError(f"Public client partition {client_id} is too small for a temporal holdout.")
        clients.append(
            LocalClientData(
                client_id,
                np.asarray(features, dtype=float),
                np.asarray(labels, dtype=float),
                np.asarray(exposure, dtype=float),
                np.arange(split),
                np.arange(split, len(rows)),
            )
        )
    return clients


def _local_train(
    features: np.ndarray,
    labels: np.ndarray,
    initial_weights: np.ndarray,
    initial_bias: float,
    learning_rate: float = 0.35,
    epochs: int = 3,
) -> tuple[np.ndarray, float]:
    weights = initial_weights.copy()
    bias = float(initial_bias)
    for _ in range(epochs):
        errors = _sigmoid(features @ weights + bias) - labels
        weights -= learning_rate * (features.T @ errors / len(labels) + 0.015 * weights)
        bias -= learning_rate * float(np.mean(errors))
    return weights, bias


def pairwise_masked_sum(weighted_updates: list[np.ndarray]) -> np.ndarray:
    if not weighted_updates:
        raise TwinError("Secure aggregation requires at least one client update.")
    shape = weighted_updates[0].shape
    if any(
        update.ndim != 1 or update.shape != shape or not np.isfinite(update).all()
        for update in weighted_updates
    ):
        raise TwinError("Secure aggregation updates must be finite vectors with matching shapes.")
    masked_updates = [update.astype(float, copy=True) for update in weighted_updates]
    for left in range(len(masked_updates)):
        for right in range(left + 1, len(masked_updates)):
            mask_seed = secrets.randbits(128)
            mask = np.random.default_rng(mask_seed).uniform(-1.0, 1.0, size=shape)
            masked_updates[left] += mask
            masked_updates[right] -= mask
    return np.sum(masked_updates, axis=0)


def client_level_privacy_bound(
    rounds: int,
    noise_multiplier: float,
    clients: list[LocalClientData],
    clip_norm: float = 0.1,
    delta: float = 1e-6,
) -> dict[str, float] | None:
    if noise_multiplier <= 0:
        return None
    total_records = sum(len(client.train_indices) for client in clients)
    max_client_weight = max(len(client.train_indices) for client in clients) / total_records
    sensitivity = 2.0 * clip_norm * max_client_weight
    noise_std = noise_multiplier * sensitivity
    rho = rounds * sensitivity**2 / (2.0 * noise_std**2)
    epsilon = rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))
    return {
        "epsilon": round(epsilon, 6),
        "delta": delta,
        "zcdp_rho": round(rho, 9),
        "client_replacement_sensitivity": round(sensitivity, 9),
        "aggregate_noise_std": round(noise_std, 9),
    }


def train_federated(
    clients: list[LocalClientData],
    rounds: int = 30,
    noise_multiplier: float = 0.0,
) -> tuple[LogisticModel, dict[str, Any]]:
    if not clients:
        raise TwinError("Federated training requires at least one participating client.")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or not 1 <= rounds <= 30:
        raise TwinError("Federated training rounds must be between 1 and 30.")
    if (
        isinstance(noise_multiplier, bool)
        or not isinstance(noise_multiplier, (int, float))
        or not math.isfinite(noise_multiplier)
        or not 0 <= noise_multiplier <= 1.0
    ):
        raise TwinError("Noise multiplier must be between 0 and 1.")
    feature_count = clients[0].features.shape[1]
    if any(client.features.ndim != 2 or client.features.shape[1] != feature_count for client in clients):
        raise TwinError("All federated clients must provide the same two-dimensional feature shape.")
    weights = np.zeros(feature_count, dtype=float)
    bias = 0.0
    clipped_updates = 0
    clip_norm = 0.1
    participant_weights = [len(client.train_indices) for client in clients]
    if any(weight <= 0 for weight in participant_weights):
        raise TwinError("Every federated client must provide at least one training record.")
    total_records = sum(participant_weights)
    max_client_weight = max(participant_weights) / total_records
    sensitivity = 2.0 * clip_norm * max_client_weight
    for _ in range(rounds):
        weighted_updates = []
        for client in clients:
            indices = client.train_indices
            local_weights, local_bias = _local_train(
                client.features[indices],
                client.labels[indices],
                weights,
                bias,
            )
            update = np.concatenate((local_weights - weights, [local_bias - bias]))
            norm = float(np.linalg.norm(update))
            if norm > clip_norm:
                update *= clip_norm / norm
                clipped_updates += 1
            sample_count = len(indices)
            weighted_updates.append(sample_count * update)
        aggregated = pairwise_masked_sum(weighted_updates)
        mean_update = aggregated / total_records
        if noise_multiplier:
            secure_random = secrets.SystemRandom()
            mean_update += np.asarray(
                [secure_random.gauss(0.0, noise_multiplier * sensitivity) for _ in range(len(mean_update))],
                dtype=float,
            )
        weights += mean_update[:-1]
        bias += float(mean_update[-1])

    model = LogisticModel(weights, bias)
    x_test = np.concatenate([client.features[client.test_indices] for client in clients])
    y_test = np.concatenate([client.labels[client.test_indices] for client in clients])
    scores = model.predict_proba(x_test)
    details = {
        "rounds": rounds,
        "participants": len(clients),
        "training_records": sum(len(client.train_indices) for client in clients),
        "heldout_records": len(y_test),
        "metrics": _classification_metrics(y_test, scores),
        "noise_multiplier": float(noise_multiplier),
        "clip_norm": clip_norm,
        "clipped_client_updates": clipped_updates,
        "secure_aggregation": (
            "Pairwise additive masks cancel in the aggregate; educational in-process simulation only. "
            "Client data, updates, and mask seeds share one process, so this provides no distributed confidentiality."
        ),
        "privacy_accounting": client_level_privacy_bound(rounds, noise_multiplier, clients, clip_norm),
        "privacy_note": (
            (
                "Model-update-only client-level zCDP bound for replace-one client adjacency, fixed public "
                "client weights, clipped updates, full participation, and a trusted Gaussian-noise aggregator. "
                "Held-out metrics, recommendations, client metadata, and side channels are not privatized; "
                "there is no full-system differential-privacy guarantee. Pairwise aggregation masks are an "
                "in-process simulation, not production secure aggregation."
                if noise_multiplier > 0
                else
                "Noise is zero, so no model-update differential-privacy bound applies. Evaluation metrics, "
                "recommendations, client metadata, and side channels are not privatized. Pairwise aggregation "
                "masks are an in-process simulation, not production secure aggregation."
            )
        ),
    }
    return model, details


def _classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.3) -> dict[str, float]:
    predicted = scores >= threshold
    actual = labels.astype(bool)
    true_positive = int(np.sum(predicted & actual))
    false_positive = int(np.sum(predicted & ~actual))
    false_negative = int(np.sum(~predicted & actual))
    true_negative = int(np.sum(~predicted & ~actual))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    positives = scores[actual]
    negatives = scores[~actual]
    auc = (
        float(np.mean([(positive > negatives).mean() + 0.5 * (positive == negatives).mean() for positive in positives]))
        if len(positives) and len(negatives)
        else 0.5
    )
    return {
        "accuracy": round((true_positive + true_negative) / max(1, len(labels)), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "positive_rate": round(float(np.mean(labels)), 4),
    }


def scenario_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    exposure: np.ndarray,
    risk_threshold: float,
    review_capacity: float,
    intervention_strength: float,
) -> dict[str, Any]:
    if not 0.1 <= risk_threshold <= 0.9:
        raise TwinError("Risk threshold must be between 0.10 and 0.90.")
    if not 0 <= review_capacity <= 0.5:
        raise TwinError("Manual review capacity must be between 0% and 50%.")
    if not 0 <= intervention_strength <= 0.6:
        raise TwinError("Intervention strength must be between 0% and 60%.")
    flagged = np.flatnonzero(scores >= risk_threshold)
    capacity = int(math.floor(len(scores) * review_capacity))
    if len(flagged) > capacity:
        flagged = flagged[np.argsort(scores[flagged])[::-1][:capacity]]
    adjusted_risk = scores.copy()
    adjusted_risk[flagged] *= 1.0 - intervention_strength
    expected_loss_before = float(np.sum(scores * exposure))
    expected_loss_after = float(np.sum(adjusted_risk * exposure))
    flagged_actual = int(np.sum(labels[flagged])) if len(flagged) else 0
    baseline_default_rate = float(np.mean(scores))
    return {
        "risk_threshold": risk_threshold,
        "review_capacity_percent": round(100 * review_capacity, 1),
        "intervention_strength_percent": round(100 * intervention_strength, 1),
        "review_count": int(len(flagged)),
        "review_rate": round(len(flagged) / max(1, len(scores)), 4),
        "throughput_rate": round(1 - len(flagged) / max(1, len(scores)), 4),
        "expected_default_rate_before": round(baseline_default_rate, 4),
        "expected_default_rate_after": round(float(np.mean(adjusted_risk)), 4),
        "expected_loss_before": round(expected_loss_before, 2),
        "expected_loss_after": round(expected_loss_after, 2),
        "expected_loss_reduction": round(
            (expected_loss_before - expected_loss_after) / max(expected_loss_before, 1), 4
        ),
        "heldout_flagged_defaults": flagged_actual,
        "heldout_flagged_count": int(len(flagged)),
        "assumption": "Reviewed accounts receive the configured proportional expected-risk reduction; this is a scenario assumption, not a causal effect.",
    }


def recommend_action(scores: np.ndarray, labels: np.ndarray, exposure: np.ndarray, priority: str) -> dict[str, Any]:
    if priority not in {"balanced", "risk_reduction", "approval_throughput"}:
        raise TwinError("Priority must be balanced, risk_reduction, or approval_throughput.")
    best = None
    for threshold in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        for capacity in (0.05, 0.10, 0.15, 0.20, 0.30):
            for intervention in (0.15, 0.30, 0.45, 0.60):
                metrics = scenario_metrics(scores, labels, exposure, threshold, capacity, intervention)
                risk_gain = metrics["expected_loss_reduction"]
                throughput = metrics["throughput_rate"]
                review_cost = metrics["review_rate"]
                utility = {
                    "balanced": 0.55 * risk_gain + 0.45 * throughput - 0.15 * review_cost,
                    "risk_reduction": 0.85 * risk_gain + 0.15 * throughput - 0.10 * review_cost,
                    "approval_throughput": 0.20 * risk_gain + 0.80 * throughput - 0.20 * review_cost,
                }[priority]
                if best is None or utility > best["utility"]:
                    best = {"utility": utility, "metrics": metrics}
    action = best["metrics"]
    return {
        "priority": priority,
        "metrics": action,
        "recommendation": (
            f"Set review threshold to {action['risk_threshold']:.2f}, allocate "
            f"{action['review_capacity_percent']:.1f}% review capacity, and model a "
            f"{action['intervention_strength_percent']:.1f}% expected-risk intervention."
        ),
        "why": (
            f"Chosen from 120 simulated policy combinations to balance {priority.replace('_', ' ')}. "
            "The recommendation is a model-based scenario, not an executed control action."
        ),
    }


class EnterpriseTwin:
    def __init__(
        self,
        seed: int = 77,
        clients: list[LocalClientData] | None = None,
        feature_names: list[str] | None = None,
        dataset_info: dict[str, Any] | None = None,
    ):
        self.clients = clients if clients is not None else generate_clients(seed)
        self.feature_names = feature_names if feature_names is not None else FEATURE_NAMES
        self.dataset_info = dataset_info or {
            "name": "Synthetic enterprise demo",
            "source": "Generated locally",
            "sampling_note": "Synthetic labels and features; illustrative only.",
        }
        self._lock = threading.RLock()
        self.model, self.training = train_federated(self.clients)
        self._update_test_cohort()

    def _update_test_cohort(self) -> None:
        self.test_features = np.concatenate([client.features[client.test_indices] for client in self.clients])
        self.test_labels = np.concatenate([client.labels[client.test_indices] for client in self.clients])
        self.test_exposure = np.concatenate([client.exposure[client.test_indices] for client in self.clients])
        self.risk_scores = self.model.predict_proba(self.test_features)

    def summary(self) -> dict[str, Any]:
        risk_bands = {
            "low": int(np.sum(self.risk_scores < 0.3)),
            "medium": int(np.sum((self.risk_scores >= 0.3) & (self.risk_scores < 0.6))),
            "high": int(np.sum(self.risk_scores >= 0.6)),
        }
        return {
            "client_count": len(self.clients),
            "feature_names": self.feature_names,
            "dataset_info": self.dataset_info,
            "baseline": {
                "accounts": len(self.test_labels),
                "positive_rate": round(float(np.mean(self.test_labels)), 4),
                "model_metrics": self.training["metrics"],
                "expected_loss": round(float(np.sum(self.risk_scores * self.test_exposure)), 2),
                "risk_bands": risk_bands,
            },
            "federated_training": self.training,
            "privacy_boundary": self.training["privacy_note"],
        }

    def simulate(self, risk_threshold: float, review_capacity: float, intervention_strength: float) -> dict[str, Any]:
        with self._lock:
            scores = self.risk_scores.copy()
            labels = self.test_labels.copy()
            exposure = self.test_exposure.copy()
        scenario = scenario_metrics(scores, labels, exposure, risk_threshold, review_capacity, intervention_strength)
        baseline = scenario_metrics(scores, labels, exposure, 0.3, 0.0, 0.0)
        return {
            "baseline": baseline,
            "scenario": scenario,
            "delta": {
                "loss_reduction": round(
                    baseline["expected_loss_after"] - scenario["expected_loss_after"], 2
                ),
                "throughput_change": round(scenario["throughput_rate"] - baseline["throughput_rate"], 4),
            },
            "isolation": "Scenario parameters were applied to a copy of held-out predictions; no client data or model state was changed.",
        }

    def recommend(self, priority: str) -> dict[str, Any]:
        with self._lock:
            return recommend_action(
                self.risk_scores.copy(),
                self.test_labels.copy(),
                self.test_exposure.copy(),
                priority,
            )

    def retrain(self, rounds: int, noise_multiplier: float) -> dict[str, Any]:
        with self._lock:
            model, training = train_federated(self.clients, rounds, noise_multiplier)
            self.model = model
            self.training = training
            self._update_test_cohort()
            return self.summary()

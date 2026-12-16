"""Create a deterministic, stratified, locally bounded OpenML credit-card sample."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


PCA_FEATURES = [f"V{index}" for index in range(1, 29)]
OUTPUT_FIELDS = ["client_id", "Time", "Amount", "Class", *PCA_FEATURES]
NEGATIVES_PER_POSITIVE = 20
NEGATIVE_RESERVOIR_SIZE = 20_000


def prepare_sample(source: Path, destination: Path, seed: int = 42) -> dict[str, int]:
    rng = random.Random(seed)
    negatives = []
    positive_rows = []
    negative_seen = 0
    in_data = False
    with source.open("r", encoding="utf-8", errors="strict", newline="") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            if not in_data:
                if line.strip().casefold() == "@data":
                    in_data = True
                continue
            values = next(csv.reader([line]))
            if len(values) != 31:
                raise ValueError(f"ARFF row {line_number} does not contain the expected 31 values.")
            if values[-1].strip().strip("'\"") == "1":
                positive_rows.append(values)
            else:
                negative_seen += 1
                if len(negatives) < NEGATIVE_RESERVOIR_SIZE:
                    negatives.append(values)
                else:
                    replacement = rng.randrange(negative_seen)
                    if replacement < NEGATIVE_RESERVOIR_SIZE:
                        negatives[replacement] = values
    if not in_data or not positive_rows:
        raise ValueError("The OpenML ARFF file has no usable @data rows or positive examples.")

    negative_count = min(len(negatives), NEGATIVES_PER_POSITIVE * len(positive_rows))
    selected = positive_rows + rng.sample(negatives, negative_count)
    selected.sort(key=lambda row: float(row[0]))
    max_time = max(float(row[0]) for row in selected) or 1.0

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerow(OUTPUT_FIELDS)
        for row in selected:
            relative_time = float(row[0]) / max_time
            client_number = min(5, int(relative_time * 5) + 1)
            writer.writerow(
                [f"simulated-site-{client_number}", row[0], row[29], row[30].strip().strip("'\""), *row[1:29]]
            )

    return {
        "source_rows": len(positive_rows) + negative_seen,
        "sample_rows": len(selected),
        "positive_rows": len(positive_rows),
        "negative_rows": negative_count,
        "client_count": len({min(5, int(float(row[0]) / max_time * 5) + 1) for row in selected}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="OpenML creditcard.arff file")
    parser.add_argument("destination", type=Path, help="Output CSV sample path")
    args = parser.parse_args()
    summary = prepare_sample(args.source, args.destination)
    print(
        f"Prepared {summary['sample_rows']} rows from the public dataset: "
        f"{summary['positive_rows']} fraud and {summary['negative_rows']} non-fraud."
    )


if __name__ == "__main__":
    main()

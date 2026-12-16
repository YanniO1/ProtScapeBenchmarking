"""Recovered initial exploratory pipeline; superseded for scientific evaluation by P0-P11.
See README.md for provenance and limitations.
"""

import csv
import math
import argparse
import random
import statistics

from pathlib import Path
from collections import Counter


parser = argparse.ArgumentParser(description="Toy independent-score null illustration; not the graph-consistent P3-P6 benchmark")
parser.add_argument("--degrees", type=Path, required=True)
parser.add_argument("--replicates", type=int, default=5000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--strict-snapshot", action="store_true")
args = parser.parse_args()
if args.replicates < 1:
    parser.error("--replicates must be positive")

with args.degrees.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

degrees = [
    int(row["degree_target"])
    for row in rows
    if int(row["degree_target"]) > 0
]

if args.strict_snapshot:
    assert len(degrees) == 2836
if not degrees:
    raise ValueError("No positively connected proteins")

print("===== TARGET DEGREE DISTRIBUTION =====")

print("Mapped proteins:", len(degrees))
print("Minimum:", min(degrees))
print("Median:", statistics.median(degrees))
print("Mean:", statistics.mean(degrees))
print("Maximum:", max(degrees))

bins = [
    (1, 1),
    (2, 2),
    (3, 5),
    (6, 10),
    (11, 20),
    (21, 50),
    (51, 100),
    (101, math.inf),
]

print("\n===== DEGREE BINS =====")

for lower, upper in bins:

    count = sum(
        lower <= degree <= upper
        for degree in degrees
    )

    print(
        f"{str(lower):>4s} - {str(upper):>4s}: "
        f"{count:4d} proteins "
        f"({100 * count / len(degrees):.2f}%)"
    )


print("\n===== NULL MODEL: POOLING BIAS =====")

print(
    "Synthetic independent Uniform(0,1) scores."
)

print(
    "No biological signal and no actual TxGNN predictions."
)

rng = random.Random(args.seed)

N_SIMULATIONS = args.replicates

test_degrees = [
    1, 2, 5, 10, 20, 50, 100, 136
]

print(
    f"{'Degree':>8s} "
    f"{'Max':>10s} "
    f"{'Mean':>10s} "
    f"{'Top3':>10s} "
    f"{'NoisyOR':>10s} "
    f"{'TheoryMax':>10s}"
)

for degree in test_degrees:

    max_values = []
    mean_values = []
    top3_values = []
    noisy_or_values = []

    for _ in range(N_SIMULATIONS):

        scores = [
            rng.random()
            for _ in range(degree)
        ]

        top3 = sorted(
            scores, reverse=True
        )[:3]

        max_values.append(max(scores))

        mean_values.append(
            statistics.mean(scores)
        )

        top3_values.append(
            statistics.mean(top3)
        )

        noisy_or_values.append(
            1 - math.prod(
                1 - score
                for score in scores
            )
        )

    theoretical_max = degree / (degree + 1)

    print(
        f"{degree:8d} "
        f"{statistics.mean(max_values):10.4f} "
        f"{statistics.mean(mean_values):10.4f} "
        f"{statistics.mean(top3_values):10.4f} "
        f"{statistics.mean(noisy_or_values):10.4f} "
        f"{theoretical_max:10.4f}"
    )

print("\n===== INVESTIGATION COMPLETE =====")

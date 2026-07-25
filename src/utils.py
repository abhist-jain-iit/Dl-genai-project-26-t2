import numpy as np

OPTIONS = ["A", "B", "C", "D", "E"]
LABEL2IDX = {c: i for i, c in enumerate(OPTIONS)}


def build_text(row):
    """Format one row as a single string: prompt + all 5 labeled options."""
    options = " ".join(f"{c}) {row[c]}" for c in OPTIONS)
    return f"{row['prompt']} {options}"


def average_precision_at_3(actual, predicted):
    for i, p in enumerate(predicted[:3]):
        if p == actual:
            return 1.0 / (i + 1)
    return 0.0


def mean_average_precision_at_3(actuals, predicted_rankings):
    scores = [average_precision_at_3(a, p) for a, p in zip(actuals, predicted_rankings)]
    return float(np.mean(scores))


def probs_to_top3(probs):
    """Given a (n_rows, 5) probability matrix, return the top-3 option letters per row, best first."""
    ranked = np.array(OPTIONS)[np.argsort(-probs, axis=1)]
    return [" ".join(row[:3]) for row in ranked]

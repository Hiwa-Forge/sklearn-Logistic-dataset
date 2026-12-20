"""Classification beyond accuracy: logistic regression on digits and diabetes.

Two datasets, one model family, two lessons:
  1. Handwritten digits (0-9, ten balanced classes): a confusion matrix shows
     which digits the model mixes up. Accuracy is easy to read here.
  2. Diabetes (real table, 392 people): the classes are unbalanced. A dummy
     model that always says "no diabetes" is already about 66% accurate yet
     finds zero sick people. Precision, recall, F1 and ROC-AUC show what
     accuracy hides.

Run from the project root:
    python src/classification.py

Outputs:
    figures/digits_samples.png
    figures/digits_confusion_matrix.png
    figures/diabetes_confusion_matrix.png
    figures/diabetes_threshold_tradeoff.png
    figures/diabetes_roc_curve.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render plots to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "diabetes2.csv"
FIGURES_DIR = ROOT / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2

DIABETES_FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
DIABETES_TARGET = "Outcome"


def line(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def part1_digits() -> dict:
    """Classify handwritten digits 0-9 and inspect the confusion matrix."""
    line("Part 1: handwritten digits (10 balanced classes)")

    digits = load_digits()
    X, y = digits.data, digits.target
    print(f"Images: {X.shape[0]}  |  pixels per image: {X.shape[1]} (8x8)  |  classes: 0-9")

    counts = np.bincount(y)
    print("Images per digit:", ", ".join(f"{d}:{counts[d]}" for d in range(10)))
    print(f"Smallest class: {counts.min()}  |  Largest class: {counts.max()}  -> well balanced")

    # stratify=y keeps the same digit mix in the training and test parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train rows: {len(y_train)}  |  Test rows (never seen while training): {len(y_test)}")

    model = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    print(f"Converged: {model.n_iter_[0]} iterations  |  features: {len(model.coef_)}x{model.coef_.shape[1]} weights")

    pred = model.predict(X_test)

    # The same accuracy the old notebook counted by hand with a loop.
    correct_manual = int(np.sum(pred == y_test))
    accuracy_manual = correct_manual / len(y_test) * 100
    accuracy = accuracy_score(y_test, pred) * 100
    print(f"Correct by hand count: {correct_manual} / {len(y_test)} = {accuracy_manual:.2f}%")
    print(f"accuracy_score from sklearn: {accuracy:.2f}%  (must match the hand count)")

    n_class = 10
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, pred, labels=range(n_class), zero_division=0
    )
    print(f"Macro F1 (every digit counts equally): {f1.mean():.4f}")
    print(f"Weighted F1: {f1_score(y_test, pred, average='weighted'):.4f}")

    print()
    print("Per-digit scores on the test rows:")
    print(f"{'digit':>5} {'precision':>9} {'recall':>8} {'f1':>7} {'test rows':>10}")
    for d in range(n_class):
        print(f"{d:>5} {precision[d]:>9.3f} {recall[d]:>8.3f} {f1[d]:>7.3f} {support[d]:>10d}")

    cm = confusion_matrix(y_test, pred, labels=range(n_class))
    print()
    print("Confusion matrix (rows = true digit, columns = predicted digit):")
    print(pd.DataFrame(cm, index=[f"true {d}" for d in range(n_class)], columns=[f"pred {d}" for d in range(n_class)]).to_string())

    # Which mistakes happen most? Only look outside the diagonal.
    mistakes = []
    for true_d in range(n_class):
        for pred_d in range(n_class):
            if true_d != pred_d and cm[true_d, pred_d] > 0:
                mistakes.append((int(cm[true_d, pred_d]), true_d, pred_d))
    mistakes.sort(reverse=True)
    total_mistakes = len(y_test) - correct_manual
    print()
    print(f"Total mistakes: {total_mistakes} of {len(y_test)}")
    print("Most common mix-ups (true -> predicted: count):")
    for count, true_d, pred_d in mistakes[:6]:
        print(f"  {true_d} -> {pred_d}: {count}")

    worst_digit = int(np.argmin(recall))
    print(f"Lowest recall: digit {worst_digit} (found {recall[worst_digit] * 100:.1f}% of its test images)")

    # ---- figures for part 1 ----
    fig, axes = plt.subplots(4, 5, figsize=(9, 7.6))
    shown = 0
    for d in range(10):
        idx = np.flatnonzero(y == d)[:2]
        for k in idx:
            ax = axes[shown // 5, shown % 5]
            ax.imshow(X[k].reshape(8, 8), cmap="gray_r")
            ax.set_title(f"label: {d}", fontsize=10)
            ax.axis("off")
            shown += 1
    fig.suptitle("Digits dataset: 20 of the 1,797 small 8x8 images", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "digits_samples.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_class), labels=[str(d) for d in range(n_class)])
    ax.set_yticks(range(n_class), labels=[str(d) for d in range(n_class)])
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title(f"Digits: confusion matrix on {len(y_test)} unseen test images")
    threshold = cm.max() / 2
    for i in range(n_class):
        for j in range(n_class):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center", fontsize=10,
                color="white" if cm[i, j] > threshold else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="number of images")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "digits_confusion_matrix.png", dpi=130)
    plt.close(fig)

    return {
        "accuracy": accuracy,
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted")),
        "test_rows": int(len(y_test)),
        "mistakes": int(total_mistakes),
        "worst_digit": worst_digit,
        "worst_recall": float(recall[worst_digit]),
    }


def part2_diabetes() -> dict:
    """Predict diabetes on a small real table and look past accuracy."""
    line("Part 2: diabetes (two unbalanced classes)")

    df = pd.read_csv(DATA_FILE)
    print(f"Rows: {df.shape[0]}  |  Columns: {df.shape[1]}  |  Missing cells: {int(df.isna().sum().sum())}")

    class_counts = df[DIABETES_TARGET].value_counts().sort_index()
    n_no, n_yes = int(class_counts[0]), int(class_counts[1])
    n = len(df)
    print(f"Outcome 0 (no diabetes): {n_no} ({n_no / n * 100:.1f}%)")
    print(f"Outcome 1 (diabetes):    {n_yes} ({n_yes / n * 100:.1f}%)")
    print(f"Ratio majority : minority = {n_no / n_yes:.2f} : 1  -> unbalanced")

    zero_counts = (df[DIABETES_FEATURES] == 0).sum()
    zero_counts = zero_counts[zero_counts > 0]
    print(
        "Zero values in the inputs: "
        + ", ".join(f"{name} {int(count)}" for name, count in zero_counts.items())
        + " (no pregnancy is a valid value; all other inputs are above zero)"
    )

    X = df[DIABETES_FEATURES]
    y = df[DIABETES_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train rows: {len(y_train)}  |  Test rows: {len(y_test)}")
    print(
        "Diabetes cases  ->  train: "
        f"{int((y_train == 1).sum())}  |  test: {int((y_test == 1).sum())}"
    )

    # A pipeline: first scale every feature to similar units, then fit logistic
    # regression. The scaler learns its numbers from the training rows only.
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
        ]
    )
    model.fit(X_train, y_train)
    classifier = model.named_steps["classifier"]
    print(f"Converged in {classifier.n_iter_[0]} iterations  |  weights: {len(classifier.coef_[0])} features")

    # Baseline: the dumbest possible model. It always answers "no diabetes".
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    dummy_acc = accuracy_score(y_test, dummy_pred) * 100
    dummy_recall = recall_score(y_test, dummy_pred, zero_division=0) * 100

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    accuracy = accuracy_score(y_test, pred) * 100
    precision = precision_score(y_test, pred, zero_division=0)
    recall = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, proba)
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    print()
    print("Results on the unseen test rows (threshold 0.50):")
    print(f"  accuracy : {accuracy:6.2f}%   (share of all test people classified correctly)")
    print(f"  precision: {precision:6.3f}    (of people flagged as diabetes, how many really have it)")
    print(f"  recall   : {recall:6.3f}    (of people who really have diabetes, how many we catch)")
    print(f"  F1       : {f1:6.3f}    (harmonic mean of precision and recall)")
    print(f"  ROC-AUC  : {auc:6.3f}    (0.5 = random ranking, 1.0 = perfect ranking)")
    print(f"  specificity: {specificity:6.3f} (of healthy people, how many we correctly leave alone)")
    print()
    print("Confusion matrix (rows = actual, columns = predicted):")
    cm = np.array([[tn, fp], [fn, tp]])
    print(pd.DataFrame(cm, index=["actual no diabetes", "actual diabetes"], columns=["pred no diabetes", "pred diabetes"]).to_string())
    print(f"  TN = {tn:2d}  FP = {fp:2d}  FN = {fn:2d}  TP = {tp:2d}")

    print()
    print("Why accuracy alone can lie:")
    print(f"  Dummy model (always 'no diabetes'): accuracy {dummy_acc:5.2f}%  |  recall {dummy_recall:5.1f}%  |  catches 0 of {int((y_test == 1).sum())} diabetes cases")
    print(f"  Logistic regression               : accuracy {accuracy:5.2f}%  |  recall {recall * 100:5.1f}%  |  catches {tp} of {int((y_test == 1).sum())} diabetes cases")

    print()
    print("Full report on the test rows:")
    print(classification_report(y_test, pred, target_names=["no diabetes", "diabetes"], digits=3, zero_division=0))

    # Coefficients live on the scaled features, so they are comparable with each other.
    coefs = pd.Series(classifier.coef_[0], index=DIABETES_FEATURES).sort_values(key=np.abs, ascending=False)
    print("What the model weights (change in log-odds for +1 standard deviation):")
    for name, value in coefs.items():
        print(f"  {name:<26} {value:+.3f}")
    print(f"  intercept                  {classifier.intercept_[0]:+.3f}")

    # ---- threshold view: accuracy stays flat while recall moves a lot ----
    thresholds = np.arange(0.05, 0.96, 0.01)
    rows = []
    for t in thresholds:
        p = (proba >= t).astype(int)
        rows.append(
            (
                t,
                precision_score(y_test, p, zero_division=0),
                recall_score(y_test, p, zero_division=0),
                f1_score(y_test, p, zero_division=0),
                accuracy_score(y_test, p),
            )
        )
    curve = pd.DataFrame(rows, columns=["threshold", "precision", "recall", "f1", "accuracy"])

    example_t = 0.30
    row = curve.iloc[(curve["threshold"] - example_t).abs().argsort()[:1]].iloc[0]
    print()
    print(f"For example, at threshold {row['threshold']:.2f} (only to show the trade-off, not tuned on test):")
    print(f"  precision {row['precision']:.3f}  |  recall {row['recall']:.3f}  |  F1 {row['f1']:.3f}  |  accuracy {row['accuracy'] * 100:.2f}%")

    print()
    print("Five unseen test people (risk = predicted probability of diabetes):")
    for i in range(5):
        person = X_test.iloc[i]
        print(
            f"  glucose {person['Glucose']:>3.0f} | BMI {person['BMI']:>4.1f} | age {person['Age']:>2.0f}"
            f"  ->  risk {proba[i] * 100:5.1f}%  |  predicted {pred[i]}  |  actual {int(y_test.iloc[i])}"
        )

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(curve["threshold"], curve["precision"], label="precision", color="#1f77b4")
    ax.plot(curve["threshold"], curve["recall"], label="recall (catch sick people)", color="#d62728")
    ax.plot(curve["threshold"], curve["f1"], label="F1", color="#2ca02c")
    ax.plot(curve["threshold"], curve["accuracy"], label="accuracy", color="#7f7f7f", linestyle="--")
    ax.axvline(0.5, color="black", linewidth=1, linestyle=":")
    ax.text(0.51, 0.03, "default threshold 0.50", fontsize=9)
    ax.set_xlabel("Decision threshold: flag diabetes when predicted probability is at least ...")
    ax.set_ylabel("Score on the test rows")
    ax.set_title("Diabetes: accuracy looks steady while recall changes")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "diabetes_threshold_tradeoff.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, color="#1f77b4", linewidth=2, label=f"Logistic regression (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random guessing (AUC = 0.5)")
    ax.set_xlabel("False positive rate: healthy people flagged as diabetes")
    ax.set_ylabel("True positive rate (recall): sick people correctly flagged")
    ax.set_title("Diabetes: ROC curve on the test rows")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "diabetes_roc_curve.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["no diabetes", "diabetes"]
    ax.set_xticks([0, 1], labels=[f"pred: {x}" for x in labels])
    ax.set_yticks([0, 1], labels=[f"actual: {x}" for x in labels])
    ax.set_title(f"Diabetes: confusion matrix on {len(y_test)} unseen test people")
    notes = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{notes[i][j]} = {cm[i, j]}", ha="center", va="center",
                fontsize=13, color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="number of people")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "diabetes_confusion_matrix.png", dpi=130, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    return {
        "n": n, "n_no": n_no, "n_yes": n_yes,
        "test_rows": int(len(y_test)), "test_yes": int((y_test == 1).sum()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": accuracy, "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "auc": float(auc), "specificity": float(specificity),
        "dummy_acc": float(dummy_acc), "dummy_recall": float(dummy_recall),
        "example_threshold": float(row["threshold"]),
        "example_precision": float(row["precision"]), "example_recall": float(row["recall"]),
        "example_f1": float(row["f1"]), "example_acc": float(row["accuracy"]) * 100,
        "coefs": {k: float(v) for k, v in coefs.items()}, "intercept": float(classifier.intercept_[0]),
    }


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    # On Windows the console may not be UTF-8; keep printed output ASCII-only.
    digits = part1_digits()
    diabetes = part2_diabetes()

    line("Summary")
    print(f"Digits  : accuracy {digits['accuracy']:.2f}%  |  macro F1 {digits['macro_f1']:.4f}  |  {digits['mistakes']} mistakes on {digits['test_rows']} test images")
    print(f"Diabetes: accuracy {diabetes['accuracy']:.2f}%  |  precision {diabetes['precision']:.3f}  |  recall {diabetes['recall']:.3f}  |  F1 {diabetes['f1']:.3f}  |  ROC-AUC {diabetes['auc']:.3f}")
    print(f"Dummy   : accuracy {diabetes['dummy_acc']:.2f}%  |  recall {diabetes['dummy_recall']:.0f}%  (always says 'no diabetes')")
    print(f"Figures written to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()

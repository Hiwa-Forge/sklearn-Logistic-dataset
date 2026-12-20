# Classification Beyond Accuracy: Logistic Regression on Digits and Diabetes

A small, complete machine learning project about **classification**. The same model family is trained on two very different tables:

1. **Handwritten digits (0–9).** Ten balanced classes, a very clear task. A confusion matrix shows which digits the model mixes up.
2. **Diabetes (yes / no).** Two unbalanced classes. Here a lazy model that always answers "no diabetes" is already about 67% accurate and still finds **zero** sick people. This part shows why accuracy alone is not enough, and how precision, recall, F1, ROC-AUC and the decision threshold tell the rest of the story.

No shortcuts: every number below comes from running `src/classification.py`.

## Part 1 — Handwritten digits

The `digits` dataset built into scikit-learn: 1,797 small 8×8 grayscale images, each with its correct label from 0 to 9. There are between 174 and 183 images per digit, so the classes are well balanced.

- Features: 64 pixel values per image (8×8).
- Split: 80% train (1,437 images) and 20% test (360 images), **stratified** so both parts keep the same digit mix. `random_state=42`.
- Model: `LogisticRegression(max_iter=5000)` — 10 sets of 64 weights, one set per digit. It converged in 155 iterations.

### Results on the 360 unseen test images

| Measure | Value |
|---|---|
| Correct images | 345 of 360 |
| Accuracy (counted by hand with a loop) | **95.83%** (matches `accuracy_score`) |
| Macro F1 (every digit counts equally) | **0.9581** |
| Weighted F1 | 0.9584 |
| Mistakes | 15 |

Per-digit scores on the test rows:

| Digit | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| 0 | 1.000 | 0.972 | 0.986 | 36 |
| 1 | 0.889 | 0.889 | 0.889 | 36 |
| 2 | 0.972 | 1.000 | 0.986 | 35 |
| 3 | 0.949 | 1.000 | 0.974 | 37 |
| 4 | 0.947 | 1.000 | 0.973 | 36 |
| 5 | 0.973 | 0.973 | 0.973 | 37 |
| 6 | 1.000 | 0.972 | 0.986 | 36 |
| 7 | 1.000 | 0.972 | 0.986 | 36 |
| 8 | 0.857 | 0.857 | 0.857 | 35 |
| 9 | 1.000 | 0.944 | 0.971 | 36 |

What the confusion matrix says:

- Almost every picture lands on the diagonal (true digit = predicted digit).
- The two hardest digits are **8** (lowest recall, 85.7%) and **1** (F1 0.889).
- The most common mix-ups are **8 → 1** (4 images) and **1 → 8** (3 images). A handwritten 8 with a thin middle and a 1 with a heavy base look alike at 8×8 pixels.
- The other mistakes are single images: 9 → 8, 9 → 4, 8 → 5, 7 → 4, 5 → 3, 6 → 8, 1 → 3, 0 → 2.

## Part 2 — Diabetes: why accuracy can lie

The file `data/diabetes2.csv` is a real table of 392 people with 8 inputs and one answer column, `Outcome` (0 = no diabetes, 1 = diabetes). It is a cleaned 392-row version of the well-known Pima diabetes table.

- Rows: 392 · Columns: 9 · Missing cells: 0.
- `Outcome`: **262 people without diabetes (66.8%)** and **130 with diabetes (33.2%)** — about 2 : 1, so the classes are unbalanced.
- The inputs are `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`.
- No impossible zeros: `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` and `BMI` are all above zero. The only zeros in the inputs are 56 in `Pregnancies`, which simply means no pregnancy.
- Split: 80% train (313 people, 104 with diabetes) and 20% test (79 people, 26 with diabetes), stratified. `random_state=42`.
- Model: a pipeline that first scales every input with `StandardScaler` (learned from the training rows only), then fits `LogisticRegression(max_iter=5000)`. Default decision threshold: 0.5.

### Results on the 79 unseen test people

| Measure | Logistic regression | Dummy: always "no diabetes" |
|---|---|---|
| Accuracy | **83.54%** | 67.09% |
| Precision (of people flagged, how many really have it) | **0.783** | — (never flags anyone) |
| Recall (of sick people, how many we catch) | **0.692** (18 of 26) | 0.0% (0 of 26) |
| F1 (balance of precision and recall) | **0.735** | 0 |
| ROC-AUC (ranking quality; 0.5 = random) | **0.888** | 0.5 |
| Specificity (of healthy people, how many left alone) | 0.906 | 1.000 |

Confusion matrix on the test rows:

| | Predicted: no diabetes | Predicted: diabetes |
|---|---|---|
| **Actual: no diabetes** | TN = 48 | FP = 5 |
| **Actual: diabetes** | FN = 8 | TP = 18 |

The point of the dummy row: it gets **67% accuracy** without learning anything, simply because two out of three people in the table do not have diabetes. Its recall is zero — it sends every sick person home. A single accuracy number would make that look "not bad"; precision, recall and F1 expose it at once.

### The threshold is a choice, not a law

`predict()` uses a probability cut-off of 0.50. Moving the cut-off does not change the model, it changes how careful we are:

| Threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| 0.30 (example) | 0.639 | 0.885 | 0.742 | 79.75% |
| 0.50 (default) | 0.783 | 0.692 | 0.735 | 83.54% |

At 0.30 the model catches 88.5% of the diabetes cases instead of 69.2%, at the price of more false alarms and a lower accuracy. The 0.30 row is only an illustration of the trade-off: it was read from the test set, so it is **not** a tuned model. A real threshold should be picked on separate validation data, together with a doctor or the person who will use the result.

### What the model weights

Because the inputs are scaled, the weights can be compared with each other. Each number is the change in **log-odds** of diabetes for +1 standard deviation in that input, holding the others fixed:

| Input | Weight (log-odds) |
|---|---|
| Glucose | **+1.107** |
| BMI | +0.392 |
| Age | +0.362 |
| DiabetesPedigreeFunction | +0.327 |
| Pregnancies | +0.197 |
| SkinThickness | +0.150 |
| Insulin | −0.136 |
| BloodPressure | −0.019 |
| Intercept | −0.950 |

`Glucose` stands out as the strongest signal by far. The small negative weight on `Insulin` and near-zero weight on `BloodPressure` look surprising; they come from the model holding all other inputs fixed while the inputs are related to each other. These weights describe associations in this table, **not** cause and effect.

### Five unseen test people

| Glucose | BMI | Age | Predicted risk | Predicted | Actual |
|---|---|---|---|---|---|
| 187 | 33.9 | 34 | 87.7% | 1 | 1 |
| 122 | 35.9 | 26 | 23.7% | 0 | 0 |
| 157 | 25.6 | 24 | 27.4% | 0 | 0 |
| 136 | 28.3 | 42 | 49.6% | 0 | 1 |
| 117 | 34.5 | 40 | 25.3% | 0 | 1 |

The fourth person is a near miss: 49.6% is just below the 0.50 cut-off, so the model said "no" although the true answer was "yes". This is exactly what a threshold controls.

## Figures

![Sample images from the digits dataset](figures/digits_samples.png)

Twenty of the 1,797 images. Each one is only 8×8 grey pixels, which is why some 1s and 8s are genuinely hard to tell apart.

![Confusion matrix for handwritten digits](figures/digits_confusion_matrix.png)

Rows are the true digit, columns are what the model said. A perfect model would have numbers only on the diagonal. Dark squares off the diagonal are the mix-ups.

![Confusion matrix for diabetes](figures/diabetes_confusion_matrix.png)

The four boxes of a binary confusion matrix: TN and TP are correct answers, FP are false alarms and FN are missed diabetes cases.

![Precision, recall, F1 and accuracy at different thresholds](figures/diabetes_threshold_tradeoff.png)

Between thresholds 0.2 and 0.8 the grey dashed accuracy line moves between about 70% and 85%, while the red recall line drops from 92.3% to 38.5%. Accuracy alone hides that change; the other lines do not.

![ROC curve for diabetes](figures/diabetes_roc_curve.png)

The ROC curve shows the trade-off for every possible threshold. The further the blue line bends towards the top-left corner, the better the model ranks sick people above healthy ones. AUC = 0.888.

## How to run

```bash
pip install -r requirements.txt
python src/classification.py
```

The script prints every number shown above and writes the five figures into `figures/`.

## Project structure

```
classification/
  data/diabetes2.csv              the diabetes table (392 people)
  figures/                        pictures made by the script
  src/classification.py           the whole project in one readable file
  requirements.txt                libraries needed to run it
  LICENSE                         MIT
```

The digits images come from scikit-learn's built-in `load_digits()`, so no extra data file is needed for Part 1.

## Honest limitations

- Every score comes from **one fixed train/test split**, not cross-validation. Another split gives slightly different numbers.
- The diabetes test set is small: 79 people, 26 of them with diabetes. One person more or less moves recall by about 4 percentage points.
- The 392-row table comes from one group of people (Pima heritage, women, mostly adults) and may not describe anyone else. This is a learning project, **not medical advice**.
- The 0.30 threshold is shown only to explain the trade-off; it was not tuned properly on validation data.
- `StandardScaler` + logistic regression is a strong, simple baseline; no other models or hyperparameters were tried in this project.
- `diabetes2.csv` is the cleaned copy that was already in the source material; 56 zeros in `Pregnancies` are kept because "zero pregnancies" is a real value there.

## License

MIT

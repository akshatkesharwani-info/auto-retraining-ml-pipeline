# Auto-Retraining ML Pipeline

A churn model pipeline that watches new data for drift, retrains when it needs to, and promotes the new model only if it beats the current one on fresh rows. It was run on the real Telco Customer Churn data (7,043 customers) with drift added on purpose to 3 of 4 new batches.

![Accuracy: no retraining vs auto-retraining](accuracy_over_batches.png)

## Problem

A churn model trained once slowly gets worse when new customers look different from the old ones, and nobody notices until the business loses money.

## What the pipeline does

1. Trains model v1 on 45% of the data and saves it in a small model registry (`registry.json`)
2. Takes 4 new batches (about 969 customers each) and, for each one, checks drift on the number columns with **PSI** (above 0.2 = big change) and the **KS test**
3. Checks how the current champion model does on the new batch (an accuracy drop of more than 5 points is a problem)
4. If drift or an accuracy drop is found, trains a challenger on old data + the batch (the new batch counts 3x because recent data matters more)
5. Promotes the challenger only if it beats the champion by at least 1 point of accuracy on a held-out 30% of the batch, otherwise keeps the champion
6. Writes every decision to `retraining_log.csv`

## The 4 batches

| Batch | What changed (simulated) | Max PSI | Champion accuracy | What the pipeline did |
|---|---|---|---|---|
| 1 | Nothing, normal data | 0.013 | 0.790 (v1) | No problem found, kept v1 |
| 2 | Prices up 35%, newer customers (feature drift) | 2.197 | 0.784 (v1) | Drift found, retrained, challenger 0.801, promoted v2 |
| 3 | New rule for who leaves: expensive and newer customers leave more (concept drift) | 0.011 | 0.746 (v2) | Accuracy dropped 6.1 points, retrained, challenger 0.835, promoted v3 |
| 4 | Prices up again + the same new leaving rule | 1.141 | 0.839 (v3) | Drift found, retrained, challenger 0.849, promoted v4 |

Batch 3 is the interesting one: the feature columns looked normal (PSI 0.011), so only the live accuracy check caught the problem.

## Results (from the executed run)

| Metric | Value |
|---|---|
| Data | Real Telco Customer Churn, 7,043 rows, 30 features after encoding, 26.5% churn (always guessing "no churn" scores 73.5%) |
| Model v1 on its own validation set | accuracy 0.807, F1 0.588 |
| Batches processed / retrained | 4 / 3 |
| Models in the registry | 4 (current champion: v4) |

**v1 never retrained vs final champion (v4), on the held-out part of each batch:**

| Batch | v1 never retrained | Final champion (v4) |
|---|---|---|
| 1 | 0.790 | 0.780 |
| 2 | 0.784 | 0.760 |
| 3 | 0.749 | 0.839 |
| 4 | 0.770 | 0.849 |

On the two batches with the new leaving rule (3 and 4), the retrained champion is about 8 points better (+8.9 and +7.9). On the older-looking batches (1 and 2) it is 1 to 2.4 points worse, so the retrained model trades a little accuracy on old behaviour for a lot on new behaviour.

## Project update checklist

- **Evaluation and accuracy:** every comparison uses a held-out 30% of each batch that is never used for training (history only receives the 70% training part). Accuracy and F1 are logged for every version.
- **Source citations for RAG responses:** not applicable, this project has no LLM or RAG part.
- **Cost and latency tracking:** no paid API is used, so the cost is zero. Training time per model was not measured in this run.
- **Fallbacks when it does not know the answer:** if the challenger is not clearly better, the old champion stays live (the 1-point promotion rule), and every model version stays saved in the registry.

## STAR summary

- **Situation:** A churn model trained once loses accuracy when customer data changes, and the drop goes unnoticed.
- **Task:** Build a pipeline that detects drift, retrains, and only replaces the live model when the new one is better.
- **Action:** Wrote PSI and KS drift checks, a live accuracy check, a challenger training step with recent data weighted 3x, a 1-point promotion rule on held-out rows, and a JSON model registry.
- **Result:** On real Telco churn data with simulated drift, the pipeline retrained 3 times in 4 batches; after a concept-drift batch dropped accuracy by 6.1 points, the new champion scored 0.839 against 0.749 for the never-retrained model (+8.9 points), and +7.9 points on the next batch.

## How to run

1. Open `auto_retraining_ml_pipeline.ipynb` in Google Colab.
2. Click Runtime > Run all.
3. No API key is needed. The Telco data downloads from the internet (if it cannot, the notebook makes a small fake sample instead).

## Files

| File | What it is |
|---|---|
| `auto_retraining_ml_pipeline.ipynb` | The Colab notebook with the full run |
| `accuracy_over_batches.png` | Chart of v1 vs the final champion on each batch |
| `requirements.txt` | Python packages |

The notebook also writes `models/` (4 saved models and `registry.json`) and `retraining_log.csv` when it runs.

## Limitations

- **The drift is simulated.** Batches 2, 3 and 4 were changed on purpose (prices, tenure, and who churns), so the results show the pipeline reacts to drift, not how real customer behaviour changes over time.
- **Two of the three promotions were thin.** Batch 2 promoted v2 by 1.7 points and batch 4 promoted v4 by 1.0 point, each on about 290 test rows (1 point is about 3 customers), which is within noise. Only batch 3 (+8.9 points) was a clear win. A real version should use a significance test instead of a fixed 1-point margin.
- **The registry accuracy column is not comparable across versions.** v1 was measured on the original validation set and v2 to v4 on the test part of different batches.
- **Precision and recall are modest.** F1 on the churn class is 0.59 for v1 and 0.72 for v4, so many churners are still missed.
- **The final champion is worse on old behaviour.** v4 scores lower than v1 on batches 1 and 2.

## Skills

Python, scikit-learn, pandas, model drift detection (PSI, KS test), model registry, champion/challenger testing, MLOps, matplotlib

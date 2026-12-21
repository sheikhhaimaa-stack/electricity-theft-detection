# Electricity Theft Detection on SGCC Smart-Meter Data

Gap-aware, cost-optimised XGBoost for detecting non-technical losses (electricity theft), evaluated with a leakage-free protocol on the SGCC dataset: 42,372 customers, 1,034 daily readings, 8.5% theft.

**Group 2:** Midhat Fatima, Aima Shaikh, Fatima Rizvi and Hafsa Kashif. Department of Electrical Engineering, PNEC, NUST. Machine Learning Complex Engineering Problem, December 2026.

Full write-up: [report/report.pdf](report/report.pdf)

## Results

Mean over 5 stratified splits. Cost assumes an undetected thief costs 10 times a wasted inspection; lower is better.

| Model | PR-AUC | ROC-AUC | Cost per customer |
|---|---|---|---|
| **Proposed Gap-XGB** | **0.418 ± 0.021** | **0.830 ± 0.007** | **0.444 ± 0.014** |
| XGBoost | 0.355 ± 0.020 | 0.790 ± 0.010 | 0.502 ± 0.005 |
| RBF-SVM | 0.285 ± 0.010 | 0.759 ± 0.008 | 0.537 ± 0.010 |
| Baseline logistic regression | 0.275 ± 0.012 | 0.750 ± 0.009 | 0.553 ± 0.016 |
| LSTM | 0.231 ± 0.012 | 0.714 ± 0.011 | 0.609 ± 0.027 |

Gap-XGB adds three meter-gap features (missing fraction, longest gap, number of gap blocks) to 42 consumption features.

![Precision-recall curves](results/fig_pr_curves.png)

### Do the other models benefit from the gap features?

Follow-up check done after the report (`src/gap_fairness.py`), using the same customers, splits and cost rule. Mean PR-AUC over 5 seeds:

| Model | 42 features | 45 features (gap added) |
|---|---|---|
| Logistic regression | 0.275 | 0.280 |
| RBF-SVM | 0.285 | 0.296 |
| XGBoost | 0.355 | **0.418** (Gap-XGB) |

With identical settings, adding the gap features raised XGBoost from 0.348 to 0.418. Logistic regression and the SVM were not re-tuned for 45 features, and the LSTM was not tested because it reads daily sequences.

### Limitations

- Part of the gain depends on missing-data patterns. When extra readings are removed from the test data, Gap-XGB falls below plain XGBoost.
- Missing readings should not be read as a causal sign of theft without field validation.

### Reproducibility check

A full rerun on Google Colab (2 CPU cores, same package versions) selected the same hyper-parameters and gave Gap-XGB a PR-AUC of 0.420 ± 0.018 and a cost of 0.437 ± 0.011, with the same model ranking on both. The seed-0 McNemar comparison with the LSTM was not stable: it favoured Gap-XGB in the original run and the LSTM in the rerun.

## Run it

Python 3.13, CPU only. Allow 35-45 minutes on 2 cores, or about an hour on free Colab.

```bash
pip install -r requirements.txt
python src/download_data.py    # downloads and rebuilds the SGCC data (needs git and unzip)
python src/eda.py              # dataset statistics and figures
python src/tune.py             # hyper-parameter search on a separate 20% partition
python src/run_experiments.py  # all models, ablations and robustness, seeds 0-4
python src/analysis.py         # all result tables and figures
python src/gap_fairness.py     # follow-up: gap features given to LR and SVM as well
```

`run_experiments.py` skips models already listed in `results/runs.csv`. To retrain from scratch, first delete `results/runs.csv` and `results/robustness.csv`.

To run in Colab, open [`colab_run.ipynb`](colab_run.ipynb).

## Layout

| Path | Contents |
|---|---|
| `src/` | Data loading, features, models, experiments and analysis |
| `models/` | Saved seed-0 models |
| `results/` | Figures, tables, logs and test scores for the main run |
| `report/` | Project report (PDF) |

## Protocol

- 20% of customers form a tuning partition used only by `tune.py`.
- The other 80% are split 60/20/20 into train, validation and test, stratified by customer, with seeds 0-4.
- Preprocessing uses each customer's own row only. Scalers and SMOTE are fitted on training data only.
- Decision thresholds are chosen on validation data only.

## Data

The SGCC dataset is not included here because its source carries no explicit licence. `src/download_data.py` fetches it from [henryRDlab/ElectricityTheftDetection](https://github.com/henryRDlab/ElectricityTheftDetection). If you use the data, cite:

> Z. Zheng, Y. Yang, X. Niu, H.-N. Dai, Y. Zhou, "Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection to Secure Smart Grids," *IEEE Trans. Ind. Informat.*, vol. 14, no. 4, pp. 1606-1615, 2018. doi:10.1109/TII.2017.2785963

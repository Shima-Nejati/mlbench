# mlbench 🤖📊

A reusable, config-driven CLI for benchmarking machine learning models across multiple datasets.
Designed to make it easy to **add new models or datasets in seconds** — no code changes required.

---

## Quickstart

```bash
git clone https://github.com/your-username/mlbench
cd mlbench
pip install -r requirements.txt
python main.py
```

---

## Example Output

```
==================================================
  mlbench — ML Benchmark Suite
==================================================
Config  : configs/default.yaml
Datasets: ['iris', 'titanic', 'adult_income']
Models  : ['LogisticRegression', 'RandomForest', 'XGBoost', 'LightGBM', 'MLP']

Dataset: iris
──────────────────────────────────────────────────
  ▶ LogisticRegression       ✓  acc=0.9667  time=0.021s
  ▶ RandomForest             ✓  acc=0.9667  time=0.183s
  ▶ XGBoost                  ✓  acc=0.9667  time=0.052s
  ▶ LightGBM                 ✓  acc=0.9667  time=0.041s
  ▶ MLP                      ✓  acc=0.9667  time=0.312s
...

Results saved → reports/results.csv
Report saved  → reports/report.md
```

---

## Results Table (sample)

| dataset | model | accuracy | f1 | roc_auc | train_time_s |
|---|---|---|---|---|---|
| iris | XGBoost | 0.9667 | 0.9666 | 0.9978 | 0.052 |
| iris | LogisticRegression | 0.9667 | 0.9666 | 0.9976 | 0.021 |
| titanic | RandomForest | 0.8156 | 0.7994 | 0.8732 | 0.191 |
| adult_income | LightGBM | 0.8741 | 0.8109 | 0.9287 | 1.203 |

---

## CLI Options

```bash
# Use a custom config
python main.py --config configs/default.yaml

# Run only specific datasets
python main.py --datasets iris titanic

# Run only specific models
python main.py --models XGBoost LightGBM

# Skip Markdown report
python main.py --no-report
```

---

## Project Structure

```
mlbench/
├── configs/
│   └── default.yaml        # datasets, models, metrics, output paths
├── benchmarks/
│   ├── datasets.py          # dataset loaders (iris, titanic, adult_income)
│   ├── models.py            # model registry (5 models)
│   ├── runner.py            # core benchmark loop
│   └── reporter.py          # CSV + Markdown report generator
├── reports/                 # auto-generated output
│   ├── results.csv
│   └── report.md
├── .github/workflows/
│   └── benchmark.yml        # GitHub Actions: run on every push
├── main.py                  # CLI entry point
└── requirements.txt
```

---

## How to Add a New Model

1. Open `benchmarks/models.py`
2. Add a factory function:
```python
def _my_model(params: dict):
    from mylib import MyClassifier
    return MyClassifier(**params)
```
3. Register it:
```python
registry = {
    ...
    "MyModel": _my_model,
}
```
4. Enable it in `configs/default.yaml`:
```yaml
models:
  - name: MyModel
    enabled: true
    params:
      some_param: 42
```

That's it — no other changes needed.

---

## How to Add a New Dataset

1. Open `benchmarks/datasets.py`
2. Add a loader function that returns `(X, y)`:
```python
def _load_my_dataset():
    # load, clean, encode
    return X, y
```
3. Register it in `load_dataset()`:
```python
loaders = {
    ...
    "my_dataset": _load_my_dataset,
}
```
4. Add it to `configs/default.yaml`:
```yaml
datasets:
  - name: my_dataset
    source: custom
    task: classification
```

---

## CI / GitHub Actions

Every push to `main` automatically runs the full benchmark suite and uploads `reports/` as a downloadable artifact. See `.github/workflows/benchmark.yml`.

---

## Stack

| Library | Purpose |
|---|---|
| scikit-learn | Models + metrics |
| xgboost / lightgbm | Gradient boosting |
| pandas / numpy | Data handling |
| pyyaml | Config parsing |
| seaborn | Titanic dataset loader |

---

*Built as a portfolio project demonstrating reusable ML tooling.*

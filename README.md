# PD Model Validation

A fictional bank submits a deliberately flawed probability-of-default model. The checks look for coding and modelling errors using 80 quarters of synthetic data.

This is a practice exercise I did in my spare time. Codex and Google Antigravity wrote and revised much of the code.

## Run the checks

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.lock.txt
python validation/independent_validation.py
python validation/implementation_checks.py
python validation/statistical_diagnostics.py
python validation/expanded_diagnostics.py
```

Results are written to JSON files in `validation/`.

The submitted model, data and methodology are in `pd_model_submission/`. `generate_pd_data.py` recreates the synthetic CSV; rerun the checks if you replace it.

[MIT license](LICENSE).

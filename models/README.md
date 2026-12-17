Trained models are written here by `make train` or `scripts/train_cli.py --out models/best`.

Each run produces `model.joblib` (estimator + featuriser + classes) and
`model_card.json`. Artefacts are git-ignored: retrain rather than commit them.

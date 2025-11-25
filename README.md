# ai-test-harness (advanced)

Opinionated, advanced scaffold to learn AI integration, CI/CD, and Git workflows.

Features
- Small scikit-learn text classifier as an example AI component (train/save/load/predict).
- CLI to train a model and run predictions.
- Pytest tests exercising training and inference.
- Development requirements (mypy, flake8, black) and example GitHub Actions CI that runs lint, type checks and tests.
- Dockerfile to containerize the app for CI or experiments.

Quick setup (Windows PowerShell)

    cd c:\Code\ai_test_harness
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements-dev.txt

Run tests 

    pytest -q

Train a model locally (small demo dataset)

    python -m ai_test_harness.cli train --output model.joblib

Predict single sentence

    python -m ai_test_harness.cli predict --model model.joblib --text "I love this product"

CI
- The GitHub Actions workflow runs lint, mypy and pytest on pushes and PRs.

Notes
- This scaffold is intentionally small but realistic. You can extend the model, add data, or swap to an API-based LLM flow.

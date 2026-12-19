
import json
import hashlib
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
)

from app.input_validation import (
    validate_input,
    load_config,
)


ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "eval" / "eval.csv"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

VERSIONS = ["v1", "v2", "v3"]

LABELS = [
    "ops",
    "pds",
    "payments",
    "termination",
    "personal_data",
]


def get_file_hash(path):
    """Вычисляет SHA-256 файла."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def evaluate(version):
    """Оценивает модель на независимом наборе."""

    model_path = (
        MODELS_DIR / f"model_{version}.joblib"
    )

    model = joblib.load(model_path)

    df = pd.read_csv(
        EVAL_PATH,
        keep_default_na=False,
        dtype=str,
    )

    config = load_config()
    records = []

    for row in df.itertuples(index=False):

        is_valid, error = validate_input(row.text)

        if is_valid:
            predicted = model.predict([row.text])[0]
        else:
            predicted = "invalid"

        records.append({
            "id": row.id,
            "text": row.text,
            "expected_label": row.expected_label,
            "predicted_label": predicted,
            "case_type": row.case_type,
            "input_valid": is_valid,
            "validation_error": error,
            "correct": predicted == row.expected_label,
        })

    results = pd.DataFrame(records)

    # Валидные обращения для оценки классификации
    valid = results[
        results["expected_label"] != "invalid"
    ]

    # Невалидные обращения для проверки защиты
    invalid = results[
        results["expected_label"] == "invalid"
    ]

    accuracy = accuracy_score(
        valid["expected_label"],
        valid["predicted_label"],
    )

    macro_f1 = f1_score(
        valid["expected_label"],
        valid["predicted_label"],
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    rejection_rate = float(
        (invalid["predicted_label"] == "invalid").mean()
    )

    metrics = {
        "model_version": version,
        "eval_version": config["eval_version"],
        "eval_hash": get_file_hash(EVAL_PATH),
        "config_hash": get_file_hash(
            ROOT / "eval" / "quality_config.json"
        ),
        "model_hash": get_file_hash(model_path),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "invalid_rejection_rate": rejection_rate,
        "total_cases": len(results),
        "valid_cases": len(valid),
        "invalid_cases": len(invalid),
    }

    # Сохраняем результаты отдельных запросов
    results.to_csv(
        ARTIFACTS_DIR / f"eval_predictions_{version}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Сохраняем матрицу ошибок
    matrix_labels = LABELS + ["invalid"]

    matrix = confusion_matrix(
        valid["expected_label"],
        valid["predicted_label"],
        labels=matrix_labels,
    )

    pd.DataFrame(
        matrix,
        index=matrix_labels,
        columns=matrix_labels,
    ).to_csv(
        ARTIFACTS_DIR / f"eval_confusion_{version}.csv"
    )

    # Сохраняем метрики и происхождение результата
    with open(
        ARTIFACTS_DIR / f"eval_metrics_{version}.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    return metrics


def main():
    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_metrics = [
        evaluate(version)
        for version in VERSIONS
    ]

    comparison = pd.DataFrame(all_metrics)

    columns = [
        "model_version",
        "accuracy",
        "macro_f1",
        "invalid_rejection_rate",
    ]

    comparison[columns].to_csv(
        ARTIFACTS_DIR / "eval_comparison.csv",
        index=False,
    )

    print("\nIndependent evaluation:")
    print(
        comparison[columns].to_string(index=False)
    )


if __name__ == "__main__":
    main()

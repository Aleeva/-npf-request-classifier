import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from pipeline.validate import validate_release


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "NPF Request Classification",
)

VERSIONS = ["v1", "v2", "v3"]


def file_hash(path):
    """Вычисляет SHA-256 файла."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def get_git_commit():
    """Возвращает хеш текущего Git-коммита."""

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def get_git_dirty():
    """Проверяет наличие незакоммиченных изменений."""

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        text=True,
    ).strip()

    return bool(status)


def read_json(path):
    """Загружает JSON-файл."""

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def track_model(version, validation_metrics):
    """Логирует модель и результаты эксперимента в MLflow."""

    model_path = MODELS_DIR / f"model_{version}.joblib"
    model = joblib.load(model_path)

    eval_metrics = read_json(
        ARTIFACTS_DIR / f"eval_metrics_{version}.json"
    )

    validation_row = validation_metrics.loc[
        validation_metrics["model_version"] == version
    ].iloc[0]

    # Проверка качества модели.
    # FAIL не прерывает логирование эксперимента.
    gate_passed = validate_release(version)

    gate_status = "PASS" if gate_passed else "FAIL"

    classifier = model.named_steps["classifier"]

    with mlflow.start_run(
        run_name=f"model_{version}"
    ) as run:

        # Метаданные эксперимента
        mlflow.set_tags({
            "model_version": version,
            "data_version": "1.0",
            "eval_version": eval_metrics["eval_version"],
            "preprocessing_version": version,
            "git_commit": get_git_commit(),
            "git_dirty": str(get_git_dirty()).lower(),
            "quality_gate": gate_status,
            "model_type": "text_classification",
            "data_source": "synthetic",
        })

        # Версии окружения и хеши данных
        mlflow.log_params({
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "mlflow_version": mlflow.__version__,
            "classifier": type(classifier).__name__,
            "seed": 42,
            "train_size": len(
                pd.read_csv(DATA_DIR / "train.csv")
            ),
            "validation_size": len(
                pd.read_csv(DATA_DIR / "validation.csv")
            ),
            "eval_size": eval_metrics["total_cases"],
            "train_hash": file_hash(
                DATA_DIR / "train.csv"
            ),
            "validation_hash": file_hash(
                DATA_DIR / "validation.csv"
            ),
            "eval_hash": eval_metrics["eval_hash"],
            "model_hash": eval_metrics["model_hash"],
            "config_hash": eval_metrics["config_hash"],
        })

        # Гиперпараметры классификатора
        mlflow.log_params({
            f"classifier__{key}": str(value)
            for key, value in classifier.get_params().items()
        })

        # Настройки векторизации
        for key, value in model.get_params().items():
            if key.endswith((
                "__ngram_range",
                "__analyzer",
                "__sublinear_tf",
                "__lowercase",
            )):
                mlflow.log_param(key, str(value))

        # Метрики validation
        mlflow.log_metrics({
            "validation_accuracy": float(
                validation_row["accuracy"]
            ),
            "validation_macro_f1": float(
                validation_row["macro_f1"]
            ),
        })

        # Метрики независимого eval
        mlflow.log_metrics({
            "eval_accuracy": eval_metrics["accuracy"],
            "eval_macro_f1": eval_metrics["macro_f1"],
            "invalid_rejection_rate":
                eval_metrics["invalid_rejection_rate"],
        })

        # Артефакты оценки
        artifact_names = [
            f"confusion_matrix_{version}.csv",
            f"predictions_{version}.csv",
            f"eval_predictions_{version}.csv",
            f"eval_confusion_{version}.csv",
            f"eval_metrics_{version}.json",
            f"quality_gate_{version}.json",
        ]

        for name in artifact_names:
            mlflow.log_artifact(
                str(ARTIFACTS_DIR / name),
                artifact_path="evaluation",
            )

        # Конфигурация проверки качества
        mlflow.log_artifact(
            str(ROOT / "eval" / "quality_config.json"),
            artifact_path="configuration",
        )

        # Зависимости проекта
        mlflow.log_artifact(
            str(ROOT / "requirements.txt"),
            artifact_path="configuration",
        )

        mlflow.log_artifact(
            str(ROOT / "requirements.pipeline.txt"),
            artifact_path="configuration",
        )

        # Пример входных данных для определения сигнатуры
        input_example = [
            "Как изменить паспортные данные"
        ]

        # Сигнатура модели
        signature = infer_signature(
            input_example,
            model.predict(input_example),
        )

        # Сохранение экспериментальной модели
        # в нативном формате sklearn.
        # PyFunc используется отдельно для serving-модели.
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name=f"model_{version}",
            signature=signature,
            pip_requirements=str(
                ROOT / "requirements.pipeline.txt"
            ),
        )

        print(f"\nTracked model: {version}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Model URI: {model_info.model_uri}")
        print(f"Quality Gate: {gate_status}")

        # Регистрация модели выполняется отдельно
        # в pipeline.register_wrapper после Quality Gate.
        return {
            "model_version": version,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "registered_version": None,
            "quality_gate": gate_status,
        }


def main():
    """Запускает логирование всех версий моделей."""

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation_metrics = pd.read_csv(
        ARTIFACTS_DIR / "validation_metrics.csv"
    )

    results = []

    for version in VERSIONS:

        print(f"\nStarting experiment: {version}")

        result = track_model(
            version,
            validation_metrics,
        )

        results.append(result)

    summary = pd.DataFrame(results)

    summary.to_csv(
        ARTIFACTS_DIR / "mlflow_runs.csv",
        index=False,
    )

    print("\nMLflow experiment tracking completed")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
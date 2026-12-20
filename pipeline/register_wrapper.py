
import os
import json
from pathlib import Path

import joblib
import pandas as pd
import mlflow
import mlflow.pyfunc

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from app.model_wrapper import NPFModelWrapper
from pipeline.validate import validate_release


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "model_v3.joblib"
ARTIFACTS_DIR = ROOT / "artifacts"

MODEL_NAME = "npf-request-classifier"

mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
)
mlflow.set_experiment(
    os.getenv(
        "MLFLOW_EXPERIMENT_NAME",
        "NPF Request Classification"
    )
)


def main():

    # Проверяем quality gate
    if not validate_release("v3"):
        raise RuntimeError("Quality gate failed")

    model = joblib.load(MODEL_PATH)

    # Формируем корректный формат входных данных
    input_example = pd.DataFrame({
        "text": [
            "Как изменить паспортные данные",
            "Как получить пенсионную выплату"
        ]
    })

    predictions = model.predict(
        input_example["text"].tolist()
    ).tolist()

    signature = infer_signature(
        input_example,
        predictions
    )

    with mlflow.start_run(
        run_name="model_v3_serving"
    ) as run:

        mlflow.set_tags({
            "source_model_version": "v3",
            "serving_version": "2",
            "quality_gate": "PASS",
            "change_type": "serving_interface_fix"
        })

        # Сохраняем модель с новой обёрткой
        model_info = mlflow.pyfunc.log_model(
            name="model_v3_serving",
            python_model=NPFModelWrapper(),
            artifacts={
                "classifier": str(MODEL_PATH)
            },
            code_paths=[
                str(ROOT / "app")
            ],
            signature=signature,
            input_example=input_example
        )

        # Проверяем загрузку и прогноз
        loaded_model = mlflow.pyfunc.load_model(
            model_info.model_uri
        )

        actual = loaded_model.predict(input_example)

        print("\nServing predictions:")
        print(actual)

        if list(actual) != predictions:
            raise RuntimeError(
                "Serving predictions do not match"
            )

        # Проверяем все валидные обращения из eval
        df = pd.read_csv(
            ROOT / "eval" / "eval.csv",
            keep_default_na=False
        )

        valid = df[
            df["expected_label"] != "invalid"
        ]

        original_predictions = model.predict(
            valid["text"].tolist()
        ).tolist()

        serving_predictions = list(
            loaded_model.predict(valid[["text"]])
        )

        if serving_predictions != original_predictions:
            raise RuntimeError(
                "Serving regression test failed"
            )

        mlflow.log_metric(
            "serving_prediction_match", 1.0
        )

        mlflow.log_metric(
            "serving_test_cases", len(valid)
        )

        # Сохраняем исходные метрики качества
        with open(
            ARTIFACTS_DIR / "eval_metrics_v3.json",
            encoding="utf-8"
        ) as file:
            metrics = json.load(file)

        mlflow.log_metrics({
            "eval_accuracy": metrics["accuracy"],
            "eval_macro_f1": metrics["macro_f1"],
            "invalid_rejection_rate":
                metrics["invalid_rejection_rate"]
        })

        # Регистрируем проверенную модель
        registered = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME
        )

        client = MlflowClient()

        client.set_model_version_tag(
            MODEL_NAME,
            registered.version,
            "source_model_version",
            "v3"
        )

        client.set_model_version_tag(
            MODEL_NAME,
            registered.version,
            "serving_test",
            "PASS"
        )

        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            registered.version
        )

        print("\nServing regression test: PASS")
        print("Registered version:", registered.version)
        print("Alias: champion")


if __name__ == "__main__":
    main()


from pathlib import Path

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# Настройки проекта
SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"


def load_data():
    """Загружает обучающую и валидационную выборки."""

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")

    return (
        train["text"],
        train["label"],
        validation["text"],
        validation["label"],
    )


def build_baseline():
    """Создает базовую модель v1."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 1),
            ),
        ),
        (
            "classifier",
            MultinomialNB(alpha=1.0),
        ),
    ])


def build_candidate():
    """Создает модель-кандидат v2."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=SEED,
            ),
        ),
    ])

def build_candidate_v3():
    """Модель с комбинированными текстовыми признаками."""

    return Pipeline([
        (
            "features",
            FeatureUnion([
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        lowercase=True,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        lowercase=True,
                        sublinear_tf=True,
                    ),
                ),
            ]),
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=SEED,
            ),
        ),
    ])


def evaluate_model(model, X_val, y_val, version):
    """Рассчитывает и сохраняет метрики модели."""

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0,
    )

    print(f"\nModel: {version}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0,
        )
    )

    # Сохраняем матрицу ошибок
    labels = sorted(y_val.unique())

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=labels,
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(
        ARTIFACTS_DIR / f"confusion_matrix_{version}.csv"
    )

    # Сохраняем отдельные прогнозы
    results = pd.DataFrame({
        "text": X_val,
        "actual": y_val,
        "predicted": predictions,
    })

    results["correct"] = (
        results["actual"] == results["predicted"]
    )

    results.to_csv(
        ARTIFACTS_DIR / f"predictions_{version}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return {
        "model_version": version,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = load_data()

    models = {
        "v1": build_baseline(),
        "v2": build_candidate(),
        "v3": build_candidate_v3(),
    }

    metrics = []

    for version, model in models.items():

        # Обучение
        model.fit(X_train, y_train)

        # Оценка качества
        result = evaluate_model(
            model,
            X_val,
            y_val,
            version,
        )

        metrics.append(result)

        # Сохранение обученной модели
        joblib.dump(
            model,
            MODELS_DIR / f"model_{version}.joblib",
        )

    # Итоговое сравнение
    comparison = pd.DataFrame(metrics)

    comparison.to_csv(
        ARTIFACTS_DIR / "validation_metrics.csv",
        index=False,
    )

    print("\nModel comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

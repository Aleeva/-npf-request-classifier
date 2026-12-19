
import argparse
import hashlib
import json
import sys
from pathlib import Path

from app.input_validation import load_config


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def validate_release(version):
    """Проверяет возможность выпуска модели."""

    config = load_config()
    thresholds = config["thresholds"]

    metrics_path = (
        ARTIFACTS_DIR / f"eval_metrics_{version}.json"
    )

    with open(metrics_path, encoding="utf-8") as file:
        metrics = json.load(file)

    checks = {}

    for metric, threshold in thresholds.items():

        actual = metrics[metric]

        checks[metric] = {
            "actual": actual,
            "threshold": threshold,
            "passed": actual >= threshold,
        }

    # Проверяем актуальность результатов оценки
    lineage_valid = (
        metrics["model_version"] == version
        and metrics["eval_hash"] == file_hash(
            ROOT / "eval" / "eval.csv"
        )
        and metrics["config_hash"] == file_hash(
            ROOT / "eval" / "quality_config.json"
        )
        and metrics["model_hash"] == file_hash(
            ROOT / "models" / f"model_{version}.joblib"
        )
    )

    passed = lineage_valid and all(
        check["passed"]
        for check in checks.values()
    )

    report = {
        "model_version": version,
        "status": "PASS" if passed else "FAIL",
        "lineage_valid": lineage_valid,
        "checks": checks,
        "model_hash": metrics["model_hash"],
        "eval_hash": metrics["eval_hash"],
        "config_hash": metrics["config_hash"],
    }

    report_path = (
        ARTIFACTS_DIR / f"quality_gate_{version}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nQuality gate: {version}")

    for metric, check in checks.items():

        status = "PASS" if check["passed"] else "FAIL"

        print(
            f"{metric}: "
            f"{check['actual']:.4f} "
            f"(threshold: {check['threshold']:.2f}) "
            f"[{status}]"
        )

    print(f"Lineage valid: {lineage_valid}")
    print(f"\nRelease status: {report['status']}")

    return passed


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        required=True,
        choices=["v1", "v2", "v3"],
    )

    args = parser.parse_args()

    passed = validate_release(args.version)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

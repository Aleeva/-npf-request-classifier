from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator

PROJECT_DIR = "/opt/project"
PYTHON = "/home/airflow/pipeline-venv/bin/python"

with DAG(
    dag_id="npf_quality_gate_test",
    description="Negative scenario: block low-quality model release",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlops", "quality_gate", "test"],
) as dag:

    validate = BashOperator(
        task_id="quality_gate_v2",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PYTHON} -m pipeline.validate --version v2"
        ),
    )

    register_model = EmptyOperator(
        task_id="register_model",
    )

    validate >> register_model
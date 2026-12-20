
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator


PROJECT_DIR = "/opt/project"
PYTHON = "/home/airflow/pipeline-venv/bin/python"

default_args = {
    "owner": "npf_analytics",
    "retries": 0,
    "retry_delay": timedelta(minutes=1),
}

with DAG(
    dag_id="npf_model_pipeline",
    description="ML pipeline for NPF request classification",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "npf", "classification"],
) as dag:

    generate_data = BashOperator(
        task_id="generate_data",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PYTHON} -m pipeline.generate_data"
        ),
    )

    train = BashOperator(
        task_id="train",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PYTHON} -m pipeline.train"
        ),
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PYTHON} -m pipeline.evaluate"
        ),
    )
    track_experiments = BashOperator(
        task_id="track_experiments",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PYTHON} -m pipeline.track_experiments"
        ),
    )
    validate = BashOperator(
        task_id="quality_gate",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PYTHON} -m pipeline.validate --version v3"
        ),
    )

    register_model = BashOperator(
        task_id="register_model",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{PYTHON} -m pipeline.register_wrapper"
        ),
    )

    (
        generate_data
        >> train
        >> evaluate
        >> track_experiments
        >> validate
        >> register_model
    ) 

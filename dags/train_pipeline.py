"""
Airflow DAG: Preprocess -> Train -> Register.
Idempotent tasks with retry and failure handling.
"""
from datetime import datetime, timedelta
import os
import sys
from pathlib import Path

# Ensure repo root is on path when Airflow loads this DAG
_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from airflow import DAG
from airflow.operators.python import PythonOperator

# Default args for all tasks: retries, retry_delay, failure callback
def _on_failure_callback(context):
    """Log failure and optionally notify. Expand for Slack/email."""
    print(f"Task {context.get('task').task_id} failed. Exception: {context.get('exception')}")


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "on_failure_callback": _on_failure_callback,
}


def preprocess_data(**kwargs):
    import preprocess
    preprocess.preprocess()


def train_model(**kwargs):
    import train
    train.train(
        learning_rate=0.01,
        max_iter=100,
        C=1.0,
        experiment_name="milestone3_experiment",
    )


def register_model_task(**kwargs):
    import register_model
    register_model.register_model()


with DAG(
    "train_pipeline",
    default_args=default_args,
    description="Preprocess -> Train -> Register model with MLflow",
    schedule_interval=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["milestone3", "mlops"],
) as dag:
    preprocess_data = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
    )
    train_model = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )
    register_model = PythonOperator(
        task_id="register_model",
        python_callable=register_model_task,
    )

    preprocess_data >> train_model >> register_model

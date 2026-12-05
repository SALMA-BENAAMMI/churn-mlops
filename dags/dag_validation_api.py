
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

from airflow.sdk import dag, task

BASE_DIR = Path(__file__).resolve().parent.parent


@dag(
    dag_id="mlops_validation_api",
    schedule=None,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["mlops", "api", "tests"]
)
def validation_api():

    @task
    def tester_api():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/test_api.py",
                "-v"
            ],
            cwd=BASE_DIR,
            check=True
        )

    tester_api()


validation_api()

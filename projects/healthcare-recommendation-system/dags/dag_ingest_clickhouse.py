"""
dag_ingest_clickhouse.py
Milestone 1 — ingest Synthea CSVs into ClickHouse.

Uses BashOperator to stream CSVs directly into ClickHouse via
clickhouse-client inside the ClickHouse container — identical to
scripts/load_clickhouse.sh but orchestrated by Airflow.

This avoids loading multi-GB files (observations: 2GB) into the
Airflow container memory via pandas, which causes the task to hang.
"""

from __future__ import annotations

import os

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator  

default_args = {
    "owner": "healthcare",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "email_on_failure": False,
    "email_on_retry": False,
}

TABLES = [
    "patients",
    "conditions",
    "medications",
    "observations",
    "encounters",
    "procedures",
]

# Credentials — match docker-compose.yml ClickHouse env
CH_HOST = "clickhouse"
CH_PORT = "8123"          # native TCP — faster than HTTP for bulk inserts
CH_DB   = "healthcare"
CH_USER = "healthcare_user"

# Raw data dir inside Airflow container (volume-mounted from host ./data/raw)
RAW_DIR = "/opt/airflow/data/raw"

with DAG(
    dag_id="dag_ingest_clickhouse",
    default_args=default_args,
    description="Load Synthea CSVs into ClickHouse (Milestone 1)",
    schedule_interval=None,
    start_date=days_ago(1),
    catchup=False,
    tags=["milestone-1", "clickhouse"],
) as dag:

    # ── Task 1 — truncate all tables ──────────────────────────────────────────
    # Always truncate first so re-runs don't stack duplicate rows
    truncate = BashOperator(
        task_id="truncate_tables",
        bash_command="""
            set -e
            for TABLE in patients conditions medications observations encounters procedures; do
                echo "  Truncating healthcare.$TABLE ..."
                # Use --data to send a POST request
                curl -s -u "${{CLICKHOUSE_USER}}:${{CLICKHOUSE_PASSWORD}}" \
                     "http://{host}:8123/" \
                     --data "TRUNCATE TABLE IF EXISTS {db}.$TABLE" \
                     --fail
            done
            echo "==> All tables truncated"
        """.format(
            host=CH_HOST,
            db=CH_DB,
            user=CH_USER,
        ),
        env={
            "CLICKHOUSE_USER": CH_USER,
            "CLICKHOUSE_PASSWORD": os.environ.get("CLICKHOUSE_PASSWORD", ""),
        },
    )

    # ── Task 2 — stream CSVs into ClickHouse ─────────────────────────────────
    load = BashOperator(
    task_id="load_csvs_to_clickhouse",
    # Add the space at the end to avoid the TemplateNotFound error
    bash_command="python3 /opt/airflow/src/clickhouse/load_tables.py ",
    env={
        # These names are consumed by src/utils/config.py and load_tables.py.
        # The password is inherited from the Airflow container environment;
        # do not embed a Python expression or a plaintext secret in the DAG.
        'CLICKHOUSE_HOST': 'clickhouse',
        'DATA_DIR': '/opt/airflow/data/raw',
        'CLICKHOUSE_USER': 'healthcare_user',
        'CLICKHOUSE_PASSWORD': os.environ.get('CLICKHOUSE_PASSWORD', ''),
        'CLICKHOUSE_DATABASE': 'healthcare',
    },
    execution_timeout=timedelta(minutes=60),
)

    # ── Task 3 — verify row counts ────────────────────────────────────────────
    def _verify_row_counts(**ctx):
        import sys
        src_root = "/opt/airflow/src"
        if src_root not in sys.path:
            sys.path.insert(0, src_root)

        from utils.clickhouse_client import get_client

        client = get_client()
        empty = []
        for table in TABLES:
            cnt = client.query(
                f"SELECT count() FROM {CH_DB}.{table}"
            ).result_rows[0][0]
            print(f"  {CH_DB}.{table}: {cnt:,} rows")
            if cnt == 0:
                empty.append(table)

        if empty:
            raise ValueError(f"Empty tables after load: {empty}")

        print("==> All ClickHouse tables verified OK")

    verify = PythonOperator(
        task_id="verify_row_counts",
        python_callable=_verify_row_counts,
    )

    # ── Task 4 — trigger M2  ────────
    trigger_spark = TriggerDagRunOperator(
        task_id="trigger_dag_spark_processing",
        trigger_dag_id="dag_spark_processing",
        wait_for_completion=False,
    )

    # ── Dependencies ──────────────────────────────────────────────────────────
    truncate >> load >> verify
    verify >> trigger_spark

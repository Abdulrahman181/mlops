#!/bin/bash
# Run after airflow-init completes:
#   docker exec airflow-webserver bash scripts/airflow_create_user.sh
docker exec airflow-webserver airflow users create \
  --username admin \
  --firstname Healthcare \
  --lastname Admin \
  --role Admin \
  --email admin@healthcare.local \
  --password ${_AIRFLOW_WWW_USER_PASSWORD:?Set _AIRFLOW_WWW_USER_PASSWORD} 2>/dev/null || echo "User already exists"

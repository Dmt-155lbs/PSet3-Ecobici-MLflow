#!/usr/bin/env bash
# Levanta (si no esta arriba) el servidor de MLflow de la v2 como proceso de usuario (sin Docker):
#   backend store  = SQLite en $PSET_REPO/mlflow-db/mlflow.db
#   artifact store = $PSET_REPO/mlartifacts, servido por MLflow (--serve-artifacts)
# Por que SQLite y no Postgres: en el contenedor somos root y PostgreSQL se niega a correr como root;
# crear un usuario nuevo seria modificar el contenedor. Un solo worker serializa las escrituras.
# Al final, mlflow-db/ y mlartifacts/ se copian a la laptop y el docker-compose los sirve tal cual.
# Idempotente: se puede llamar cuantas veces se quiera.
set -euo pipefail
source "$(dirname "$0")/entorno.sh"
activar
mkdir -p "$PSET_REPO/mlflow-db" "$PSET_REPO/mlartifacts"
if ! curl -sf http://127.0.0.1:5000/health >/dev/null; then
  nohup mlflow server \
    --backend-store-uri "sqlite:///$PSET_REPO/mlflow-db/mlflow.db" \
    --artifacts-destination "$PSET_REPO/mlartifacts" --serve-artifacts \
    --host 127.0.0.1 --port 5000 --workers 1 \
    >> "$PSET_RAIZ/logs/mlflow.log" 2>&1 &
  for i in $(seq 1 90); do curl -sf http://127.0.0.1:5000/health >/dev/null && break; sleep 2; done
fi
curl -sf http://127.0.0.1:5000/health >/dev/null && echo "MLflow arriba en http://127.0.0.1:5000"

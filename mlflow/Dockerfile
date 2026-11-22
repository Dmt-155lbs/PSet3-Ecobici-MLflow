# Imagen del servidor MLflow: la oficial no trae el driver de Postgres.
# Version fijada igual a la del cliente (requirements.txt) para evitar
# incompatibilidades de esquema entre cliente y servidor.
FROM python:3.12-slim
RUN pip install --no-cache-dir mlflow==3.11.1 psycopg2-binary==2.9.10
EXPOSE 5000

FROM python:3.10-slim

RUN pip install mlflow==3.16.1

EXPOSE 5000

CMD [ \
    "mlflow", "server", \
    "--backend-store-uri", "sqlite:///mlflow/mlflow.db", \
    "--artifacts-destination", "/mlflow/artifacts", \
    "--host", "0.0.0.0", \
    "--port", "5000", \
    "--allowed-hosts", "mlflow:5000,localhost:5000" \
]
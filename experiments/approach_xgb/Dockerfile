FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Assuming requirements.txt might have lightgbm now, we explicitly install xgboost for this container
COPY requirements.txt .
RUN pip install --no-cache-dir xgboost>=2.0 scikit-learn>=1.3 numpy pandas pyarrow

COPY predict.py grade.py ./

COPY model_xgb_bundle.pkl ./

ENTRYPOINT ["python", "grade.py"]

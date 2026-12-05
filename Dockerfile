
FROM python:3.14-slim

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/app.py src/app.py

COPY model/model.joblib model/model.joblib
COPY model/version.txt model/version.txt

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]

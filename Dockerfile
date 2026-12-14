# Use the same Python minor version as the Jenkins training environment
FROM python:3.13-slim

WORKDIR /app

# Install only API runtime dependencies
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy application and trained model
COPY app.py .
COPY model/ model/

ENV MODEL_URI=model

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
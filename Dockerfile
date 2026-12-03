# Delhi Smog Atlas - training pipeline image
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# libgomp1 is required by xgboost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# copy requirements first so Docker caches the (slow) dependency layer
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# default: train on demo data and rebuild the dashboard.  Override for real data:
#   docker run -v ./data:/app/data/raw ... python build.py --firms-key KEY
CMD ["python", "build.py", "--demo"]

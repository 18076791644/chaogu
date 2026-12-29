FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY cloud/requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt
COPY src /app/src
COPY cloud/*.py /app/cloud/
COPY cloud/mobile /app/cloud/mobile
COPY desktop /app/desktop
ENV PYTHONPATH=/app/src DRAGON_HOME=/data TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
USER 10001:10001
CMD ["python","cloud/runner.py"]

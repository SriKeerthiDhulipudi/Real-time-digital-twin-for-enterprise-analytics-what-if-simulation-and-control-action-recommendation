FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY enterprise_twin.py server.py ./
COPY api ./api
COPY static ./static
COPY data/public/creditcard-twin-sample.csv ./data/public/creditcard-twin-sample.csv

EXPOSE 8009

CMD ["python", "-c", "from http.server import ThreadingHTTPServer; import server; ThreadingHTTPServer(('0.0.0.0', 8009), server.EnterpriseTwinHandler).serve_forever()"]

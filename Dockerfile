# Образ для распознавания штампов чертежей (Tesseract 5.x + зависимости)
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY recognition/ recognition/
COPY tessdata/ tessdata/
COPY examples/ examples/

ENTRYPOINT ["python", "recognition/recognize.py"]
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install --prefer-binary --retries 10 torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --prefer-binary --retries 10 -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["sh", "-c", "test -f knowledge_base/customer_support_kb.pdf || python create_sample_kb.py; exec streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.fileWatcherType=none"]
FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home web && chown web /srv
USER web
# The model comes before the app, so code changes don't download it again.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='models')"
COPY app ./app
COPY scripts ./scripts
COPY data ./data
RUN python scripts/build_index.py
# The model is in the image, so nothing is fetched at run time.
ENV HF_HUB_OFFLINE=1
# Render's proxy sits in front, so the visitor's address comes from the forwarded header.
# shortcut: a client may be able to fake that header and dodge the visitor limit, check it on Render after deploying.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips='*'"]

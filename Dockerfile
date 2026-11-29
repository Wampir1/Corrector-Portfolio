FROM python:3.12-slim AS application
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt requirements.lock.txt ./
RUN pip install --no-cache-dir -r requirements.txt && python -c "import spacy; [spacy.load(name, exclude=['ner','parser']) for name in ('ru_core_news_sm','en_core_web_sm')]"
RUN groupadd --gid 10001 corrector && useradd --uid 10001 --gid corrector --create-home corrector && mkdir /app/data && chown corrector:corrector /app/data
COPY --chown=corrector:corrector app ./app
USER corrector
EXPOSE 8000

FROM application AS test
USER root
COPY requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY --chown=corrector:corrector scripts ./scripts
COPY --chown=corrector:corrector tests ./tests
USER corrector
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

FROM application AS runtime
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1"]

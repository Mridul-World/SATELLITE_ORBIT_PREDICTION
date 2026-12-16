FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     PIP_NO_CACHE_DIR=1     STREAMLIT_SERVER_PORT=8502     STREAMLIT_SERVER_ADDRESS=0.0.0.0     STREAMLIT_SERVER_HEADLESS=true

RUN apt-get update && apt-get install -y --no-install-recommends         openjdk-17-jre-headless ca-certificates curl     && rm -rf /var/lib/apt/lists/*

RUN ln -s "$(dirname "$(dirname "$(readlink -f "$(which java)")")")" /usr/lib/jvm/default-java
ENV JAVA_HOME=/usr/lib/jvm/default-java     PATH="/usr/lib/jvm/default-java/bin:${PATH}"

WORKDIR /app
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app.py run_app.sh pyproject.toml ./
COPY .streamlit ./.streamlit
COPY src ./src
COPY data ./data

RUN python -c "from src.propagation.orekit_runtime import ensure_orekit_data; ensure_orekit_data()"
RUN mkdir -p /app/output /app/logs /app/data/uploads && chmod +x /app/run_app.sh && chmod -R a+rwX /app

EXPOSE 8502
HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3     CMD curl --fail http://localhost:8502/_stcore/health || exit 1

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8502} --server.address=0.0.0.0 --server.headless=true"]

# API image: corpus + retrieval + /ask. The model key is passed at run time, never baked in:
#   docker build -t nyaya-api . && docker run -p 8000:8000 -e GROQ_API_KEY nyaya-api
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY nyaya ./nyaya
COPY data ./data
# editable install: the package reads data/ relative to its source directory
RUN pip install --no-cache-dir -e ".[api]"
RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "nyaya.api:app", "--host", "0.0.0.0", "--port", "8000"]

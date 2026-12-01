FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 BIOBERT_MODEL_DIR=/models/biobert TORCH_NUM_THREADS=1
WORKDIR /app
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN mkdir -p /models/biobert && python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='dmis-lab/biobert-v1.1', local_dir='/models/biobert', allow_patterns=['config.json','*.safetensors','pytorch_model.bin','tokenizer*','vocab.txt','special_tokens_map.json'])"
COPY app.py .
RUN useradd -r -u 10001 -m appuser && chown -R appuser:appuser /models /app
USER 10001
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

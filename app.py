import os
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = os.environ.get('BIOBERT_MODEL_DIR', '/models/biobert')
torch.set_num_threads(int(os.environ.get('TORCH_NUM_THREADS', '1')))
tokenizer = None
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True).to('cpu')
    model.eval()
    yield

app = FastAPI(title='Self-hosted BioBERT embedding service', lifespan=lifespan)

class EmbeddingRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    pooling: Literal['mean', 'cls'] = 'mean'

@app.get('/health')
def health():
    return {'status': 'ok', 'model': 'dmis-lab/biobert-v1.1', 'device': 'cpu'}

@app.post('/embed')
def embed(payload: EmbeddingRequest):
    encoded = tokenizer(payload.text, return_tensors='pt', max_length=512, truncation=True, padding=True)
    with torch.inference_mode():
        output = model(**encoded).last_hidden_state
        if payload.pooling == 'cls':
            vec = output[:, 0, :]
        else:
            mask = encoded['attention_mask'].unsqueeze(-1)
            vec = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return {'model': 'dmis-lab/biobert-v1.1', 'pooling': payload.pooling, 'dimensions': vec.shape[-1], 'embedding': vec[0].tolist()}

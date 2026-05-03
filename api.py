"""
FastAPI Inference Server — Islamic Finance Assistant (BM/EN)
============================================================
Serves the fine-tuned Qwen2.5-1.5B Islamic Finance model.

Usage:
    uvicorn inference.api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health         — Model status
    POST /generate       — Non-streaming response
    GET  /               — API info
"""

import time, asyncio, os, torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = os.environ.get("MODEL_PATH", "outputs/final_model")
BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"

PROMPT = """Below is an instruction about Islamic finance or banking. Write a response that is accurate, helpful, and appropriately uses Islamic finance terminology.

### Instruction:
{}

### Input:
{}

### Response:
"""

model = tokenizer = None
_request_count = 0


def load_model():
    global model, tokenizer
    from unsloth import FastLanguageModel
    from peft import PeftModel
    base, tok = FastLanguageModel.from_pretrained(
        BASE_MODEL, max_seq_length=2048, load_in_4bit=True)
    model = PeftModel.from_pretrained(base, MODEL_PATH)
    tokenizer = tok
    FastLanguageModel.for_inference(model)
    print(f"✅ Islamic Finance LLM ready | Path: {MODEL_PATH}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Islamic Finance AI Assistant API",
    description="Fine-tuned Qwen2.5-1.5B for bilingual BM/EN Islamic finance queries",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class GenerateRequest(BaseModel):
    instruction: str = Field(
        ..., min_length=3, max_length=1000,
        example="Apa perbezaan antara murabahah dan pinjaman konvensional?")
    input: str = Field(default="", max_length=500)
    max_new_tokens: int = Field(default=400, ge=50, le=800)
    temperature: float = Field(default=0.7, ge=0.01, le=1.5)


class GenerateResponse(BaseModel):
    response: str
    instruction: str
    latency_ms: float
    model: str = "Qwen2.5-1.5B-IslamicFinance-BM-EN"


def _generate(instruction: str, inp: str = "",
              max_tokens: int = 400, temperature: float = 0.7) -> tuple[str, float]:
    global _request_count
    _request_count += 1
    prompt = PROMPT.format(instruction, inp or "")
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_tokens,
            temperature=temperature, do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )
    latency = (time.time() - t0) * 1000
    resp = tokenizer.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return resp, latency


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model": "Qwen2.5-1.5B-IslamicFinance-BM-EN",
        "domain": "Islamic Finance (murabahah, takaful, zakat, sukuk, waqf)",
        "languages": ["Bahasa Malaysia", "English", "Code-switching"],
        "requests_served": _request_count,
        "gpu": str(next(model.parameters()).device) if model else "N/A",
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    if model is None:
        raise HTTPException(503, "Model not loaded")
    try:
        resp, lat = await asyncio.get_event_loop().run_in_executor(
            None, _generate, req.instruction, req.input,
            req.max_new_tokens, req.temperature)
    except Exception as e:
        raise HTTPException(500, f"Generation failed: {e}")
    return GenerateResponse(
        response=resp, instruction=req.instruction, latency_ms=round(lat, 1))


@app.get("/")
async def root():
    return {
        "message": "Islamic Finance AI Assistant — BM/EN Fine-tuned",
        "docs": "/docs",
        "example_query": "POST /generate",
        "example_body": {
            "instruction": "Apa perbezaan antara murabahah dan pinjaman konvensional?",
            "input": ""
        }
    }

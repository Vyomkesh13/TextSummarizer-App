import logging
import re
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer

app = FastAPI(title="Text Summarizer App", description="Text Summarization using T5", version="1.0")

MODEL_DIR = "./saved_summary_model"
logger = logging.getLogger(__name__)
model = None
tokenizer = None
model_load_error = None

# device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

templates = Jinja2Templates(directory=".")

class DialogueInput(BaseModel):
    dialogue: str


def load_model() -> None:
    global model, tokenizer, model_load_error

    if model is not None and tokenizer is not None:
        return

    try:
        model_path = Path(MODEL_DIR)
        if not model_path.exists():
            raise FileNotFoundError(f"Model directory not found: {model_path.resolve()}")

        logger.info("Loading model from %s on device %s", model_path.resolve(), device)
        tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)
        model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR)
        model.to(device)
        model_load_error = None
        logger.info("Model loaded successfully")
    except Exception as exc:
        model = None
        tokenizer = None
        model_load_error = str(exc)
        logger.exception("Failed to load model")


@app.on_event("startup")
async def startup_event():
    load_model()

def clean_data(text: str) -> str:
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.strip().lower()
    return text

def summarize_dialogue(dialogue: str) -> str:
    load_model()
    if model is None or tokenizer is None:
        raise RuntimeError(model_load_error or "Model failed to load.")

    dialogue = clean_data(dialogue)
    if not dialogue:
        raise ValueError("Dialogue cannot be empty.")

    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    model.to(device)
    targets = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )
    summary = tokenizer.decode(targets[0], skip_special_tokens=True)
    return summary


@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    try:
        summary = summarize_dialogue(dialogue_input.dialogue)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"summary": summary}

@app.get("/health")
async def health():
    return {
        "status": "ok" if model_load_error is None else "error",
        "device": str(device),
        "model_loaded": model is not None and tokenizer is not None,
        "error": model_load_error,
    }

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

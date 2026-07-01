"""
Router: loads the fine-tuned SLM from HF and classifies a query.
Single forward pass -> argmax -> id2label (read from model.config, never hardcoded).
"""
import time
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "naveenllama007/qwen2.5-0.5b-intent-router"


def load_router():
    """Download and return (model, tokenizer). Call once at startup."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return model, tokenizer


def run_router(query: str, model, tokenizer) -> tuple[str, float, dict]:
    """
    Returns (route_label, latency_ms, confidence_dict).
    confidence_dict maps each class label to its softmax probability.
    Label names come from model.config.id2label -- no hardcoding.
    """
    start = time.perf_counter()

    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=False,
    )
    with torch.no_grad():
        logits = model(**inputs).logits  # shape: (1, num_labels)

    elapsed_ms = (time.perf_counter() - start) * 1000

    probs = torch.softmax(logits, dim=-1)[0].numpy()
    pred_id = int(np.argmax(probs))
    route = model.config.id2label[pred_id]

    confidence = {
        model.config.id2label[i]: float(probs[i])
        for i in range(len(probs))
    }

    return route, elapsed_ms, confidence

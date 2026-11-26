import lorem
from fastapi import FastAPI
from typing import Literal

MODEL_VERSION = "v2.0"

app = FastAPI(title="Inference API", version=MODEL_VERSION)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/infer")
def infer(
    size: Literal["sentence", "paragraph", "text"] = "sentence"
) -> dict:

    if size == "sentence":
        result = lorem.sentence()

    elif size == "paragraph":
        result = lorem.paragraph()

    else:
        result = lorem.text()

    return {
        "model_version": MODEL_VERSION,
        "result": result,
    }
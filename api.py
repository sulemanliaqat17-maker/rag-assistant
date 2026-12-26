from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag.answer import answer
from rag.corpus import build
from rag.search import Index

app = FastAPI(title="Documentation assistant")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@lru_cache(1)
def index():
    return Index(build())


@app.get("/health")
def health():
    return {"status": "ok", "passages": len(index().passages)}


@app.post("/ask")
def ask(body: Question):
    return answer(index(), body.question)

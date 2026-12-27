# RAG Assistant

<img src="assets/banner.svg" alt="RAG Assistant" width="100%">

[![checks](https://github.com/sulemanliaqat17-maker/rag-assistant/actions/workflows/checks.yml/badge.svg)](https://github.com/sulemanliaqat17-maker/rag-assistant/actions/workflows/checks.yml)

Ask a question in plain English and get an answer with its sources. If the documents do not contain the answer, it says so.

It searches 1,300 passages of Python's own documentation, and every part of the search is measured.

```
$ python ask.py "best biryani recipe"
I could not find this in the documentation.
```

**[Try it live](https://sulemanliaqat17-maker-rag-assistant-app-jfvsg2.streamlit.app)**. If it is asleep, press the button and give it a minute to wake up.

## How it works

```mermaid
flowchart LR
  Q[Question] --> K[Keyword search] --> F[Blend the rankings]
  Q --> M[Meaning-based search] --> F
  F --> C{Enough evidence?}
  C -- no --> N[Say so]
  C -- yes --> A[Answer with sources]
```

| Part | Method | Code |
|---|---|---|
| Keyword search | BM25, written from scratch | [`search.py`](rag/search.py) |
| Meaning-based search | Latent semantic analysis | [`search.py`](rag/search.py) |
| Blending | Weighted reciprocal rank fusion | [`search.py`](rag/search.py) |
| Refusing | Measures how much of the question the best passages cover | [`answer.py`](rag/answer.py) |

## Results

Settings were chosen on 20 questions. These scores are from 20 different ones:

| Search | Right page first | Right page in top 5 | MRR |
|---|---|---|---|
| Keyword | **80%** | 85% | **0.845** |
| Meaning | 60% | **90%** | 0.736 |
| Blended | 70% | **90%** | 0.802 |

It answered 95% of the questions it should, and refused 9 of 10 unrelated ones.

**What I learned:** blending did not win everywhere. It finds more right pages overall, but plain keyword search is better at putting the right one first.

## Run it

```bash
pip install -r requirements.txt
python ask.py "split a shell command line into arguments safely"
python evaluate.py
uvicorn api:app          # then open http://localhost:8000/docs
streamlit run app.py         # interactive demo
pytest -q
```

By default the answer is made of sentences quoted from the sources. To have a language model write it instead, point it at any OpenAI-compatible service:

```bash
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=your-model
```

## Limits

- The test set is small and I wrote it myself, so one question changes a score by 5 points.
- Search does not know every synonym. Asking about a "folder" works less well than "directory", because Python's documentation uses the second word. Asking to remove a whole directory tree finds related functions but misses `shutil.rmtree`, which says "delete". A neural embedding model would be the next step.
- The scores do not cover answers written by a language model.
- Scores change slightly between Python versions, because the documentation changes. These are from Python 3.14.

---

Built by [Muhammad Suleman](https://github.com/sulemanliaqat17-maker). [See more of my work](https://muhammad-suleman-ai.vercel.app).

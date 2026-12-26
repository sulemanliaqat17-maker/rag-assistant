import sys

from rag.answer import answer
from rag.corpus import build
from rag.search import Index

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python ask.py "how do I split a shell command safely?"')
    result = answer(Index(build()), " ".join(sys.argv[1:]))
    print(result["answer"])
    print(f"\nconfidence {result['confidence']}")

"""Builds a searchable corpus from the documentation inside Python's standard library."""
import importlib
import inspect
import re
from dataclasses import dataclass

MODULES = """argparse array ast asyncio base64 bisect calendar collections configparser contextlib copy csv
datetime decimal difflib enum fileinput fnmatch fractions functools getpass glob gzip hashlib heapq hmac html
importlib inspect io ipaddress itertools json logging lzma math mimetypes operator os pathlib pickle platform
pprint queue random re sched secrets shelve shlex shutil signal smtplib socket sqlite3 statistics string struct
subprocess tarfile tempfile textwrap threading time timeit traceback types unicodedata unittest urllib.parse
urllib.request uuid warnings weakref webbrowser zipfile zlib""".split()


@dataclass(frozen=True)
class Passage:
    id: str
    text: str


def _clean(doc):
    return re.sub(r"\n{3,}", "\n\n", inspect.cleandoc(doc)).strip()


def _members(module):
    for name in sorted(dir(module)):
        if name.startswith("_"):
            continue
        item = getattr(module, name, None)
        if not callable(item) or not inspect.getdoc(item):
            continue
        home = getattr(item, "__module__", None) or module.__name__
        if home.lstrip("_").split(".")[0] not in (module.__name__.split(".")[0], "posix", "builtins"):
            continue
        yield name, item


def build(modules=MODULES, max_chars=1200):
    passages, seen = [], set()
    for module_name in modules:
        module = importlib.import_module(module_name)
        for name, item in _members(module):
            doc = _clean(inspect.getdoc(item))
            if len(doc) < 25 or doc in seen:
                continue
            seen.add(doc)
            passages.append(Passage(f"{module_name}.{name}", doc[:max_chars]))
    return passages

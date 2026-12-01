"""The FastAPI docs corpus: fetch at a pinned tag, load the Markdown, split it into chunks.

Chunk ids are `<doc path>#<heading slug>` (e.g. `tutorial/query-params.md#optional-parameters`), so a
case's gold sources stay readable and survive re-chunking: the golden set pins *documents*, and
retrieval recall is scored at document level (see docs/eval-spec.md).
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

FASTAPI_REPO = "https://github.com/fastapi/fastapi.git"
DEFAULT_TAG = "0.115.0"
DEFAULT_ROOT = Path("data/corpus")
DOCS_SUBDIR = "docs/en/docs"

MAX_CHUNK_CHARS = 4000

_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*(\{[^}]*\})?\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
# FastAPI's mkdocs include syntaxes: {* ../../docs_src/x.py hl[3] *}  and  {!../../docs_src/x.py!} / {!> ... !}
_INCLUDE_STAR = re.compile(r"\{\*\s*(\S+)[^*]*\*\}")
_INCLUDE_BANG = re.compile(r"\{!>?\s*(\S+?)\s*!\}")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    heading: str
    text: str


def corpus_dir(tag: str = DEFAULT_TAG, root: Path = DEFAULT_ROOT) -> Path:
    return root / f"fastapi-{tag}"


def fetch(tag: str = DEFAULT_TAG, root: Path = DEFAULT_ROOT) -> Path:
    """Shallow, sparse clone of the FastAPI repo at `tag` (docs/en/docs and docs_src only)."""
    dest = corpus_dir(tag, root)
    if (dest / "corpus.json").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    def run(*a: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(a, check=True, capture_output=True, text=True)

    run("git", "clone", "--depth", "1", "--branch", tag, "--filter=blob:none", "--sparse", FASTAPI_REPO, str(dest))
    run("git", "-C", str(dest), "sparse-checkout", "set", DOCS_SUBDIR, "docs_src")
    sha = run("git", "-C", str(dest), "rev-parse", "HEAD").stdout.strip()
    docs = sorted(p.relative_to(dest / DOCS_SUBDIR).as_posix() for p in (dest / DOCS_SUBDIR).rglob("*.md"))
    meta = {"repo": FASTAPI_REPO, "tag": tag, "sha": sha, "n_docs": len(docs)}
    (dest / "corpus.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest


def slugify(text: str) -> str:
    text = re.sub(r"`|\*|_{2,}", "", text.lower())
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s]+", "-", text.strip()) or "section"


def _inline_includes(text: str, base: Path) -> str:
    def load(m: re.Match[str]) -> str:
        path = (base / m.group(1)).resolve()
        if path.is_file():
            return "```python\n" + path.read_text(encoding="utf-8", errors="replace").strip() + "\n```"
        return ""

    return _INCLUDE_BANG.sub(load, _INCLUDE_STAR.sub(load, text))


def split_markdown(doc: str, text: str) -> list[Chunk]:
    """Split on #, ## and ### headings outside code fences. Oversized sections split on blank lines."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            sections.append((m.group(2).strip(), [line]))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        slug = slugify(heading) if heading else "intro"
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug]}"
        for i, part in enumerate(_split_long(body)):
            cid = f"{doc}#{slug}" if i == 0 else f"{doc}#{slug}~{i + 1}"
            chunks.append(Chunk(id=cid, doc=doc, heading=heading, text=part))
    return chunks


def _split_long(body: str) -> list[str]:
    if len(body) <= MAX_CHUNK_CHARS:
        return [body]
    parts: list[str] = []
    cur = ""
    for para in body.split("\n\n"):
        if cur and len(cur) + len(para) > MAX_CHUNK_CHARS:
            parts.append(cur.strip())
            cur = ""
        cur += para + "\n\n"
    if cur.strip():
        parts.append(cur.strip())
    return parts


def load_chunks(root: Path) -> list[Chunk]:
    """Load every Markdown doc under `<root>/docs/en/docs` (or `root` itself if it has no such subdir)."""
    docs_root = root / DOCS_SUBDIR if (root / DOCS_SUBDIR).is_dir() else root
    include_base = docs_root.parent  # FastAPI include paths are relative to docs/en
    chunks: list[Chunk] = []
    for path in sorted(docs_root.rglob("*.md")):
        doc = path.relative_to(docs_root).as_posix()
        text = _inline_includes(path.read_text(encoding="utf-8", errors="replace"), include_base)
        chunks.extend(split_markdown(doc, text))
    return chunks


def list_docs(root: Path) -> set[str]:
    docs_root = root / DOCS_SUBDIR if (root / DOCS_SUBDIR).is_dir() else root
    return {p.relative_to(docs_root).as_posix() for p in docs_root.rglob("*.md")}

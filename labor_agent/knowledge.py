"""Knowledge Base 구축: Extract → Split → Embed → Index, 그리고 FAISS 벡터 저장소."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .llm import get_embeddings

# 청킹 규칙을 바꾸면 이 값을 올린다 → 기존 인덱스가 자동으로 다시 만들어진다.
CHUNKER_VERSION = 2


# ─────────────────────────────────────────────────────────────
# 벡터 저장소
# ─────────────────────────────────────────────────────────────
class FaissStore:
    """FAISS Flat Index 기반의 작은 벡터 저장소.

    - 벡터를 L2 정규화한 뒤 내적(IndexFlatIP)으로 검색 → 코사인 유사도와 같다.
    - Flat Index는 근사 없이 전수 비교하므로 정확하고, 법령 몇 개(수천 청크) 규모에서는 충분히 빠르다.
    - 문서 본문·메타데이터는 docs.json에 함께 저장한다 (pickle 미사용).
    """

    INDEX_FILE = "index.faiss"
    DOCS_FILE = "docs.json"
    MANIFEST_FILE = "manifest.json"   # 어떤 임베딩 모델·파일·청킹 설정으로 만든 인덱스인지 기록

    def __init__(self, directory: Path, embeddings=None, load: bool = True):
        self.dir = directory
        self.embeddings = embeddings
        self.index = None
        self.docs: list[Document] = []
        if load and self.files_exist(directory):
            self._load()

    @classmethod
    def files_exist(cls, directory: Path) -> bool:
        return (directory / cls.INDEX_FILE).exists() and (directory / cls.DOCS_FILE).exists()

    def _load(self) -> None:
        import faiss
        import numpy as np

        # faiss.read_index는 Windows 한글 경로를 못 여는 경우가 있어 바이트로 읽어 역직렬화한다
        buf = np.frombuffer((self.dir / self.INDEX_FILE).read_bytes(), dtype="uint8")
        index = faiss.deserialize_index(buf)
        raw = json.loads((self.dir / self.DOCS_FILE).read_text(encoding="utf-8"))
        docs = [Document(page_content=d["text"], metadata=d["meta"]) for d in raw]
        if index.ntotal != len(docs):
            # 파일 하나만 바뀌었거나 쓰다 끊긴 경우: 검색 결과가 엉뚱한 문서를 가리키게 되므로 쓰지 않는다
            raise ValueError(f"벡터DB 손상: 벡터 {index.ntotal}개, 문서 {len(docs)}개")
        self.index, self.docs = index, docs

    def count(self) -> int:
        return 0 if self.index is None else self.index.ntotal

    def build(self, docs: list[Document], vectors: list[list[float]], manifest: dict) -> None:
        """새 인덱스를 임시 파일에 다 쓴 뒤 한 번에 교체한다 (중간 실패 시 기존 인덱스 유지)."""
        import faiss
        import numpy as np

        x = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(x)
        index = faiss.IndexFlatIP(x.shape[1])
        index.add(x)

        self.dir.mkdir(parents=True, exist_ok=True)
        manifest_file = self.dir / self.MANIFEST_FILE
        # manifest를 먼저 지워 둔다: 아래 교체 도중 실패하면 다음 실행 때 반드시 다시 인덱싱된다
        manifest_file.unlink(missing_ok=True)
        tmp_index, tmp_docs = self.dir / (self.INDEX_FILE + ".tmp"), self.dir / (self.DOCS_FILE + ".tmp")
        tmp_index.write_bytes(faiss.serialize_index(index).tobytes())
        tmp_docs.write_text(
            json.dumps([{"text": d.page_content, "meta": d.metadata} for d in docs], ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_index, self.dir / self.INDEX_FILE)
        os.replace(tmp_docs, self.dir / self.DOCS_FILE)
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        self.index, self.docs = index, docs

    def max_marginal_relevance_search(
        self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5
    ) -> list[Document]:
        """MMR: 질의와의 관련성과 이미 고른 문서와의 차별성을 함께 고려해 k개를 고른다."""
        import faiss
        import numpy as np
        from langchain_core.vectorstores.utils import maximal_marginal_relevance

        if not self.count():
            return []
        q = np.asarray([self.embeddings.embed_query(query)], dtype="float32")
        faiss.normalize_L2(q)
        _, idx = self.index.search(q, min(fetch_k, self.count()))
        cand = [int(i) for i in idx[0] if i >= 0]
        if not cand:
            return []
        cand_vecs = [self.index.reconstruct(i).tolist() for i in cand]
        picked = maximal_marginal_relevance(q[0], cand_vecs, lambda_mult=lambda_mult, k=min(k, len(cand)))
        return [self.docs[cand[i]] for i in picked]


_vectorstore: FaissStore | None = None


def get_vectorstore() -> FaissStore:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = FaissStore(config.DB_DIR, get_embeddings())
    return _vectorstore


def vectorstore_ready() -> bool:
    if not FaissStore.files_exist(config.DB_DIR):
        return False
    try:
        return get_vectorstore().count() > 0
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# Extract · Split
# ─────────────────────────────────────────────────────────────
# 한 파일 안에서 법령을 구분하는 마크다운 제목: "# 근로기준법"
LAW_HEADING = re.compile(r"(?m)^#\s+(.+?)\s*$")
# 줄 맨 앞에 오는 "제55조(휴일)" / "제7조의2(…)" / "제5조 삭제 <2020. 5. 26.>" 형태를 조문 시작으로 본다.
# 본문 속 "제2조제1항" 같은 인용은 줄 맨 앞이 아니거나 뒤에 제목·삭제가 없어서 제외된다.
ARTICLE_HEADER = re.compile(r"(?m)^\s*(제\s*\d+\s*조(?:\s*의\s*\d+)?)\s*(?:\(([^)\n]{1,40})\)|(삭제))")
# "부칙 <법률 제20520호, 2024. 10. 22.>" 같은 부칙 시작 줄 (부칙의 제1조가 본칙 제1조와 섞이지 않도록 구분)
ADDENDA_HEADER = re.compile(r"(?m)^\s*부\s*칙(?:\s*<[^>\n]*>)?\s*$")


def extract_text(path: Path) -> str:
    """① Extract Text: 지식베이스 문서(MD·TXT)를 읽고 HTML 주석(작성 안내문)을 제거한다.
    BOM이 붙은 UTF-8 파일도 첫 줄 제목이 인식되도록 utf-8-sig로 읽는다."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S)


def law_name_from_path(path: Path) -> str:
    """'근로기준법(법률)(20251023).md' → '근로기준법'"""
    name = re.sub(r"\(.*?\)", "", path.stem)
    return name.replace("_", " ").strip() or path.stem


def split_by_law(text: str, default_law: str) -> list[tuple[str, str]]:
    """'# 근로기준법' 같은 마크다운 제목으로 한 파일 안의 여러 법령을 나눈다. 제목이 없으면 파일명이 법령명.
    첫 제목 앞에 본문이 있으면 버리지 않고 파일명 법령으로 묶는다."""
    heads = list(LAW_HEADING.finditer(text))
    if not heads:
        return [(default_law, text)]
    sections = []
    lead = text[: heads[0].start()]
    if lead.strip():
        sections.append((default_law, lead))
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        sections.append((h.group(1).strip(), text[h.end() : end]))
    return sections


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", ". ", " ", ""],
    )


def split_law_text(text: str, law_name: str, source: str) -> list[Document]:
    """② Split Text: 조문 단위 Semantic Chunking + Chunking with Metadata.

    - 법령은 '제N조(제목)'이 의미 단위이므로 조문 경계로 먼저 자른다.
    - 긴 조문은 RecursiveCharacterTextSplitter(overlap 포함)로 다시 나누되,
      모든 하위 청크 앞에 '[근로기준법 제55조(휴일)]' 헤더를 붙여 맥락을 잃지 않게 한다.
    - 조문 구조가 없는 문서(가이드북 등)는 일반 재귀 분할로 처리한다.
    """
    splitter = _splitter()
    headers = list(ARTICLE_HEADER.finditer(text))

    def plain_chunks(body: str, label: str, title: str) -> list[Document]:
        return [
            Document(
                page_content=f"[{label}]\n{chunk}",
                metadata={"law": law_name, "article": "", "title": title, "part": j, "source": source},
            )
            for j, chunk in enumerate(c for c in splitter.split_text(body) if c.strip())
        ]

    if not headers:
        return plain_chunks(text, law_name, "")

    docs = plain_chunks(text[: headers[0].start()].strip(), f"{law_name} 머리말", "머리말")

    addenda = [(a.start(), a.group(0).strip()) for a in ADDENDA_HEADER.finditer(text)]
    for i, m in enumerate(headers):
        if m.group(3):  # 삭제된 조문: 내용이 없으므로 인덱싱하지 않는다
            continue
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        # 다음 부칙 시작 줄이 이 조문 안에 있으면 거기서 끊는다
        end = min([end] + [pos for pos, _ in addenda if m.start() < pos < end])
        body = text[m.start() : end].strip()
        article = re.sub(r"\s+", "", m.group(1))
        title = m.group(2).strip()
        section = next((label for pos, label in reversed(addenda) if pos < m.start()), "")
        if section:
            section = re.sub(r"\s+", "", section)
            article = f"{section} {article}"  # 예: "부칙<법률제20520호,2024.10.22.> 제1조"
        header = f"[{law_name} {article}({title})]"
        pieces = [body] if len(body) <= config.CHUNK_SIZE else splitter.split_text(body)
        docs.extend(
            Document(
                page_content=f"{header}\n{piece}",
                metadata={"law": law_name, "article": article, "title": title, "part": j, "source": source},
            )
            for j, piece in enumerate(pieces)
        )
    return docs


def chunk_file(path: Path) -> list[tuple[str, list[Document]]]:
    """파일 하나를 (법령명, 청크 목록) 묶음으로 나눈다. 내용이 거의 없으면 빈 목록."""
    text = extract_text(path)
    if len(text.strip()) < 20:
        return []
    return [(law, split_law_text(section, law, path.name)) for law, section in split_by_law(text, law_name_from_path(path))]


# ─────────────────────────────────────────────────────────────
# Embed · Index
# ─────────────────────────────────────────────────────────────
def knowledge_files(data_dir: Path | None = None) -> list[Path]:
    """data/ 폴더의 .md·.txt 파일. 없으면 프로젝트 루트에 올린 labor_law_kb.md를 쓴다
    (폴더를 만들기 어려운 실습 환경 대비. README.md 같은 다른 파일은 읽지 않도록 이름을 고정)."""
    data_dir = data_dir or config.DATA_DIR
    files = sorted(p for p in data_dir.glob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"})
    if not files and (config.BASE_DIR / config.KB_FILENAME).is_file():
        files = [config.BASE_DIR / config.KB_FILENAME]
    return files


def build_manifest(files: list[Path]) -> dict:
    return {
        "embedding_model": config.EMBEDDING_MODEL,
        "base_url": config.BASE_URL,
        "chunking": {"version": CHUNKER_VERSION, "size": config.CHUNK_SIZE, "overlap": config.CHUNK_OVERLAP},
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }


def index_is_stale(data_dir: Path | None = None) -> bool:
    """인덱스가 없거나 손상됐거나, 지식베이스 파일(추가·수정·삭제)·청킹 설정·임베딩 모델/서버가 바뀌었으면 True.
    다른 임베딩 모델로 만든 벡터와는 비교할 수 없으므로 모델이 바뀌면 반드시 다시 만든다."""
    files = knowledge_files(data_dir)
    if not files:
        return False
    manifest_file = config.DB_DIR / FaissStore.MANIFEST_FILE
    if not FaissStore.files_exist(config.DB_DIR) or not manifest_file.exists():
        return True
    try:
        saved = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if saved != build_manifest(files):
        return True
    try:
        FaissStore(config.DB_DIR)  # 불러와서 벡터·문서 개수가 맞는지 확인
    except Exception:
        return True
    return False


def ensure_index(data_dir: Path | None = None) -> None:
    """처음 실행하거나 지식베이스가 바뀌었으면 자동으로 (다시) 인덱싱한다."""
    if index_is_stale(data_dir):
        print("[i] 지식베이스를 인덱싱합니다 (처음 실행, data/·청킹 설정·임베딩 모델 변경 또는 손상 감지)...")
        ingest(data_dir)


def ingest(data_dir: Path | None = None) -> int:
    """③ Embedding + ④ Indexing: 청크를 임베딩해 FAISS 인덱스로 저장한다.

    기존 인덱스를 잃지 않도록 (1) 텍스트 추출·청킹 → (2) 임베딩 계산을 모두 끝낸 뒤에야
    (3) 새 인덱스로 교체한다. 중간에 실패하면 기존 DB는 그대로 남는다.
    """
    global _vectorstore
    data_dir = data_dir or config.DATA_DIR
    files = knowledge_files(data_dir)
    if not files:
        print(f"[!] {data_dir} 에 지식베이스 파일(.md/.txt)이 없습니다.")
        return 0

    all_docs: list[Document] = []
    for path in files:
        sections = chunk_file(path)
        if not sections:
            print(f"  - {path.name}: 내용이 비어 있음 → 건너뜀")
        for law, docs in sections:
            n_articles = len({d.metadata["article"] for d in docs if d.metadata["article"]})
            print(f"  - {path.name} › {law}: 조문 {n_articles}개 → 청크 {len(docs)}개")
            all_docs.extend(docs)

    if not all_docs:
        print("[!] 인덱싱할 청크가 없습니다. 기존 벡터DB는 그대로 둡니다.")
        return 0

    # (2) 임베딩을 먼저 계산 — API 오류가 나도 기존 DB는 건드리지 않은 상태
    embeddings = get_embeddings()
    texts = [d.page_content for d in all_docs]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), config.EMBED_BATCH):
        vectors.extend(embeddings.embed_documents(texts[start : start + config.EMBED_BATCH]))
    if len(vectors) != len(all_docs):
        raise RuntimeError(f"임베딩 개수({len(vectors)})가 청크 개수({len(all_docs)})와 다릅니다. 기존 벡터DB는 그대로 둡니다.")

    # (3) 교체: 기존 파일을 읽지 않는 새 저장소로 만든다 (기존 DB가 손상돼 있어도 다시 만들 수 있도록)
    store = FaissStore(config.DB_DIR, embeddings, load=False)
    store.build(all_docs, vectors, build_manifest(files))
    _vectorstore = store
    print(f"[✓] 총 {len(all_docs)}개 청크를 '{config.DB_DIR.name}/' 에 인덱싱했습니다.")
    return len(all_docs)

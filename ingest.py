"""把 corpus/ 目录下的 IvorySQL 中文文档切块、向量化并写入本地 Chroma 库。

用法:
    python ingest.py
"""

from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

import os

load_dotenv()

CORPUS_DIR = Path("corpus")
DB_DIR = Path("db")


def get_embeddings() -> OpenAIEmbeddings:
    """智谱开放平台的 OpenAI 兼容 embeddings 接口。"""
    return OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "embedding-3"),
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_BASE_URL"),
        chunk_size=64,  # 智谱嵌入接口单次最多接受 64 条输入
    )


def main() -> None:
    docs = []
    for path in sorted(CORPUS_DIR.glob("*.adoc")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": f"corpus/{path.name}"}))
    print(f"载入 {len(docs)} 个文档文件")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"切分为 {len(chunks)} 个文本块")

    db = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=str(DB_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"向量库构建完成 -> {DB_DIR}/ （{db._collection.count()} 条向量）")


if __name__ == "__main__":
    main()

"""IvorySQL 中文文档智能问答助手（命令行版）。

用法:
    交互模式:  python qa.py
    单次提问:  python qa.py "IvorySQL 支持哪些安装方式？"

流程: 提问 -> Chroma 向量检索 Top-K 相关文档块 -> 拼入提示词 -> GLM 生成回答 -> 附引用来源
"""

import sys

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import os

load_dotenv()

SYSTEM_TEMPLATE = """你是 IvorySQL 数据库的文档助手，根据下面提供的参考资料回答用户问题。
要求：
1. 只依据参考资料回答，不要编造；资料中没有的内容要明确说明"参考资料中未提及"。
2. 回答用中文，条理清晰，必要时分点。
3. 回答末尾单独列出引用的文档文件名。

<参考资料>
{context}
</参考资料>"""


def format_docs(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        source = d.metadata.get("source", "未知来源")
        parts.append(f"[{i}] 来源: {source}\n{d.page_content}")
    return "\n\n".join(parts)


def main() -> None:
    embeddings = OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "embedding-3"),
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_BASE_URL"),
        chunk_size=64,  # 智谱嵌入接口单次最多接受 64 条输入
    )
    db = Chroma(
        persist_directory="db",
        embedding_function=embeddings,
    )
    retriever = db.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(
        model=os.getenv("CHAT_MODEL", "glm-5.3-flash"),
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url=os.getenv("ZHIPU_BASE_URL"),
        temperature=0.2,
    )

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_TEMPLATE), ("human", "{question}")]
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    if len(sys.argv) > 1:  # 单次提问模式
        question = " ".join(sys.argv[1:])
        print(f"问: {question}\n")
        print(chain.invoke(question))
        return

    print("IvorySQL 中文文档问答助手（输入 exit 退出）")
    print("=" * 50)
    while True:
        try:
            question = input("\n问: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit", "q"}:
            break
        print("\n答: " + chain.invoke(question))


if __name__ == "__main__":
    main()

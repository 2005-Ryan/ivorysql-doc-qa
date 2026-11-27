# IvorySQL 中文文档智能问答助手

基于 **LangChain** 框架与**在线大模型（智谱 GLM）** 开发的 RAG（检索增强生成）智能应用：把 IvorySQL 数据库的全部中文官方文档（81 个页面，1.8MB）切块并向量化存入本地向量数据库，用户提问时先检索最相关的文档片段，再交给大模型基于这些资料生成回答，**并标注引用来源**，从机制上抑制大模型"编造答案"的问题。

## 功能特性

- **本地知识库问答**：仅依据 IvorySQL 官方中文文档回答，不凭空编造
- **引用溯源**：每个回答末尾列出所引用的文档文件，答案可回查
- **向量化检索**：中文语义检索（embedding-3 模型），Top-K 召回相关文档块
- **两种使用方式**：交互式命令行问答 / 单次提问
- **语料可替换**：把任何 `.adoc`/文本文件放进 `corpus/` 重新执行入库即可构建自己的知识库

## 架构

```
                 ┌──────────────────────────────────────────────┐
                 │                  使用者提问                    │
                 └──────────────────────┬───────────────────────┘
                                        │
                 ┌──────────────────────▼───────────────────────┐
   离线入库        │        Chroma 向量数据库（本地持久化）          │      在线问答
 (ingest.py)     │  81 个文档 → 1835 个文本块 → 语义向量           │   (qa.py)
                 └──────────────────────┬───────────────────────┘
                                        │ Top-4 相似块
                 ┌──────────────────────▼───────────────────────┐
                 │   提示词模板：系统指令 + 检索到的参考资料 + 问题    │
                 └──────────────────────┬───────────────────────┘
                                        │
                 ┌──────────────────────▼───────────────────────┐
                 │      智谱 GLM（glm-5.3-flash，OpenAI 兼容接口）  │
                 └──────────────────────┬───────────────────────┘
                                        │
                 ┌──────────────────────▼───────────────────────┐
                 │          回答 + 引用来源（corpus/*.adoc）        │
                 └──────────────────────────────────────────────┘
```

技术栈与版本：Python 3.13 / LangChain 0.3 / ChromaDB / 智谱开放平台（chat: `glm-5.3-flash`, embeddings: `embedding-3`）

## 环境要求

- Python 3.10+（开发环境为 3.13.7）
- 一个智谱开放平台 API Key（[注册](https://open.bigmodel.cn/) 后在控制台获取；`glm-5.3-flash` 为免费模型）

## 安装与配置

```bash
# 1. 克隆仓库
git clone https://github.com/2005-Ryan/ivorysql-doc-qa.git
cd ivorysql-doc-qa

# 2. 创建虚拟环境并安装依赖
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS
pip install -r requirements.txt

# 3. 配置密钥
copy .env.example .env         # Windows
# cp .env.example .env         # Linux/macOS
# 编辑 .env，填入你的 ZHIPU_API_KEY
```

`.env` 内容说明：

| 变量 | 说明 |
|---|---|
| `ZHIPU_API_KEY` | 智谱开放平台 API 密钥 |
| `ZHIPU_BASE_URL` | OpenAI 兼容接口地址（默认已填好） |
| `CHAT_MODEL` | 对话模型，默认 `glm-5.3-flash`（免费） |
| `EMBEDDING_MODEL` | 向量模型，默认 `embedding-3` |

## 使用方法

```bash
# 第一步：构建知识库（首次使用必执行，约 2~4 分钟）
python ingest.py

# 第二步 A：交互式问答
python qa.py

# 第二步 B：单次提问
python qa.py "IvorySQL 支持哪些安装方式？"
```

## 运行示例

**示例 1（文档内问题）**：

```
$ python qa.py "IvorySQL 和 PostgreSQL 是什么关系？"

根据参考资料，IvorySQL 与 PostgreSQL 的关系如下：

## 核心关系

**IvorySQL 是基于 PostgreSQL 数据库开发的**，同时与 Oracle 数据库兼容，具有强大的
兼容性。它既适用于 PostgreSQL 数据库场景，也适用于 Oracle 数据库场景。

## 具体体现

1. **继承 PostgreSQL**：IvorySQL 以 PostgreSQL 为基础进行开发，因此天然具备
   PostgreSQL 的能力和适用场景。

2. **增强 Oracle 兼容性**：在 PostgreSQL 基础之上，IvorySQL 通过与内核绑定的插件
   **ivorysql_ora** 来实现兼容 Oracle 的功能……

3. **PL/iSQL 过程语言**：IvorySQL 的亮点之一是 PL/iSQL 过程语言，它支持 Oracle
   的 PL/SQL 语法。

---

**引用文档**：corpus/2.adoc
```

**示例 2（语料外问题，验证反编造）**：

```
$ python qa.py "如何用 Rust 给 IvorySQL 写扩展？"

根据您提供的问题，我需要明确说明：**参考资料中未提及**如何用 Rust 给 IvorySQL
写扩展的相关内容。

提供的参考资料主要涵盖以下主题：……

如果您想了解如何为 IvorySQL（或 PostgreSQL 系数据库）编写扩展，建议查阅 IvorySQL
官方文档中的扩展开发相关章节。由于 IvorySQL 兼容 PostgreSQL，一般也可参考
PostgreSQL 扩展开发的通用资料，但这超出了当前参考资料的范围。
```

可以看到：知识库覆盖的问题回答准确且可溯源；知识库没有的内容会被如实说明，而不是编造答案。

## 项目结构

```
ivorysql-doc-qa/
├── ingest.py          # 知识库构建：文档加载 → 切块 → 向量化 → 入库
├── qa.py              # 问答主程序：检索 → 提示词组装 → LLM 生成 → 输出
├── corpus/            # 语料：IvorySQL 官方中文文档（Apache-2.0）
├── db/                # Chroma 向量库（运行 ingest.py 后生成，不入库）
├── .env.example       # 配置模板
├── requirements.txt   # 依赖清单
└── README.md
```

## 设计说明

**为什么选 RAG 而不是直接问大模型**：通用大模型的训练数据里对 IvorySQL 这类垂直开源项目的知识既陈旧又稀疏，直接提问极易得到编造的答案。RAG 把"闭卷考试"变成"开卷考试"——模型只回答检索到的真实文档内容，答案可溯源，这正是知识库问答场景的标准做法。

**切块策略**：使用 `RecursiveCharacterTextSplitter`，块长 700 字符、重叠 80 字符，分隔符优先级为段落 > 换行 > 中文句读，兼顾语义完整性和检索粒度。

**检索参数**：Top-K 取 4——实测 IvorySQL 文档单个主题的描述通常分布在 2~3 个相邻块中，K=4 在召回率与噪声之间平衡较好。

## 局限与改进方向

- 当前为命令行界面，后续可用 Gradio/Streamlit 加一层 Web UI
- 检索为纯向量检索，可引入 BM25 混合检索与重排序（rerank）进一步提升召回质量
- 语料更新需手动重新入库，可加 CI 定期同步上游文档仓库
- 未做多轮对话的记忆管理，可结合会话历史改写查询

## 语料许可

`corpus/` 内文档来自 [IvorySQL 官方文档仓库](https://github.com/IvorySQL/ivorysql_docs)（Apache License 2.0），仅作检索语料使用，内容未做修改。

## 作者

杜润东（东北大学软件学院）·《开源软件构建技术》课程作业 · 2026-11

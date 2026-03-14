# DEV_SPEC — 「刘备」虚拟角色聊天系统（Python / LoRA / RAG）

> 本文档用于指导本开源项目从需求到实现、测试、评估、发布的完整开发流程；重点优先完成“微调（LoRA）”部分，并为后续 RAG、长对话记忆与评估体系预留规范接口。

---

## 1. 项目概述

### 1.1 项目定位

- 类型：**Roleplay LLM Application（角色扮演型大语言模型应用）**
- 角色：小说《三国演义》人物 **刘备**
- 目标：
  1) **人格对话**：稳定输出“刘备”语言风格与人格特征  
  2) **剧情知识问答**：基于**知识库检索**回答世界观/人物关系/剧情问题，降低胡编  
  3) **长对话上下文管理**：具备连续对话能力（记忆与总结）  
  4) **质量可量化**：建立评估体系，拒绝“凭感觉调参”

### 1.2 设计理念（必须遵守）

- **人格与知识解耦**：人格主要来自微调与提示词；知识主要来自 RAG 与可审计证据。
- **证据优先**：涉及剧情/设定回答必须可追溯到检索片段；无法检索到时要有标准化策略（以符合角色人格的方式承认不确定/给出保守回答）。
- **可复现**：训练、构建知识库、评估必须有固定配置、随机种子、数据版本与产物签名。
- **可回归**：任何优化都要能在离线评测中证明收益，防止“越改越飘”。

### 1.3 非目标（明确边界，避免范围膨胀）

- 不追求通用聊天助手能力；优先角色一致性与剧情准确性。
- 不实现在线多租户商业化系统（先本地/单机可用）。
- 不做无依据的“史实考据”，以项目内知识库为准（除非另行扩展“史实库”）。

---

## 2. 核心模块（职责说明）

> 模块之间通过**清晰接口**连接；每个模块必须具备最小可测试单元。

### 2.1 `data`（数据与语料管线）

- 负责：语料导入、清洗、切分、标注（如有）、格式化为训练/评估数据集
- 输出：版本化数据集（训练/验证/测试），含统计报告（条数、长度分布、去重率等）

### 2.2 `finetune`（LoRA 微调训练）

- 负责：基座模型加载、LoRA 配置、训练循环、断点续训、产物导出（adapter/merged）
- 输出：可复现实验（配置+日志+权重），并提供基础离线评估

### 2.3 `memory`（长对话上下文管理）

- 负责：会话存储、窗口策略、摘要策略、角色记忆（事实/偏好/关系）抽取与回写
- 输出：对 LLM 的“可控上下文”（短期 + 长期摘要 + 角色状态）

### 2.4 `inference`（推理与编排）

- 负责：统一生成入口（prompt 模板、RAG 上下文、memory 上下文、解码参数）
- 输出：标准 `ChatResponse`（文本 + 引用证据 + 元信息）

### 2.5 `eval`（评估体系）

- 负责：检索指标、回答忠实度/一致性指标、回归基准集、自动化报告
- 输出：可比较的评估报告（JSON + Markdown），可用于 CI 门禁

### 2.6 `api` / `cli`

- `cli`：本地对话、回放、导出日志  
- `api`：本地 HTTP API（后续可选），提供标准化请求/响应结构

### 2.7 `observability`（日志与可观测性）

- 负责：统一日志格式、关键事件埋点（检索、拼接、生成、耗时、token）
- 输出：便于定位问题与做 A/B 的结构化日志

### 2.8 `rag`（检索增强生成，追加功能：最后实现）

- 负责：知识文本入库、embedding、chroma 检索、片段重排、上下文拼接策略
- 输出：可审计的 `retrieval_result`（含 chunk_id、来源、相似度、片段文本）

---

## 3. 技术架构（调用关系 / 数据流 / RAG 流水线）

### 3.1 总体数据流（概念）

- 训练阶段：`BaiJia语料` → `data` → `finetune` → `LoRA适配器(刘备)`
- 在线对话（基础能力，不依赖 RAG）：`user message` → `memory`（取上下文）→ `inference.generate`
- 知识问答（追加功能，最后实现）：`剧情/世界观/人物关系文本` → `rag.indexing` → `chroma`；对话时 `rag.retrieve`（取证据）→ `inference.generate`

### 3.2 运行时架构图

```mermaid
flowchart LR
U[User] -->|message| ORCH[Orchestrator / inference]
ORCH --> MEM[memory]
ORCH -.->|use_rag| RET[rag.retrieve]
RET --> VDB[chroma]
RET -->|topk chunks| ORCH
MEM -->|history + summary| ORCH
ORCH --> LLM[Base LLaMA + LoRA]
LLM --> ORCH --> R[Response + citations]
```

### 3.3 RAG 检索流水线（追加功能；必须产出可审计结果）

1) Query 规范化（去噪、语言检测、可选改写）  
2) Embedding（bce-embedding-base_v1 或等价）  
3) Chroma 相似度检索 topK  
4) 可选：重排（cross-encoder 或基于规则的重排）  
5) Chunk 拼接（长度预算、去冗余、多源覆盖）  
6) 注入 Prompt（以“证据块”形式进入上下文）  
7) 生成回答 + **引用证据（chunk_id / source）**

---

## 4. 测试方案（代码测试 + 评估指标 + 质量方法）

> 测试分两类：**工程正确性（tests）** 与 **效果质量（eval）**。两者都必须自动化。

### 4.1 工程测试（单元 / 集成）

- 单元测试（必须）：
  - `data`：清洗规则、切分函数、格式转换一致性
  - `memory`：窗口策略、摘要更新规则、会话读写
  - `inference`：prompt 渲染、参数校验、输出结构
- 单元测试（追加功能完成后必须）：
  - `rag`：chunking、检索参数、去重、拼接预算
- 集成测试（至少覆盖关键链路）：
  - `memory → prompt → generate` 的端到端可跑通
- 集成测试（追加功能完成后至少覆盖关键链路）：
  - `rag.retrieve → prompt → generate` 的端到端可跑通
  - `memory + rag` 的组合行为（上下文长度约束、冲突处理）

### 4.2 评估体系（核心：可量化 + 可回归）

#### A) 检索质量（RAG）

- 指标（离线）：
  - `Recall@K`：目标证据是否被召回
  - `MRR@K`：正确证据的排名质量
  - `nDCG@K`：多证据相关性排序质量（有分级标签时）
- 数据集：
  - 构建 `rag_eval_set.jsonl`：每条包含 `query`、`gold_chunks`（或 gold 文档/段落 id）、可选 `hard_negatives`

#### B) 回答质量（忠实度与一致性）

- 忠实度（Faithfulness / Groundedness）：
  - 回答中涉及剧情事实必须能在检索证据中找到支撑（可做自动对齐 + 人审抽查）
  - 指标可用：`supported_claim_rate`、`hallucination_rate`
- 角色一致性（Persona Consistency）：
  - 风格：称谓、语气、价值观、常用表达
  - 禁止：跳出角色自称 AI/模型、现代网络口吻（除非定义“戏说模式”）
  - 指标建议：
    - `persona_violation_rate`（规则/分类器）
    - `style_score`（参考集相似度/LLM-as-judge，需固定评审模型与提示词版本）
- 对话连贯（Coherence / Memory）：
  - `contradiction_rate`：与历史对话/摘要矛盾比例
  - `carryover_success`：对前文关键信息的延续能力（基准用例）

#### C) 回归门禁（CI 推荐）

- 每次合并必须跑：
  - `unit tests` 全绿
  - `persona_violation_rate` 不高于阈值
- 启用 RAG（追加功能完成后）必须额外跑：
  - `rag metrics` 不低于基线（允许小幅波动需说明）
- 所有评估输出必须保存为可比较的 JSON（含版本号、配置 hash）

---

## 5. 系统架构与模块设计（架构图 / 目录结构 / 模块职责 / 数据流）

> 本节给出“要落地到代码层面”的模块拆分：每个阶段需要创建哪些文件、实现哪些类/函数、输入输出什么数据，以及用到的工具与技术。

### 5.1 工程约定（语言/工具/依赖）

- Python：建议 `3.11+`（统一虚拟环境；禁止在代码里依赖系统全局包）
- 核心训练与推理：
  - PyTorch
  - HuggingFace Transformers
  - PEFT（LoRA）
  - Accelerate（多卡/混合精度/分布式的统一入口）
  - Datasets（数据集与 map/filter）
- 质量与工程：
  - `pytest`（测试）
  - `ruff`（lint/format）
  - `pre-commit`（可选，统一钩子）
  - `pydantic`（schema 与配置校验）
- 追加功能（最后实现）：
  - `chromadb`（向量库）
  - embedding 模型推理（`transformers` 或 `sentence-transformers` 其一，需固定并版本化）

### 5.2 推荐目录结构（明确到“会新增哪些文件”）

```text
demo/
  DEV_SPEC.md
  README.md
  pyproject.toml
  src/
    app/
      __init__.py
      schemas.py                 # pydantic：请求/响应/检索结果等
      settings.py                # pydantic-settings：运行配置（路径/模型/开关）
      logging.py                 # 结构化日志（JSON）
      cli/
        __init__.py
        main.py                  # CLI 入口：chat / eval / finetune 子命令
      finetune/
        __init__.py
        dataset_builder.py       # 语料→SFT 数据集（jsonl/parquet）
        format_sft.py            # 统一对话格式（messages）
        train_lora.py            # 训练入口（accelerate/Trainer 二选一）
        export.py                # 导出 adapter/（可选）merge
      inference/
        __init__.py
        prompt_renderer.py       # prompt 模板与版本化
        model_loader.py          # base + lora 加载，量化/设备映射
        orchestrator.py          # memory /（可选 rag）编排
        generate.py              # 统一生成接口
      memory/
        __init__.py
        store.py                 # ConversationStore 抽象 + 实现（jsonl/sqlite）
        summarizer.py            # 摘要策略（规则/LLM）
        manager.py               # MemoryManager：窗口+摘要+角色状态
      eval/
        __init__.py
        persona_suite.py         # persona 基准集 runner + 指标
        judge.py                 # 规则/分类器/LLM-as-judge（需版本化）
        report.py                # 输出 JSON/Markdown 报告
      rag/                       # 追加功能（最后实现）
        __init__.py
        chunking.py              # 文本切分与去重
        embedding.py             # embedding 统一接口
        index.py                 # chroma 入库/重建索引
        retrieve.py              # 检索 + 重排 + 预算拼接
  configs/
    finetune/
      lora.yaml                  # 训练超参/路径/seed/模板
    inference/
      default.yaml               # 生成参数/模板版本/开关
    eval/
      persona.yaml               # persona 套件与阈值
    rag/                         # 追加功能（最后实现）
      indexing.yaml
      retrieval.yaml
  datasets/
    raw/                         # 不提交大文件；仅放说明与样例
    processed/                   # 训练/评估用的版本化产物（可用 DVC/外部存储）
  artifacts/
    lora/                        # 训练产物（adapter、日志、config snapshot）
    reports/                     # 评估报告（json/md）
    indexes/                     # 追加功能：chroma 持久化目录
  scripts/
  tests/
    test_format_sft.py
    test_prompt_renderer.py
    test_memory_store.py
    # 追加功能：test_rag_retrieve.py
```

### 5.3 数据与 Schema 规范（输入/输出必须稳定）

#### 5.3.1 SFT 训练数据（`datasets/processed/sft_*.jsonl`）

- 每行一个样本（JSONL），字段建议：
  - `id`: str（稳定 id，便于去重与追溯）
  - `messages`: list[{"role": "system"|"user"|"assistant", "content": str}]
  - `meta`: {"source": str, "character": "刘备", "license": str, ...}
- 约束：
  - 必须包含至少一轮 `user`→`assistant`
  - 禁止在 `assistant` 中出现“我是 AI/模型”等出戏语句（除非你定义“出戏模式”并单独训练）

#### 5.3.2 运行时请求/响应（`src/app/schemas.py`）

- `ChatRequest`
  - 输入：`session_id`, `user_message`, `mode`, `use_memory`, `use_rag`（追加功能开关）
- `ChatResponse`
  - 输出：`text`, `citations`（RAG 追加功能完成后才非空）, `meta`（模型、耗时、prompt_version 等）
- `RetrievalResult`（追加功能）
  - 输出：`query`, `topk`, `chunks[]: {chunk_id, source, score, text}`

### 5.4 模块设计（“要实现哪些类/函数”）

#### 5.4.1 `finetune`（LoRA）

- 关键类/函数建议：
  - `SFTDatasetBuilder`（`dataset_builder.py`）
    - 输入：`datasets/raw/*` + 清洗/采样配置
    - 输出：`datasets/processed/sft_train.jsonl`、`sft_valid.jsonl`、统计报告（`artifacts/reports/data_stats.json`）
  - `train_lora.main()`（`train_lora.py`）
    - 输入：`configs/finetune/lora.yaml`、processed 数据、base 模型路径
    - 输出：`artifacts/lora/<run_id>/adapter/`、训练日志、`config_snapshot.yaml`
  - `export_adapter()`（`export.py`）
    - 输入：adapter 目录
    - 输出：可用于推理加载的 adapter（以及可选 merged 权重；如 merged 会更占空间）
- 工具与技术要求：
  - 必须固定：随机种子、tokenizer 版本、prompt 模板版本、训练数据版本
  - 优先用 `accelerate` 作为启动入口（便于单卡/多卡一致）

#### 5.4.2 `inference`（推理编排：默认不依赖 RAG）

- 关键类/函数建议：
  - `ModelLoader`（`model_loader.py`）
    - 输入：base 模型路径 + adapter 路径 + 推理 dtype/设备映射配置
    - 输出：`model`, `tokenizer`
  - `PromptRenderer`（`prompt_renderer.py`）
    - 输入：`prompt_version` + `system/dev` 规则 +（可选）memory/rag 上下文
    - 输出：最终 prompt（或 chat messages）
  - `ChatOrchestrator`（`orchestrator.py`）
    - 输入：`ChatRequest`
    - 输出：`ChatResponse`
    - 行为：先取 memory，再渲染 prompt，再调用 `generate()`

#### 5.4.3 `memory`（长对话）

- 关键类/函数建议：
  - `ConversationStore`（`store.py`）
    - 最小接口：`append(session_id, role, content, ts)`、`load(session_id, limit)`、`load_summary(session_id)`、`save_summary(session_id, summary)`
  - `Summarizer`（`summarizer.py`）
    - 输入：历史对话（窗口）+ 既有 summary
    - 输出：新的 summary（字符串或结构化字段）
  - `MemoryManager`（`manager.py`）
    - 输入：`session_id`, 新消息
    - 输出：`memory_context`（窗口对话 + 摘要 + 角色状态）

#### 5.4.4 `eval`（可量化评估与回归）

- 关键类/函数建议：
  - `PersonaSuiteRunner`（`persona_suite.py`）
    - 输入：`datasets/processed/persona_eval.jsonl`（固定问法集）
    - 输出：`artifacts/reports/persona_report.json`（含 violation_rate/style_score 等）
  - `Judge`（`judge.py`）
    - 规则优先：先做可解释的规则/正则/关键词判定
    - 可选 LLM-as-judge：必须固定评审模型与提示词版本，并记录在报告 meta 中

#### 5.4.5 `rag`（追加功能：最后实现）

- 关键类/函数建议：
  - `Chunker`（`chunking.py`）：文本→chunks（含 `chunk_id/source/span`）
  - `EmbeddingModel`（`embedding.py`）：`embed(texts)->vectors`
  - `ChromaIndex`（`index.py`）：`build(rebuild: bool)` / `add(chunks)` / `persist()`
  - `Retriever`（`retrieve.py`）：`retrieve(query, topk)->RetrievalResult`（含去冗余与预算拼接）
- 约束：
  - 检索结果必须可审计（chunk_id/source/score/text）
  - `inference` 必须能在 `use_rag=false` 下运行（RAG 不应成为核心链路的硬依赖）

### 5.5 Prompt 规范（强约束）

- Prompt 分层：
  1) System：角色设定（刘备人格、语气、禁忌）
  2) Developer：输出格式、引用证据规则、遇到无证据如何回答
  3) Memory：摘要/关键信息（带轮次/时间）
  4) Context：RAG 证据块（追加功能；带来源 ID）
  5) User：当前问题
- 必须版本化：`prompt_version` 写入日志与响应 meta

---

## 6. 项目排期（分阶段拆解 + 验收标准；优先微调）

> 里程碑以“可验收产物”为准；每阶段必须产出可运行的最小系统与评估报告。

### Phase 0：工程脚手架（目标：可跑、可测、可追溯）

- 使用的工具与技术：`pyproject.toml`、`pytest`、`ruff`、`pydantic`、标准 `logging`（JSON 格式）
- 具体要做什么：
  - 创建：`src/app/schemas.py` 定义 `ChatRequest/ChatResponse`
  - 创建：`src/app/cli/main.py` 提供最小命令：`chat`（先回显/占位）、`finetune`（先占位）、`eval`（先占位）
  - 创建：`src/app/settings.py`（路径、模型名、开关、默认配置加载）
  - 创建：`src/app/logging.py`（统一结构化日志字段：run_id、session_id、latency_ms、prompt_version 等）
  - 创建：`tests/` 最少 5 个单测（schema 校验、prompt 渲染占位、store 占位等）
- 输入/输出：
  - 输入：无（脚手架）
  - 输出：可运行 CLI；测试可一键执行；日志可读可检索
- 验收：
  - 运行 `python -m app.cli.main chat` 可启动（哪怕先是 mock 回复）
  - `pytest` 全绿；`ruff` 通过

### Phase 1：微调（LoRA）— 首要交付（目标：得到“刘备适配器”）

- 使用的工具与技术：PyTorch、Transformers、PEFT（LoRA）、Datasets、Accelerate
- 具体要做什么（文件/类/功能）：
  1) 数据管线
     - 创建：`src/app/finetune/format_sft.py`
       - 功能：把 BaiJia 语料统一成 `messages` 格式（JSONL）
       - 输入：`datasets/raw/baijia/*`
       - 输出：`datasets/processed/sft_{train,valid,test}.jsonl`
     - 创建：`src/app/finetune/dataset_builder.py`（`SFTDatasetBuilder`）
       - 功能：清洗（去重/长度过滤/敏感或出戏过滤）、划分、统计
       - 输出：数据统计 JSON（样本数、平均长度、去重率、过滤原因计数）
  2) 训练入口
     - 创建：`configs/finetune/lora.yaml`（base 模型路径、超参、seed、模板版本、输出路径）
     - 创建：`src/app/finetune/train_lora.py`
       - 功能：加载 base+tokenizer → 注入 LoRA → 训练 → 保存 adapter + 训练日志
       - 输出：`artifacts/lora/<run_id>/adapter/`、`trainer_state.json`、`config_snapshot.yaml`
  3) 导出与推理可用性
     - 创建：`src/app/finetune/export.py`
       - 功能：校验 adapter 完整性；可选 merge（如需要）
       - 输出：`artifacts/lora/<run_id>/adapter/`（稳定可加载）
- 输入/输出：
  - 输入：base 模型、BaiJia 语料、训练配置
  - 输出：LoRA adapter（“刘备”角色模型）、数据/训练可追溯报告
- 验收（必须量化）：
  - 可复现：同配置重复训练，关键指标波动在可接受范围（需在报告中记录）
  - Persona 基准集上：`persona_violation_rate` 低于阈值；且相较未微调基座显著改善（对比报告）

### Phase 2：推理与角色对话 MVP（目标：能“像刘备一样聊天”，不依赖 RAG）

- 使用的工具与技术：Transformers（generate）、PEFT（加载 adapter）、Jinja2（可选，用于模板）
- 具体要做什么：
  - 创建：`src/app/inference/model_loader.py`（`ModelLoader`）
    - 输入：base 模型路径 + adapter 路径
    - 输出：`model/tokenizer`（含 dtype/设备映射）
  - 创建：`src/app/inference/prompt_renderer.py`（`PromptRenderer`）
    - 输入：system/dev 规则 + 用户消息 +（可选）memory_context
    - 输出：最终 messages/prompt；写入 `prompt_version`
  - 创建：`src/app/inference/generate.py`
    - 功能：统一解码参数（temperature/top_p/max_new_tokens/stop）
  - 落地 CLI 对话：
    - 更新：`src/app/cli/main.py` 的 `chat` 子命令（支持 session_id）
    - 输出：`ChatResponse`（暂不含 citations）
- 验收：
  - 能进行连续 5+ 轮对话且不频繁出戏（以 persona 套件与人工抽检共同确认）
  - 日志里能看到：run_id、prompt_version、生成耗时、token 估算（如可）

### Phase 3：长对话上下文管理（目标：连续性与记忆）

- 使用的工具与技术：sqlite（推荐）或 jsonl；可选用同一 LLM 做摘要（需开关与限额）
- 具体要做什么：
  - 创建：`src/app/memory/store.py`
    - 实现：`ConversationStore` + `SQLiteConversationStore`（推荐）
    - 输入：追加消息（role/content/ts）
    - 输出：窗口历史、summary
  - 创建：`src/app/memory/summarizer.py`
    - 功能：增量摘要（避免每轮全量重算）
    - 输出：summary（字符串或结构化：人物关系/承诺/近期目标）
  - 创建：`src/app/memory/manager.py`（`MemoryManager`）
    - 功能：窗口策略 + 摘要刷新策略 + 角色状态维护
  - 集成到推理编排：
    - 更新：`src/app/inference/orchestrator.py`（先 memory 再 prompt 再 generate）
- 验收：
  - memory 基准集上 `contradiction_rate` 下降（对比 Phase 2）
  - 能在 20+ 轮对话里保留关键事实（以 `carryover_success` 衡量）

### Phase 4：评估体系与回归门禁（目标：拒绝“凭感觉调优”）

- 使用的工具与技术：`pytest`、离线评测脚本（JSON 报告）、（可选）LLM-as-judge（版本化）
- 具体要做什么：
  - 创建：`datasets/processed/persona_eval.jsonl`（固定问法、覆盖关键人格维度）
  - 创建：`src/app/eval/persona_suite.py`（runner）
    - 输入：模型配置（base+adapter+prompt_version）、评测集
    - 输出：`artifacts/reports/persona_report.json` + `persona_report.md`
  - 创建：`src/app/eval/judge.py`
    - 实现：规则判定（出戏/不敬称谓/现代口吻/自称AI等）
  - 创建：`src/app/eval/report.py`
    - 功能：汇总、对比基线、生成趋势表
- 验收：
  - 每次迭代都能输出可比较报告（含 config hash、数据版本、代码版本）
  - CI（或本地门禁脚本）可阻止 persona 指标回退

### Phase 5：对外接口与可用性打磨（目标：可用、可演示、可复现）

- 使用的工具与技术：FastAPI（可选，本地 API）、Pydantic、结构化日志
- 具体要做什么：
  - CLI 完整化：`chat` 支持导出会话日志、重放、切换模型/adapter
  - （可选）创建：`src/app/api/`（FastAPI）
    - 路由：`POST /chat`（输入 `ChatRequest` 输出 `ChatResponse`）
  - 发布准备：`README.md`（运行方法、配置、评估方法、贡献指南）
- 验收：
  - 新机器按 README 能复现：训练产物加载、对话 demo、评估报告生成

### Phase 6：RAG 知识库（追加功能：最后实现）

- 使用的工具与技术：`chromadb`、embedding 模型、（可选）重排器
- 具体要做什么：
  1) 知识数据规范
     - 创建：`datasets/processed/kb_docs.jsonl`
       - 字段：`doc_id/source/title/text/license`
  2) 索引构建
     - 创建：`src/app/rag/chunking.py`（`Chunker`）
       - 输入：kb_docs
       - 输出：chunks（chunk_id、source、text、span）
     - 创建：`src/app/rag/embedding.py`（`EmbeddingModel`）
       - 输入：chunks.text
       - 输出：vectors（需记录 embedding 模型版本）
     - 创建：`src/app/rag/index.py`
       - 输出：`artifacts/indexes/chroma/`（持久化）
  3) 在线检索与证据注入
     - 创建：`src/app/rag/retrieve.py`（`Retriever`）
       - 输入：query
       - 输出：`RetrievalResult`（topk chunks + score）
     - 更新：`src/app/inference/orchestrator.py`
       - 行为：当 `use_rag=true` 时检索→拼接证据块→生成→返回 citations
  4) 检索评估与门禁
     - 创建：`datasets/processed/rag_eval_set.jsonl`（query + gold_chunks）
     - 创建：`src/app/eval/rag_metrics.py`（或并入 `eval/`）
       - 输出：Recall@K、MRR@K、nDCG@K 报告
- 验收：
  - 回答包含 citations，且 chunk 可追溯到 source
  - `rag metrics` 不低于基线；启用 RAG 后整体幻觉率下降（以 groundedness 指标与抽检佐证）

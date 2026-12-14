# 企业智能知识助手（Enterprise AI Assistant）

> 一个基于 DeepSeek + RAG + Function Calling 的 Python 复合 AI 项目。  
> 面向企业内部文档问答场景：上传制度文档 → 提问 → 得到**带引用、可拒答**的答案；同时具备工具调用能力，可完成多步任务。

**项目定位**：求职作品集项目。追求"每个模块都能逐行讲透"，而不是堆砌框架。

---

## 一、它能做什么

| 能力         | 说明                             | 演示问题                |
| ---------- | ------------------------------ | ------------------- |
| 文档问答（RAG）  | 从内部文档中检索并回答，附来源引用              | "年假怎么计算？"           |
| 拒答兜底       | 相似度低于阈值时明确说"资料中未提及"，不编造        | "公司的食堂菜单是什么？"       |
| 流式输出       | SSE 逐字返回，带来源元信息                | 勾选"流式输出"提问          |
| Agent 工具调用 | Function Calling + ReAct 多步推理  | "查杭州天气，并算 (12+8)*2" |
| Web 界面     | 原生 HTML/JS，零前端框架依赖             | 访问 `/ui`            |
| 工程规范       | 配置集中、类型注解、日志、pytest、Docker、Git | 见下文                 |

---

## 二、技术架构

```mermaid
flowchart LR
    U[用户提问] --> API[FastAPI<br/>/chat /chat/stream]
    API -->|普通问答| RAG[RAG Pipeline]
    API -->|use_agent| AG[Agent ReAct 循环]

    subgraph RAG链路
      RAG -> RET[retriever<br/>召回→重排→阈值]
      RET -> VS[Chroma 向量库]
      RET -> EMB[Embedding<br/>tfidf / local / 云端]
      RAG -> LLM[DeepSeek Chat API]
    end

    subgraph Agent链路
      AG -> LLM
      AG -> TOOLS[工具注册表<br/>计算器/天气/订单/知识库]
    end

    LLM --> A[带引用的答案]
```

**关键设计**：

- **Embedding 可插拔**：DeepSeek 不提供 Embedding API，因此向量化做成工厂模式，三种实现共用一个接口，改 `.env` 即可切换。
- **两阶段检索**：先召回 top_k=8，再重排取 top_n=3，最后按相似度阈值过滤。
- **原生 Function Calling**：不依赖 LangChain，自己实现 ReAct 循环，每一步都有日志和轨迹。

---

## 三、5 分钟启动

```bash
# 1. 进入项目目录
cd enterprise-assistant

# 2. 建虚拟环境（Windows）
python -m venv .venv
.venv\Scripts\activate

# 3. 装依赖
pip install -r requirements-dev.txt

# 4. 配置 Key
copy .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY

# 5. 启动自检
python scripts/doctor.py

# 6. 灌入示例文档
python scripts/ingest.py --reset

# 7. 命令行体验（无需 Web）
python scripts/cli_chat.py
# 问：年假怎么计算？

# 8. 启动 Web 服务
uvicorn app.main:app --reload
# 浏览器打开 http://127.0.0.1:8000/ui
# 接口文档 http://127.0.0.1:8000/docs
```

---

## 四、API 调用示例

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# RAG 问答
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "年假怎么计算？"}'

# Agent 工具调用
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "查一下杭州天气，再算 (12+8)*2", "use_agent": true}'

# 流式问答（SSE）
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "报销标准是什么？"}'

# 重新入库
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"reset": true}'
```

---

## 五、目录结构

```
enterprise-assistant/
├── app/
│   ├── config.py          配置中心（所有可变项集中一处）
│   ├── llm/               统一调用层 / 提示词 / 数据结构
│   ├── rag/               文档加载→切块→Embedding→向量库→重排→问答
│   ├── agent/             工具定义 / 执行器 / ReAct 循环
│   ├── api/               路由 / 请求模型 / 依赖注入
│   ├── web/               原生前端页面
│   └── main.py            FastAPI 入口
├── scripts/               ingest / cli_chat / doctor
├── data/raw/              示例文档（脱敏虚构）
├── tests/                 8 个测试文件（monkeypatch，不烧 Key）
└── examples/              演示问题清单

```

---

## 六、测试

```bash
pytest
```

所有测试都用 `monkeypatch` 模拟 HTTP 请求，**不消耗 API Key、不依赖网络**。  
覆盖：配置校验、请求体结构（thinking 字段）、异常重试、切块重叠、TF-IDF 持久化、向量库增删查、RAG 拒答、工具安全、Agent 两轮循环。

---

## 七、配置项说明

见 `.env.example`（每项都有注释）。最常调的几个：

| 变量                             | 默认               | 含义                                                      |
| ------------------------------ | ---------------- | ------------------------------------------------------- |
| `DEEPSEEK_MODEL`               | `deepseek-flash` | 当前官方推荐模型名                                               |
| `EMBEDDING_PROVIDER`           | `tfidf`          | tfidf / local / openai_compat                           |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500 / 80         | 切块大小与重叠                                                 |
| `TOP_K` / `TOP_N`              | 8 / 3            | 召回数 / 重排后保留数                                            |
| `SCORE_THRESHOLD`              | 0.08             | 低于此相似度直接拒答。跟 Embedding 方案相关：TF-IDF 用 0.08，语义模型用 0.4~0.6 |
| `MAX_AGENT_STEPS`              | 6                | Agent 循环上限，防死循环                                         |

---

## 八、常见问题

**Q：doctor 说 Key 未配置？**  
复制 `.env.example` 为 `.env` 并填 Key。注意 `.env` 不要提交到 Git。

**Q：问什么都拒答？**  
先跑 `python scripts/ingest.py --reset` 确认入库；再看 `/health` 的 documents 是否大于 0；若是 TF-IDF，确认 `data/cache/tfidf.pkl` 存在。

**Q：想用语义检索（"休假"能匹配"年假"）？**  
`pip install sentence-transformers`，然后把 `.env` 里 `EMBEDDING_PROVIDER` 改成 `local`，重新 `ingest.py --reset`。国内下载需设置 `HF_ENDPOINT=https://hf-mirror.com`（已在 .env.example 配好）。

**Q：DeepSeek 报 400？**  
若使用 `thinking=true` 且带 `tools`，必须完整回传 `reasoning_content`。本项目默认非思考模式规避此问题。

---

## 九、面试亮点（详见 docs/03-面试题库.md）

1. **核对官方文档修正过时写法**：旧教程用 `deepseek-chat` 和 `reasoning_effort:none`，实际当前应为 `deepseek-flash` + `thinking:{type:disabled}`。
2. **Embedding 供应商解耦**：DeepSeek 无 Embedding API，用工厂模式支持三种实现，秒级降级。
3. **TF-IDF 持久化坑**：vectorizer 必须 `joblib.dump`，否则重启后词表漂移、检索全乱。
4. **Function Calling 消息配对**：`assistant(tool_calls)` 后必须紧跟 `tool` 消息且 id 对应；思考模式还需回传 `reasoning_content`，否则 400。
5. **防幻觉三板斧**：阈值拒答 + Prompt 硬约束 + 显示引用来源。
6. **可观测性**：Agent 每步记录 `steps` 和 `tool_trace`，`max_steps` 防死循环。

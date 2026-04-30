# DuetPPR · 双图实体链接 + 联合 Personalized PageRank

> **核心一句话**：让用户的"会话小图"通过**显式实体链接**接入语料"主图"的 PPR 检索，主图 PPR 接受小图实体作为**额外种子**，让多轮对话里"用户最近聚焦的话题"真正左右**召回内容本身**——而不是只影响 prompt 措辞。

[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](#测试)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](#)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](#许可)

---

## 1. 研究动机（Findings）

我们在阅读 DuetRAG（HippoRAG 的 dual-graph fork）源码时发现一个被预留但**从未使用**的扩展点：

> `DuetRAG/src/duetrag/small_graph.py` 定义了 `links_to_main` 边类型，但 grep 全仓库**零次写入、零次读取**。检索时主图走 PPR、小图走 embedding+一跳邻居，**两边各跑各的**，最后只在 prompt 层用文本拼接做"双区融合"。

后果：用户的会话个性化只影响 LLM 答题阶段的提示，**完全无法影响检索阶段的召回内容本身**。即使用户连续聊了 5 轮 Einstein，新一轮问 "his brain" 时，主图 PPR 看到的种子还是只有 "brain"——上下文塌缩。

同时我们注意到 HippoRAG 的 `run_ppr` (HippoRAG.py:1572) 实际上已经支持 reset 向量自定义，**注入额外种子是工程上 10 行代码的事**——没有人做只是因为没人把 entity-linking 这一段补上。

这就是 **DuetPPR**：把 `links_to_main` 真的实现出来，并在检索阶段做一次干净的消融实验，把 cross-graph injection 的边际增益量化。

---

## 2. 方法（核心创新点）

### 2.1 主图（Main Graph）

经典 HippoRAG-style 异构无向加权图：

| 节点类型 | 含义 |
|---|---|
| `chunk`  | 语料切块（带 dense embedding） |
| `entity` | OpenIE 抽取的实体（带 dense embedding） |

| 边关系 | 说明 |
|---|---|
| `mentions`   | chunk → entity（出现关系） |
| `relates_to` | entity ↔ entity（来自三元组） |
| `synonymy`   | entity ↔ entity（KNN，cosine ≥ 阈值） |

实现：[`src/duetppr/main_graph.py`](src/duetppr/main_graph.py)。

### 2.2 小图（Small Graph）

每个 session 一张，沿用 DuetRAG 的 schema 但**把 `links_to_main` 真正用起来**：

| 节点类型 | 含义 |
|---|---|
| `entity`   | session 出现过的实体（带 embedding） |
| `question` | 用户问过的问题 |
| `claim`    | 系统回答的第一句（结论） |

| 边关系 | 说明 |
|---|---|
| `asked_about`      | question → entity |
| `confirmed_by`     | claim → entity |
| `co_occurred_with` | entity ↔ entity（同一轮共现） |
| `followed_by`      | question_t → question_{t+1} |
| **`links_to_main`** | **小图 entity → 主图 entity（本仓库的核心新增）** |

实现：[`src/duetppr/small_graph.py`](src/duetppr/small_graph.py)。

### 2.3 EntityLinker（核心新增模块）

对每个小图实体，从主图实体中找最佳匹配，融合三路信号：

$$\text{score}(s, m) = w_{\text{cos}} \cdot \cos(\mathbf{e}_s, \mathbf{e}_m) + w_{\text{str}} \cdot \text{StringRatio}(s, m) + w_{\text{acr}} \cdot \text{Acronym}(s, m)$$

接受规则（命中任意一条即可）：
- `cos ≥ thr_cos`（默认 0.78）
- `string_ratio ≥ thr_str`（默认 0.85，处理拼写变体）
- `acronym match == 1.0`（处理缩写：MIT ↔ Massachusetts Institute of Technology, IAS ↔ Institute for Advanced Study）

acronym 匹配支持**忽略 function words** ("of"/"the"/"and"/"for"/"in"…)，所以 "MIT" 能匹配 "Massachusetts Institute of Technology"（如果没忽略 "of" 会算成 "MIOT"，这是一个常见 bug，本仓库已经写测试覆盖，见 `tests/test_smoke.py::test_acronym_and_str_helpers`）。

实现：[`src/duetppr/linker.py`](src/duetppr/linker.py)。

### 2.4 联合 PPR（核心公式）

主图 PPR 的种子向量同时来自两路：

$$\text{seed}(e) = (1-\alpha) \cdot \text{query\_seed}(e) + \alpha \cdot \text{smallgraph\_lift}(e)$$

其中：
- `query_seed`：当前问题 NER 出的实体投影到主图（exact name match → embedding-NN backoff）。
- `smallgraph_lift`：所有"已链接"的小图实体按 $\text{degree}^\beta \times \text{hit\_count}$ 加权后**通过 `links_to_main` 映射回主图实体键**，最后 L1 归一化。
- `α`：核心消融参数。`α=0` ⇒ 退化为 vanilla 单图 PPR（HippoRAG baseline）。`α>0` ⇒ 小图开始影响检索。

主图 PPR 的接口长这样：

```python
main.personalized_pagerank(
    seed_weights=query_seed,
    extra_seed_weights=smallgraph_lift,   # ← 这是新加的 5 行
    cross_alpha=0.3,                      # ← α
    damping=0.5,
)
```

实现：[`src/duetppr/main_graph.py: MainGraph.personalized_pagerank`](src/duetppr/main_graph.py)、[`src/duetppr/joint_ppr.py`](src/duetppr/joint_ppr.py)。

### 2.5 完整一轮对话流程

```
new question q_t
   ├─► 1) NER(q_t)  → query entities
   ├─► 2) project query entities to main graph (exact + emb-NN)
   ├─► 3) EntityLinker.link_all(small, main)         ← 链接小图所有 entity
   ├─► 4) joint_personalized_pagerank(α)             ← 联合种子 PPR
   ├─► 5) top-K chunks → answer (with USER CONTEXT block)
   ├─► 6) ingest (q, claim, entities) into small graph
   └─► 7) re-link any new entities                    ← 增量 link
```

实现：[`src/duetppr/session_rag.py: DuetPPR.turn`](src/duetppr/session_rag.py)。

---

## 3. 项目结构

```
DuetPPR/
├── src/duetppr/
│   ├── __init__.py
│   ├── config.py            # 所有超参（DuetPPRConfig）
│   ├── llm.py               # OpenAI-compatible LLM + 离线 NER stub
│   ├── embeddings.py        # ST + 离线哈希向量
│   ├── chunker.py           # 句子打包切块
│   ├── main_graph.py        # 主图构建 + 带 extra_seed_weights 的 PPR  ★
│   ├── small_graph.py       # 小图（含 links_to_main 实际写入）        ★
│   ├── linker.py            # EntityLinker：cos+str+acronym 融合       ★
│   ├── joint_ppr.py         # joint_personalized_pagerank 便利函数    ★
│   ├── session_rag.py       # DuetPPR 顶层 orchestrator
│   └── evaluation.py        # EM / token-F1 / Recall@k
├── scripts/
│   ├── run_index.py         # 单独建主图
│   ├── run_sessions.py      # 多 session 评测 + α 消融                 ★
│   └── demo.py              # 离线 smoke demo
├── data/sample/
│   ├── corpus.json          # 6 篇带 follow-up 关联的科学家小传
│   └── sessions.json        # 2 个多轮 session（每轮带 supporting_doc_ids）
├── tests/test_smoke.py      # 离线 pytest（4 例全过）
├── requirements.txt
├── setup.py
└── README.md
```

★ = 创新模块。

---

## 4. 安装

```bash
git clone https://github.com/TreeEast1/DuetPPR.git
cd DuetPPR
pip install -r requirements.txt
# 或 pip install -e .[full]
```

依赖：`numpy`, `python-igraph`, `sentence-transformers`, `openai`。
**离线模式**：未设置 `OPENAI_API_KEY` 时自动降级到启发式 stub（NER 用 Capitalised-Word 启发式，问答 echo），方便走通流程；要拿真实数字必须配真 LLM。

---

## 5. 使用

### 5.1 离线 smoke demo（无需 API key）

```bash
python scripts/demo.py
```

输出会展示**每一轮对话后小图 entity 数、链接数、链接细节（cos/str/acronym 三路分数）**，帮助你直观理解 EntityLinker 的决策。

### 5.2 真实 LLM 跑评测 + α 消融（论文核心实验）

```bash
export OPENAI_API_KEY=sk-xxx
python scripts/run_sessions.py \
    --corpus   data/sample/corpus.json \
    --sessions data/sample/sessions.json \
    --llm_model gpt-4o-mini \
    --alpha_sweep 0.0,0.2,0.3,0.5,0.7 \
    --top_k_chunks 5
```

输出 `outputs/duetppr/eval.json`，每个 α 值都有两组数：
- `all`：所有轮次平均（含第一轮 cold-start，小图为空）
- `followups`：**仅第 2 轮起**的平均（小图非空，cross-graph 信号最有价值的子集）

**论文里要看的就是 `followups` 这一栏在 α 由 0 → 0.3 时的相对增量**。`α=0` 是 HippoRAG-style 单图 PPR baseline；`α=0.3` 是本工作的推荐配置。

### 5.3 重用主图、只跑 session 评测

```bash
python scripts/run_index.py --corpus data/sample/corpus.json --main_storage_dir outputs/main1
python scripts/run_sessions.py \
    --corpus data/sample/corpus.json \
    --sessions data/sample/sessions.json \
    --main_storage_dir outputs/main1 \
    --reuse_index --alpha_sweep 0.0,0.3
```

---

## 6. 测试

```bash
pytest -q tests
# 4 passed in <1 min
# 含：acronym 测试、主图建图、linker 端到端、完整 session 循环
```

---

## 7. 论文方向（用本仓库可以直接做的实验）

代码已经全部支持，无需改动核心：

1. **α 消融**（核心）：α ∈ {0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0}；`run_sessions.py --alpha_sweep` 一键跑。
2. **Linker 通道消融**：分别去掉 `cos` / `str` / `acronym` 三路（改 `EntityLinker` 的权重），看哪一路对 follow-up 任务最关键。
3. **Linker 阈值敏感性**：`link_cosine_threshold ∈ {0.7, 0.78, 0.85, 0.9}` × `link_fuzzy_threshold ∈ {0.8, 0.85, 0.9}`。
4. **跨数据集**：在 HotpotQA / MuSiQue 上把多跳问题拆成 3-轮"问 → 追问 → 总结"，看 cross-graph injection 的相对增益。
5. **session 长度尺度律**：人工拼出长度 N=2/4/8/16 的 session，看 α 的最优值是否随 N 漂移。
6. **失败模式分析**：当 α 太大时小图把检索拉偏（hallucinated personalisation），用 EM↓+Recall↑ 同时发生作为污染信号，量化"安全 α 区间"。
7. **可视化**：`SmallGraph` 是标准 igraph，可以直接画出来；论文里画一张 session 演化图非常加分。

---

## 8. 与已有方法的关系

| 方法 | 主图 PPR 是否接受 session 注入种子 | 是否有显式 cross-graph linker | 个性化作用阶段 |
|---|---|---|---|
| HippoRAG | ❌ | ❌ | 无 |
| GraphRAG | ❌ | ❌ | 无 |
| LightRAG | ❌（mode 切换） | ❌ | 无 |
| DuetRAG  | ❌（小图独立检索后 prompt 拼接） | ❌（`links_to_main` 预留未用） | **prompt 阶段**（仅措辞） |
| **DuetPPR** | ✅（`extra_seed_weights`） | ✅（cos+str+acronym 融合） | **检索阶段**（直接影响召回） |

---

## 9. 已知限制

- 当前 EntityLinker 是 batch 全量扫；entity 数 > 10⁵ 时需要 ANN（FAISS / HNSW）改造。
- `links_to_main` 是单向 best-match；多对一场景（"Pierre"/"Pierre Curie" 都该指向同一主图实体）由 entity merge 隐式处理，没有显式管理。
- `derive_cross_graph_seeds` 用 `degree^β × hit_count`，没有时间衰减——长会话累计久了会过度强化老话题。后续可加 `exp(-λΔt)`（这是另一个可发的小工作）。
- 离线 stub 的 NER 基于大写词正则，对中文/小写专有名词会很差；真实评测必须用真 LLM。

---

## 10. 引用

```bibtex
@misc{duetppr2026,
  title  = {DuetPPR: Cross-Graph Entity Linking and Joint Personalized PageRank for Session-Personalized RAG},
  author = {TreeEast1},
  year   = {2026},
  url    = {https://github.com/TreeEast1/DuetPPR}
}
```

## 许可

MIT License.

# Agent 自动优化闭环：把纪律编码进流程

> 两周半里花了很多时间把「一次性能优化」拆成可自动推进的状态机：谁在什么阶段产出什么、什么门禁过了才能往下走、失败怎么回滚、经验怎么写回。下面是一套通用的设计总结（已脱敏）。

## 1. 为什么需要状态机，而不是「让 Agent 自由发挥」

- LLM Agent 擅长写脚本、跑命令、整理报告，但容易：
  - 把单次结果当结论；
  - 跳过环境校验；
  - 把长任务丢后台就回复完成；
  - 为了完成任务「灵活」调整口径；
  - 在受挫时换一个错误的方向（而不是回滚/重测）。
- 解法不是不信任 Agent，而是：**把关键纪律做成工具和门禁（确定性代码），Agent 只负责在契约内产出**。

## 2. 闭环总图

```text
S0 环境冻结 ──G0──▶ S1 基线冻结 ──G1──▶ S2 采集 trace ──▶ S3 诊断 ──G2──▶ S4 优化 ──G3──▶ S5 验收 ──G4──▶ S6 复测回流
   ▲                     ▲                                        │                    │
   │                     └────────── 失败：重测/修测量 ────────────┘                    │
   └────────────────────────── 经验写回（知识卡/负结果/决策日志）◀─────────────────────┘
```

| Stage | 目标 | 主要产出 |
|---|---|---|
| S0 环境冻结 | 确定跑的是哪份代码、哪张卡、哪个镜像 | `env.json`（commit/status/sha256/镜像/依赖/卡状态） |
| S1 基线冻结 | no-prof 基线 ≥3 次 + A/A 噪声 | `baseline.json`、`noise.json` |
| S2 采集 trace | 多 rank × 三阶段（startup/steady/final） | trace 文件、阶段 CSV、case/meta |
| S3 诊断 | 把 trace 变成有证据的 finding 排序 | `evidence.json`、`findings.json`、report |
| S4 优化 | 按路由：自研改写 / 外部提单 / 框架实验 / stop | `patch.diff`、`snapshot.json`、ticket |
| S5 验收 | ABBA + 正确性 + 强负样本 → verdict | `compare.md`、`verdict.json` |
| S6 复测回流 | 优化后矩阵、前后 diff、新 trace 回流、经验写回 | `opt_diff_report.md`、`next_findings.json` |

## 3. 两个核心设计：路由 + 门禁

### 3.1 Finding 路由（确定性）

每条 finding 必须带固定字段：

```json
{
  "finding_id": "...",
  "primary_cause": "operator | framework | communication | redundant | ...",
  "owner": "self | external-op | external-kernel | unknown",
  "action_mode": "rewrite | ticket | experiment | stop",
  "next_skill": "...",
  "evidence": {"path": "...", "window": "...", "kernel": "...", "denominator": "...", "peak_source": "..."},
  "handoff": {"reason": "...", "required_inputs": [...], "acceptance": [...]}
}
```

由 `route.py` / 规则表确定地映射到 skill/owner，不允许 Agent 自创流程：

- 自研算子/框架问题 → 候选改写；
- 外部库（FA/BLAS/通信库）→ 只提单，不硬改；
- 已到峰值（GEMM MFU ≥90%）→ stop/no-action；
- 通信 MBU 高 → 先看流拓扑能否 overlap，否则不动；
- 信息不足 → 补证据，不猜。

### 3.2 门禁（G0–G4）

详细判据见 `../02-性能分析/05-实验设计与验收门禁.md`。自动化里最关键的点：

- **前置门不通过，禁止给 kept**：两侧 policy/env hash 不一致、缺证据、负样本没拦住 → 最多 inconclusive 或 reverted。
- **状态推进按 outcome**：`kept` → 推进并记录当前最好快照；`reverted` → 回滚并写负结果；`inconclusive` → 原地重测；`blocked` → 冻结。
- **产物契约校验**：JSON schema 校验通过才算回填；报告/verdict 不靠自然语言自述。

## 4. 知识层：经验卡 + 负结果 + 决策日志

### 4.1 经验卡（advisory，不是验收）

- 一卡一文件、flat frontmatter、id = 文件名 = 地址，便于检索与引用。
- 必填字段建议：`op`、`bottleneck`、`technique`、`verdict`（WIN/CONDITIONAL/ANTI）、`confidence`、`verified_on`（local/upstream-only）、`evidence`、`hook`（一句话可执行规则）、`supersedes`（覆盖关系）。
- 召回按三视角：方法/引擎/资源；检索结果只用于「先试哪个候选」，**不能代替门禁**。
- 上游知识（别人的经验）标 `upstream-only`，confidence 设上限；本机验证后才升级。

### 4.2 负结果库（append-only）

- 每次失败记录：配置、现象、证据、根因、结论、日期。
- 好处：避免反复试同一方向（加 chunk、减 PP、融合开关、微批、异步、EPLB 等）；也是复盘最有价值的材料。
- 阈值/规则变更要跑 golden 回归。

### 4.3 决策日志

- 每轮追加：试了什么、为什么、结果、下一步；机读 JSONL 便于自动汇总。

## 5. Agent 分工与契约

典型角色（可按需要增减）：

| 角色 | 职责 | 产物 |
|---|---|---|
| bench-runner | 起服务、基线、压测、抓 trace、telemetry | 基准/ trace / run_context |
| analyzer | 统计、分类、Top 算子、关键路径、finding | raw stats / manifest / report |
| optimizer | 选候选、读知识卡、写补丁、跑小规模门禁 | candidate spec / patch / gate report |
| gatekeeper | 校验证据、比对 ABBA、负样本、输出三态 verdict | verdict.json |
| rag-manager | 从 kept 结果生成/更新经验卡、维护索引 | advice / new cards |

**契约要点**：
- 每个角色读什么文件、写什么 JSON，schema 固定；
- 任何「完成」都必须以产物落盘 + 校验通过为准，而不是聊天里说完成；
- 长任务必须同步等待；工作流侧检查进程/产物，防止后台丢弃。

## 6. 自动化踩坑集

| 坑 | 解法 |
|---|---|
| 长任务被放后台，agent 提前退出，流程空跑 | 在 prompt 与 workflow 两侧约束：同步等待；检查产物存在/非空/契约通过；必要时检查后台进程 |
| 共享集群空闲判定误报 | 多信号：worker=0 + busy 进程=0 + 最大可见显存 < 阈值，且**连续 N 秒**才判空闲 |
| 换节点追空闲导致工作区漂移 | 固定节点跑完整轮；换节点必须搬运并校验工作区（含未提交文件/补丁） |
| 临时补丁被当成环境配置 | 任何性能相关补丁/守卫必须 commit 或写进快照；验收前做 parity 校验 |
| 门禁空壳（参数没真比对） | 对门禁本身做 smoke test：构造「应通过/应拒绝」样例，确认输出三态符合预期 |
| 负样本太弱 | 注入会改变输出分布的错误 + 多组随机输入；验证门禁确实拦住 |
| 超时/占卡 | 截止时间兜底脚本；到点释放自己的容器/进程；不碰别人资源 |
| 只留对话不留档 | 每阶段写文件、每轮写日志、结束写交接单 |

## 7. 自动化的价值与边界

- **价值**：把重复采集、统计、报告、校验自动化；一轮迭代从数小时缩短到可无人值守；能复现人已知的结论，并定位新的回归点。
- **边界**：
  - Agent 的「分析」仍可能选错候选（例如只看到一个高占比但不在关键路径）；
  - 方向选择、口径定义、资源协调、异常归因仍需人；
  - 自动化只能放大纪律：门禁假、负样本弱、环境漂移存在时，自动化只会更快地量产错误结论。

## 8. 自测

- [ ] 能画出 S0–S6 的状态机，并说出每个门禁卡什么。
- [ ] 能解释为什么经验卡是 advisory、kept 只能由门禁产出。
- [ ] 能说出至少 4 个自动化踩坑及其防护。
- [ ] 能设计一个「门禁自检」用例，证明门禁不是空壳。

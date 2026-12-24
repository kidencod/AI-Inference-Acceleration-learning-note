# 稀疏注意力与 MoE：长上下文模型的两大热点

> 本文总结自对一个「长上下文 + 稀疏注意力 + MoE + MTP」目标模型的源码与 trace 分析，已隐去模型名与具体配置数字。

## 1. 长上下文注意力为什么贵

- 标准全量 Attention 的 KV Cache 显存和读取随序列长度 S 线性增长：
  `Bytes_kv ∝ B · S · n_kv_heads · head_dim · dtype · layers`。
- Prefill 时 Attention 的 FLOPs 随 `S²` 增长（对每个 query 看全部历史）；长上下文下会成为主要成本之一。
- 稀疏注意力（如 sliding window + 稀疏选页/选区域 + 摘要缓存）用「只读一部分历史」换成本：
  - 一部分层做滑动窗口（局部）；
  - 一部分层做稀疏全局注意力：用轻量 **indexer** 给历史区域打分 → 选 top-k → gather 相关 KV → 调 FlashAttention。

## 2. 稀疏注意力 prefill 的典型数据流

```text
hidden_states
  → 融合投影 GEMM（Q/K/V + indexer 的 q/k/z + gate，输出拼在一起）
  → Q/K 做 norm + 部分 RoPE（可融合）；V 拷贝；K/V 写入 paged KV cache
  → [可选] 摘要缓存更新（压缩历史为 region 级表示，FP8 存储）
  → indexer：对每个 query token 给历史 region 打分（weights × logits）
  → top-k 选择（每个 query 选 k 个 region + 当前 region）
  → 元数据准备：把选中的 region 转成 FlashAttention 能用的 paged 元数据
  → gather / pack KV（连续化、FP8 量化）
  → 稀疏 FlashAttention（因果，按请求/按 query 分组）
  → head-wise gate × sigmoid → 输出投影
```

**性能分析要点**：

| 环节 | 可能成为热点 | 归属类 |
|---|---|---|
| 融合投影 / GEMM | 已到峰值则 no-action | A |
| QK-norm + RoPE + cache 写入 | 小 kernel 链、访存受限、中间张量 | A/B |
| 摘要缓存更新 | 每层固定开销、量化/gather | D/E |
| indexer 打分 | logits kernel、稀疏/访存受限、随 S 增长 | E/A |
| top-k 选择 | 排序/分桶/元数据小 kernel | D/E |
| **元数据准备（paged FA prep）** | **单 CTA 串行、按 batch 线性、热点** | **D** |
| gather/pack KV | 读写放大、FP8 量化融合 | E |
| 稀疏 FA 主体 | tile 形状、split-KV、occupancy、head_dim 适配 | A/E |
| 输出 gate + o_proj | 融合/小算子 | B |

> 一个典型教训：**最热的未必是 FLOPs 最多的 kernel**。某轮 trace 的 Top1 是一个「只为 FA 准备 paged 元数据」的 kernel——单 CTA 串行处理成千上万行，耗时超过主计算；它属于 D 类（metadata/准备），不是传统意义上的算子数学优化。

## 3. 稀疏注意力的重要不变量

- **因果性**：当前与未来 token 的 mask 不能错。
- **逻辑序 / 行序**：prefill 的 tile/region 顺序与 decode 的 token-major 顺序不同；gather/scatter/直写 buffer 时必须保持契约。
- **tie 规则**：top-k 分数相同如何打破平局要稳定（否则输出不确定）；优化时不能悄悄改变 tie 语义。
- **region / page 对齐**：选择、gather、page table、有效 token 前缀和必须一致；padding/无效行要正确处理。
- **数值等价**：融合 norm/RoPE/量化时注意舍入顺序与 ULP；位级一致是最强验收。
- **shape 门控与 fallback**：不同 head_dim、rotary pairs、dtype、token 数可能有不同快路径；不满足条件必须回退整条链，而不是半路混用。

## 4. MoE 的性能画像

### Prefill 侧

- 路由：`router_logits = gate(h)`（常见 FP32），选 top-k 专家，计算各专家的 token 分配。
- 执行：共享专家（普通 MLP）+ 路由专家（grouped GEMM：gate_up → 激活/量化 → down → combine）。
- 通信：EP 下需要 dispatch/combine（AllToAll）；TP 下输出可能需要 all-reduce。
- 关键性能点：
  - **grouped GEMM 的 MFU**：token 分布不均、M 小、padding 行会拉低效率；
  - **路由分布敏感**：uniform 路由和 hot（少数专家拥塞）下同一融合策略可能一个变快一个变慢；
  - **激活融合**：SwiGLU/SwiGLUSTEP + 量化融合，减少中间张量与 launch；
  - **重复归约**：确认 dispatch/combine 已做归约的部分不要重复 all-reduce；
  - **负载均衡（EPLB）**：可减少最重 rank 的长尾，但 prefill 场景可能不可用或收益不稳定；要实测。

### Decode 侧

- 每个专家分到的 token 很少 → **碎 GEMM + 调度/launch 开销 + 通信延迟**。
- 瓶颈可能是：专家负载不均、EP dispatch/combine 延迟、kernel launch、host 侧路由准备。
- 优化思路：融合路由/激活/量化、减少 host 同步与每层重建的 metadata、批量/异步安装映射、CUDA Graph（注意动态形状与 workspace 生命周期）。

## 5. MoE 相关优化经验

1. **GEMM epilogue 融合对路由分布敏感**：GEMM 后紧跟 combine/reduce 时可以考虑融合（减少中间写回），但必须先在均匀/热点/全零/padding 等多种路由分布下 A/B；hot 路由可能退化。
2. **只融单消费者中间张量**：如果中间结果有多个消费者，融合会迫使复制或物化，得不偿失。
3. **加法顺序/舍入**：`(routed + shared) + residual` 的浮点顺序不能随意改；若改 dtype（如 bf16 归约）必须默认关闭并通过精度验收。
4. **路由 bias / top-k 稳定性**：top-k 的 tie 规则、dtype、输出顺序会影响可复现性；不要为了省一个 cast 改变语义。
5. **小算子链**：router top-k、permute、padding、align block size 等元数据小 kernel 常是 D 类热点——合并成更少的 kernel 或缓存/复用。
6. **不要跨类加总收益**：单算子 microbench、逐层 trace 估算、端到端 step 是不同口径。

## 6. 自测清单

- [ ] 能画出稀疏 attention prefill 从 hidden 到输出的完整数据流，并标出哪些步骤是 D/E 类。
- [ ] 知道为什么「metadata 准备」可能成为 Top1 热点，以及如何优化（并行化/按 batch 选路径/回退）。
- [ ] 能说出 MoE prefill 与 decode 的瓶颈差异。
- [ ] 能列出融合 MoE epilogue 前必须检查的 4 件事（消费者、路由分布、舍入、fallback）。
- [ ] 知道 top-k/tie/行序/因果 mask 这些不变量，优化时不能破坏。

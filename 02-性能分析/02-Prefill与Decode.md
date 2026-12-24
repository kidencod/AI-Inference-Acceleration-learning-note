# Prefill 与 Decode：两个物理问题

## 1. 一张表看懂差异

| 维度 | Prefill | Decode |
|---|---|---|
| 每步输入 M（行数） | 一大段 prompt（几千~几十万 token） | 每条序列 1 个 token（M = batch，或投机解码时 ×(1+k)） |
| 计算形态 | 大 GEMM（compute-bound） | GEMV / 瘦 GEMM（memory-bound） |
| 算术强度 AI | 高 | 极低 |
| 典型 MFU | 可到 30%–100% | 常 < 5%，**低是正常的** |
| 典型 MBU | 中等 | 接近满带宽才有意义 |
| 主要瓶颈 | 算力 / 通信 / 流水线气泡 / 长尾算子 | 权重读取带宽、KV 读取带宽、launch、集合通信延迟 |
| 关键指标 | TTFT、prefill TPS | TPOT / ITL、decode 吞吐、round_ms（投机） |
| 优化武器库 | tile 选择、MoE grouped GEMM、通信 overlap、PD 分离 | 大 batch、融合 kernel、权重量化、KV 布局、CUDA Graph、投机解码 |

**核心**：不是「哪个阶段更该优化」，而是**瓶颈类型不同 → 武器库不同**。用 Prefill 的直觉去优化 Decode（死磕 MFU、盲目加 chunk）通常南辕北辙。

## 2. 为什么 Decode 是 memory-bound：算术强度推导

硬件脊点：

```text
ridge = peakFLOPS / peakBW
例：bf16 ≈ 186 TF/s，HBM ≈ 1290 GB/s → ridge ≈ 144 FLOP/Byte
    fp8  ≈ 358 TF/s，HBM ≈ 1290 GB/s → ridge ≈ 278 FLOP/Byte
```

线性层（权重常驻，M = batch）：

```text
FLOPs = 2·M·N·K
Bytes ≈ K·N（权重，忽略激活与输出）
AI ≈ 2·M
```

- batch=1 → AI≈2，和 fp8 脊点 278 差 ~140 倍 → 重度 memory-bound。
- batch=128 → AI≈256，才接近 fp8 脊点。
- **batch 的作用是把一次权重读取摊到更多 token 上**；投机解码是在一次权重读取里产出多个 token。

> 结论：Decode 的 MFU 低不是「没优化好」，而是数学上就不该高。看 Decode 先看 MBU、batch、KV 字节和 launch 开销。

## 3. Decode 每 token 的三笔账

1. **权重读取账**（固定成本，与 batch 无关）：本 rank 所有层权重从 HBM 读一遍。
   `Bytes_weights ≈ 本 rank 权重大小` → batch 越大，每 token 分摊越少。
2. **KV Cache 读取账**（随上下文增长）：
   `Bytes_kv ≈ B · S · n_kv_heads · head_dim · 2(K,V) · dtype_bytes · n_layers`
   全量 attention 随 S 线性增长；稀疏 attention 按选中的 top-k 区域算。
3. **通信账**：TP 每层 all-reduce、PP send/recv、EP all-to-all。
   Decode 消息很小（B·d·bytes），所以是**延迟主导**，不是带宽主导。

单请求时延下限（忽略 KV 与通信）：

```text
T_min ≈ Bytes_weights(本 rank) / peakBW
```

例如本 stage fp8 权重 100 GB：`100e9 / 1.29e12 ≈ 78 ms/token`。所以真实系统必须靠**大 batch** 把权重成本摊薄，并用**投机解码/MTP**减少每轮权重读取次数。

## 4. Decode 的优化杠杆

| 杠杆 | 原理 | 注意 |
|---|---|---|
| 增大 batch | 摊薄权重读取 | 吞吐↑但 TPOT 可能变差、KV 压力大；看 SLO |
| 权重量化（fp8/int8/int4） | 直接减少权重字节 | 要看精度敏感度与 kernel 支持 |
| 融合 kernel | 减少 launch 与中间张量 | 小张量上融合主要省 launch；注意舍入/数值等价 |
| KV 布局 / 量化 / 稀疏 | 减少 KV 读取 | 长上下文尤其关键；注意容量与精度 |
| CUDA Graph | 把 host launch 隐藏进 replay | 形状静态、buffer 地址稳定；eager 边界要处理好 |
| 投机解码（MTP/draft） | 一次权重读取验证多个 token | 收益取决于接受率与 draft 成本；用 `round_ms`/`accept_len` 评估，而非裸 TPOT |
| 减少通信次数/延迟 | 小消息是延迟主导 | 合并、异步、overlap；换更大带宽未必有用 |

## 5. 指标与评估

- **TTFT** 由 prefill 主导；**TPOT/ITL** 由 decode 主导；**吞吐**是系统级；**P99** 看长尾。
- 一个优化可能「提吞吐但恶化 TPOT」——做 A/B 一定要说清优化的是哪个指标，三者分开看。
- 投机解码：接受长度本身有自然波动；应在**相同接受长度**下比较 `ms/round`，或用 `round_ms`、`accept_len`、`verify_calls` 等指标；用 A/A 标定接受长度漂移阈值。
- 纯 decode 吞吐估算（示意）：`tok/s ≈ mean_running_bs × accept_len / mean_step_gpu_ms × 1000`（只统计稳态 decode 步）。

## 6. Decode 常见坑

- 用 Prefill 的 cudagraph 口径看 Decode：Prefill profiling 常要关 cudagraph 看逐算子，但 Decode 测真实时延要保留 cudagraph。
- 忽略 padding 行、无效行、空专家对 grouped GEMM 的影响。
- 用随机张量冒充真实 decode 激活：应从真实稳态种子批次录制（≥3 层、长短/不同 batch 锚点），再离线切片。
- 忽略小 shape：小 batch 下 Triton 启动 floor 可能高于库核；不同 shape 有交叉点，要实测分流阈值。
- 忽略权重/KV 之外的 export/采样/CPU 后处理：decode 的热点可能在 host 侧（逐请求 Python 循环、`.item()`/`.cpu()` 同步、H2D 小拷贝）。

## 7. Chunked Prefill 与 Decode 饥饿

- 当 prefill 和 decode 共享调度预算（`max-num-batched-tokens`）时，长 prefill chunk 会占满每步 token 预算。
- 服务级观测：`running` 很低、`waiting` 很长、KV 使用率不高，但 TPOT 严重恶化——瓶颈不是并发上限也不是 KV，而是**每步调度预算**。
- 这是 PD 分离最直接的动机：让 prefill 与 decode 用独立资源池，避免互相饿死。
- 对比指标：混合负载下，decode 的 TPOT p50 从空载到满载可能恶化一个数量级；goodput 按 SLO 分层统计。

## 8. PD 分离（Prefill-Decode Disaggregation）

- 思路：prefill 节点只做 P，decode 节点只做 D；通过 KV 传输把 prompt 的 KV 交给 decode。
- 收益：P 端不再被 decode 抢预算；D 端可专门为大 batch/低延迟优化；两边并行策略可不同。
- 挑战：KV 传输带宽/延迟、容量账本（固定页 vs 尾部）、请求生命周期与失败回报、协议版本、前缀缓存复用、负载均衡/路由。
- 评估口径：TTFT、TPOT、goodput、KV 容量、传输开销；注意「先写容量账本再选方案」。

## 9. 一页自测

- [ ] 能解释为什么 Decode 的 MFU 低是正常的。
- [ ] 能手算一个线性层的 AI，并判断 compute/memory bound。
- [ ] 能写出 Decode 的三笔账（权重/KV/通信）。
- [ ] 能解释 `max-num-batched-tokens` 如何影响 step 数与 decode 饥饿。
- [ ] 能说出 `round_ms`/`accept_len` 为什么比裸 TPOT 更适合投机解码。
- [ ] 能解释 PD 分离解决什么问题、引入什么新问题。

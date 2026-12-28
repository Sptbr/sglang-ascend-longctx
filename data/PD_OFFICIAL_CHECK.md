# 官方 PD 配置核查

## 结论

上轮表格中标为“官方”的列使用了未改源码的 v1.0.0 和本机可运行的启动参数。建议改称 **本地干净基线**。SGLang 公布的 26 ms 使用不同工作负载及启动参数。即使按其负载补测，本机也没有复现 26 ms。

- [官方表格及启动脚本，第 12–209 行](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v3_2.mdx#L12-L209) 列出 32 卡 A3、1P1D、DeepSeek V3.2 W8A8。脚本中 P 和 D 各用两个节点、TP32。本机每节点 16 个逻辑 NPU，总共 64 个逻辑设备，P 和 D 各自是一套双机实例。之前说的“2P2D”指节点数。
- [官方低时延测试命令，第 211–227 行](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v3_2.mdx#L211-L227) 使用 random、seed 1、131072 输入、1024 输出、并发上限 8、8 个请求。官方摘要还列出 BS16 的 107 ms。该表没有为并发 1、512 输出的三档输入给出对照值。
- [v1.0.0 的参数校验](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/parallel_hook.py#L101-L109) 明确拒绝 DeepseekV32ForCausalLM 开启 Prefill CP 时使用 zigzag。我用本机模型和官方 P 参数执行了与入口相同的 resolve_once 校验，确认抛出 ValueError，见校验日志。该校验在启动服务前结束。无法从公开文档反推他们实测使用的镜像摘要或代码提交。

## 官方负载复测

| 项目 | 文档低时延 | 本机按该负载复测 |
|---|---:|---:|
| 运行镜像 | main-cann9.1.0-a3 日构建 | v1.0.0-cann9.1.0-a3 |
| 请求数与并发上限 | 8 / 8 | 8 / 8，全部成功 |
| 输入 / 输出 | 131072 / 1024 | 客户端报告合计 1048576 / 8192 |
| TPOT | 26 ms | 均值 36.08 ms，中位数 36.23 ms，P95 47.07 ms |
| TTFT | 未列出 | 均值 59.57 s |
| 输出吞吐 | 未列出 | 56.45 token/s |

均值比表格数值高 10.08 ms，约 38.8%。只进行了一轮官方负载复测。公开表格仅给出 TPOT 单值，未说明聚合方法和原始请求时序。客户端沿用官方文本传输方式，显式指定了本地模型和 ShareGPT 文件路径。文本经过重新分词可能偏离标称长度，输入数量采用客户端统计。并发上限不保证八条请求同时处于 Decode 状态，P 的最大运行请求数为 1。没有证据把差距归因于某一个开关。

实际压测命令 · 完整客户端日志 · 汇总指标

## 具体设置

| 设置 | 官方低时延脚本 | 本地干净基线 |
|---|---|---|
| 版本 | 官方文档使用 daily build | SGLang 168f85b3a1d85935da845cef2dd7fdd777329db1，v1.0.0 |
| P 内存比例 / 分块 | 0.73 / -1 | 0.84 / 65536 |
| P 上下文并行 | CP32，zigzag | CP32，interleave |
| P 其他 | TP32，max-prefill-tokens 68000，最大运行数 1，关闭 P 端两种图 | 相同 |
| D 并行 | TP32，EP32，attention DP8，DP LM head | 相同，attention TP4 |
| D 内存及图 | 0.79，分块 -1，最大运行数 32，Decode 图最大 BS4 | 相同 |
| NEXTN 步数 / top-k / 验证宽度 | P 1/1/2，D 3/1/4 | 相同，服务元数据将 NEXTN 表示为 EAGLE |
| 通信 | Ascend 传 KV，DeepEP 前端 normal、后端 low_latency，dense TP1 | 相同 |
| P 环境 | HCCL 缓冲 1200，normal 模式 INT8 通信，任务队列 2 | 相同 |
| D 环境 | HCCL 缓冲 400，dispatch 上限 8，overlap plan stream、scheduler skip all-gather 打开，任务队列 0 | 相同 |
| 权重与缓存 | modelslim，关闭 radix cache，Ascend attention | 相同，61 层，BF16 KV，页长 128 |
| 多流 | 未显式指定 SGLANG_NPU_USE_MULTI_STREAM，版本环境定义默认 False | 两端显式为 1，包含 Indexer 权重投影流 |
| 模型上下文上限 | 未显式指定 | 两端显式 163840 |
| 解析器 | deepseek-v3 和 deepseekv32 | 未传，测试原始 generate |
| 路由 | no-tokenizer，端口 6688 | no-tokenizer，本机环回端口 26688，其余监听和初始化端口也调整 |
| 系统参数 | performance、swappiness 0、numa_balancing 0、迁移成本 50000 | 检查时四机一致 |

两边均使用 CPU 亲和性、每设备 32 流和可扩展内存段。补测之外的消融用同一基线启动脚本及三档测量脚本，seed 42、传 token IDs、每档 1 次预热和 3 次正式生成、并发 1、输出 512。基线没有开跨层 Top‑K 复用、验证分片、额外 MLA 重叠、后缀提议、短草稿、动态窗口或 FuseEP。

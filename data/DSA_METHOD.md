# 四机 PD 的 DSA Indexer 实现与复现

## 两个新增开关

补丁基于 [SGLang v1.0.0](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1)，只需在两台 Decode 机器的独立源码树应用 pd_index.patch。二者默认均关闭。四机环境、P/D 参数和官方命令差异见[基线核查](PD_OFFICIAL_CHECK.md)。

- `PD_INDEX_SPLIT=1` 将 Target Verify 的查询按 attention TP 连续切分。每个 rank 处理自己的行，完整保存 Index-K，每个请求片段只保留一份页表。沿用原生 lightning indexer 与 sparse_mode 3，再由 attention TP all-gather 恢复全量索引。没有跨层复用 Top-K。对非整除、DCP、量化 Index-K、分散输入、非目标验证等不满足条件的情况回退。当前仅在本任务标准 NEXTN top-k 1、非量化 Index-K 的布局上验证。
- `PD_INDEX_OVERLAP=1` 从 Q 归一化完成处分出一条 NPU 流执行 MLA 的 Q 投影和转置批量矩阵乘。Neox 分支保留已有投影，只转移批量乘。原流执行 Indexer，保留内部权重流和分片时的集合通信，在 RoPE 前同步。不改 Prefill、草稿模型或稀疏注意力的输入约定。它提供并发执行的机会，未采集设备时间线来证明通信被隐藏了多少。
- 两者都只在 Decode 目标验证图使用。双机 Decode 的所有进程必须保持相同开关。首次实验尝试直接把 Python 长度列表复制到设备，在图捕获时报错。最终补丁使用设备端 arange、截断和减法，图重放每步从当前长度张量更新，保留完整的 Decode 图执行。

原仓库的分片把每个验证 token 展开成一条独立序列，每层都展开长度与页表。新实现只给当前 rank 触及的请求分段。若一个请求的验证窗口在全局行号的右端点为 E，本地分段右端点为 e，则本地 KV 可见长度等于该请求完整 KV 长度减去 E−e。因果掩码会继续缩短分段内较早的行。每次前向从第一层建立元数据，同一前向的后续层复用。完整验证集包括跨请求边界的情况。

## 其他方案

- 仓库原分片和 SkipTopK 使用[仓库补丁](https://github.com/Sptbr/sglang-ascend-longctx/blob/74314cec3119ac21dd9cde9703993577af466887/patches/sglang_v1.0.0_ascend_longctx.patch)。实测用的文件 SHA256 为 `316f5eb57d14e9393f203c0016e5705a0897b8996bbf96e34272c72d64ae88a9`。分片设置 `SGLANG_NPU_VERIFY_INDEXER_SHARD=1`。有损方案设置 `SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE=2` 和 `SGLANG_NPU_DECODE_SKIP_GUARD=4`。Decode 端第 5、7、…、55 层共 26 层沿用前层索引，前后边界和 Prefill 都保留原计算。仓库组使用同一仓库补丁，干净组无补丁。新分片与原分片不能叠加应用。
- 上轮的窗口补丁将 suffix、short、tier 开关放在 Decode 的 EAGLE worker。suffix 在三步配置可独立运行。short 只在七步、验证 8 个 token 的配置缩短草稿计算，tier 从七步开始在 3/7 步间做跨 DP 一致的选择。升到七步要求有后缀命中，关闭 suffix 时单开 tier 实测只有一次 8→4 的切换。不能把这个对照解释为频繁双向调节的收益。
- FuseEP 这一项是部署配置组合，包含 ascend_fuseep、mode 1、关闭 shared experts fusion、每 rank 最大 dispatch token 改为 32。其差异不能进一步归给单个通信算子。
- 完整方案同时使用上述窗口补丁和 FuseEP。只涉及仓库分片或 SkipTopK 的组不使用窗口补丁。P 始终保持原始源码。未测试不在前轮运行路径中的 DCP 或 Prefill 近似特性。

## 实验和复算

1. 在独立的 v1.0.0 目录执行 `git apply --check /path/to/pd_index.patch` 后 `git apply /path/to/pd_index.patch`。只有完整组合还需应用窗口补丁。仓库组使用另一份干净目录。所有组的具体开关见[逐项表格](DSA_TABLES.md)中对应的 launch.sh。
2. 按实际模型挂载、网口和端口调整脚本。两台 P 分别执行 `bash launch.sh prefill 0` 和 `bash launch.sh prefill 1`，两台 D 分别执行 `bash launch.sh decode 0` 和 `bash launch.sh decode 1`。两端就绪后，客户端节点执行 `bash launch.sh router`。仅在专用的空闲设备上使用。所有实验都在新启动的服务上跑，未在活跃进程中切换开关。
3. 性能测试执行 `bash bench.sh`。random 由 ShareGPT 提示按长度重复或截断，seed 42，传入精确 token IDs，输出强制 512，单并发，每档预热 1 条后测 3 条。两种预处理顺序分开对照。直接压测组启动后先跑 bench，其余组先跑题再跑 bench。干净基线还额外跑了官方负载和一次未计分的 40 token 答题预试。每个组保存了完整客户端日志和精简指标 JSON，精简时去除了庞大的服务配置和长字段。
4. 答题执行 `python3 qa.py 0 54 > answers.jsonl`，温度 0，最大输出 512，允许 EOS，最多同时提交 6 题。题目是固定种子的合成目录检索、三跳追踪、计数加减和多步乘加，不调用模型判分。4K 和 8K 各 24 题，48K、64K、128K 各 2 题。全部超过 Indexer 的 2048 阈值。每组核对请求 SHA256、问题、记录和标准答案。提取最后一个有效 boxed 整数，未达上限时允许末尾整数。没有明确答案按失败处理，另列双方都有答案的共同子集。原始文本见各组 JSONL。基线最早的正式运行保存在 dsax_base/repeat.jsonl，复跑保存在其 answers.jsonl。最初的 40 token 预试已排除。
5. 在结果目录运行 `python score_dsa.py`、`python render_dsa_tables.py` 和 `python test_pd_index.py`。后者直接取补丁中的布局函数逐行核验 626 种布局，共 88,544 行。重新生成补丁可用 `python build_pd_index.py /path/to/clean/sglang`。原始复现实验不需要重新生成补丁。
6. 固定输入验证分别执行 `VERIFY_WIDTH=4 torchrun --standalone --nproc-per-node=4 replay_index.py` 和 `VERIFY_WIDTH=8 torchrun --standalone --nproc-per-node=4 replay_index.py`。单机 TP4、BF16，页长 128，每请求 4 或 8 行，64 个查询头、头维 128、Top-K 2048。输入固定，不生成文本。每组 9 轮，轮换算子顺序，每轮图重放 120 次后同步，取最慢 rank 的每次耗时，再报 9 轮中位数。分片路径包含 Top-K all-gather。compact 的长度与页表在计时区外生成，模拟同一前向中后续层复用。expanded 在每层重建展开表。该测量不包含首层构造 compact 元数据、Q/K 投影、MLA、MoE、投机接受率或 P/D 传输。errors 两列分别为顺序不一致的索引位置数、与参考集合相比缺失的元素数。

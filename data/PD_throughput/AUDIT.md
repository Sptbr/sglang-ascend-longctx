# 基线与代码改动核查

## 1. 官方基线能否直接复现

[Ascend 最佳实践](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_v3_2.mdx#L12-L227) 标了 1P1D、32 张 A3 卡、W8A8 和 TPOT 26 ms。脚本里 P 与 D 各用两台机器。一张卡有两个逻辑设备，四机 64 个逻辑 NPU，P/D 各 TP32。此前的“2P2D”指 P 两台、D 两台，各组成一个实例。它不代表两套独立 P 或两套独立 D。

| 比较项 | 文档的低时延脚本 | 前轮按文档负载复测 | 本轮 1024 输出 |
|---|---|---|---|
| 输入和输出 | 131072 / 1024 | 相同的标称长度 | 49152、65536、131072 / 1024 |
| 客户端 | random、seed 1、8 条、并发上限 8、长度比例 1 | 同左，8/8 成功 | 并发 1 用 seed 42，3 条。并发 8、16、32 用 seed 1，条数等于并发上限 |
| 输入传递 | 脚本未传 tokenize-prompt | 同样传文本，显式指定本地数据集与模型目录 | 传精确 token IDs，核对客户端输入和输出总数 |
| 镜像与代码 | main-cann9.1.0-a3 日构建，实测 SHA 未列出 | v1.0.0-cann9.1.0-a3，SGLang 168f85b3a1 | 沿用本地版本 |
| Prefill | CP32 zigzag，静态比例 0.73，不分块 | CP32 interleave，0.84，65536 | 同本地 |
| Decode | TP32/EP32、attention DP8、0.79、最大运行数 32、图上限 4 | 同左 | 干净基线同左，完整方案另有下文改动 |
| NPU 多流 | 脚本未显式指定 | 两端均显式开 | 比较两端同时开与同时关 |
| 其他 | reasoning 和 tool-call 解析器、默认上下文长度 | 未启用这两个解析器，显式 163840，内网端口按机器调整 | 同本地 |

因此“同负载补测”仅表示上一轮复用了文档写出的 random 负载设置。发布方没有列出逐条 token、数据集散列、镜像摘要或请求到达时序。不能断言输入逐 token 相等，也没有复刻完全相同的部署。上轮复测命令和结果显示 8192 个输出 token、145.13 秒、56.45 输出 token/s、平均 TPOT 36.08 ms。文档 26 ms 只是一条公开延迟参考，不能充当吞吐分母。本轮 128K C8 也不与旧文本轮混算。

### zigzag 的时间线

1. [8 月 29 日的 NPU 文档提交](https://github.com/sgl-project/sglang/commit/51c18d9aa82e7446fe0c661411e26cef063f5a5f)把旧的 in-seq-split 启动选项改写成 zigzag。这个映射是有依据的。
2. [9 月 3 日的 CP 迁移提交](https://github.com/sgl-project/sglang/commit/ff1285cc28d6b3e0ad19c45e8b14a5966bc95c78)保留了 in-seq-split 对应 zigzag、round-robin-split 对应 interleave 的映射，并给 DeepseekV32ForCausalLM 增加 zigzag 拒绝检查。该提交之前的代码注释已注明 DSA 的 CP v2 路径仅支持 interleave。不能由提交日期推断旧配置此前在所有 NPU 构建上都可用。
3. v1.0.0 的[通用 CP 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/prefill_cp.mdx#L74-L116)、[模型校验](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/parallel_hook.py#L101-L109)和本机校验报错一致。V3.2 的 DSA 要用 interleave，Prefill DP1，CP=TP。平台最佳实践示例没有同步更新。本文依照版本代码执行，未绕过检查。

两种策略的 token 排列不同。[zigzag](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/cp/zigzag.py#L193-L230)对每条序列分连续块，成对分配前后块。[interleave](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/cp/interleave.py#L227-L241)按 rank 和 CP 步长取行。V3.2 需匹配它支持的 Indexer 与 KV 元数据路径。这里只能确认版本和模型支持矩阵，无法证明 zigzag 在硬件上不可实现。

### BS 的四种含义

- **客户端并发 C** 是同一时刻最多在途的请求数。官方 BS8 这一行使用 num-prompts 8 和 max-concurrency 8，每条输入都是约 128K。没有把一个 128K 拆成八个 16K 请求。另有 BS16 吞吐配置。没有找到官方为何挑 8 为延迟测试点的说明。
- **Prefill 批量** 由 P 调度器控制，本次最大运行数为 1。一条输入被分成两块也只算一条请求。请求还可能排队或正传 KV。
- **Decode 实际批量** 是 8 个 attention DP 副本各自处于 running 的请求数之和。TP4 内同一份请求只算一次。全局上限 32，[每个副本的调度上限为 4](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3718-L3730)，图捕获上限 4 也是每副本的数值。图可能补齐，不能直接拿图大小推断真实批量。
- **验证宽度** 4 或 8 表示对单个请求每轮验证的候选位置数。即使全局只有一条请求，也可能跑宽度 8 的验证。DP8、验证宽度 8 和客户端 C8 是不同参数。客户端 C32 可以全部完成，但它们可能分多轮进入 Decode。任意提高客户端排队上限无法定义模型的最大常驻 BS。

### P 的分块和显存

在同一组 P 节点单独做了两次启动核验，保留 interleave、CP32、原生多流打开和 163840 的上下文配置。0.73 两组仅核验启动容量，不将其视为正式压测。

| P 显存比例 | 分块上限 | 实测 max_total_num_tokens | 证据 |
|---|---:|---:|---|
| 0.73 | −1 | 59008 | 启动日志 |
| 0.73 | 65536 | 59008 | 启动日志 |
| 0.84 | 65536 | 141184 | 四机基线日志 |

在当前未做 P 侧 KV 分片的布局下，0.73 只够放下一条 48K 输入，无法放下单条 65536 或 131072。**修改静态预算有本机容量依据，恰好选 0.84 仍属经验值。** 分块可以减小临时工作区峰值，无法替代保存整条请求 KV 所需的容量。这个对照没有确定最小可用比例，也没有证明 65536 是速度最优分块。

[SGLang 启动期的内存解析](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/memory_hook.py#L48-L182)会在未显式指定时依据硬件、图和并行设置估算默认值。显式传参后，本次两个值在服务启动时确定。动态变化的是每步使用的 KV、排队长度、实际处理 token 数及最后一块长度。

| 参数 | 本机设置与作用 | 选择依据 |
|---|---|---|
| P mem-fraction-static | 0.84，主要预算为权重和 KV 池，需给激活、通信和其他工作区留空间 | 容量与工作区之间的环境取舍。提高可扩大 KV 池，也可能使峰值分配失败。0.84 为已跑通的点，未搜索最优值 |
| P chunked-prefill-size | 65536。精确 48K、64K、128K 分别对应 1、1、2 个名义块。-1 关闭分块 | 降低一次前向的激活峰值，保留完整上下文 KV。前期 0.84 不分块的 128K 客户端预热连接中断，分块后成功。仅有连接错误不能断定根因是 OOM |
| max-prefill-tokens | 68000，沿用部署示例 | 单轮调度参数，非模型最大上下文，不能据此判断 128K 是否可接收 |
| 动态分块 | 未启用，PP=1 | [该版本动态分块开关](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/schedule.py#L58-L85)面向流水并行。本次没有请求级自动重设显存比例 |

换机器、镜像、模型、CP 或图配置后，先读真实启动日志的 max_total_num_tokens，确认最长单请求可放下，再用最长请求压测峰值和 TTFT。在目标并发下检查失败、请求回退及吞吐，最后固定参数。P 与 D 分开选值。提高 P 并发还要单独验证 Prefill CP 和可用 KV。

## 2. 代码和参数逐项检查

本轮在两台 D 实例宿主机上各导出一份 exact.patch，SHA256 完全相同。用 git apply --reverse --check 检验两台正在使用的源码树，均通过。文件及验证记录显示修改了一份已有的 worker 文件，新增两个 Python 模块。与旧归档窗口补丁对比，pd_suffix.py 末尾多一行空白，补丁头的索引及行计数随之变化，逻辑一致。复测完成后用实机导出的补丁还原，重新检查工作树干净后再做基线反序复测。

本轮做基线与实验复核，未开发新优化。干净组的四台服务器均使用 SGLang v1.0.0 的 168f85b3a1d85935da845cef2dd7fdd777329db1。分组以实际执行的命令和补丁为准。

### 哪些是部署设置

| 项目 | 实际操作 | 原因和必要性 |
|---|---|---|
| 模型与拓扑 | 61 层 ModelSlim W8A8、Ascend 后端。P TP32、CP32，D TP32、EP32、attention DP8、DP LM head、dense TP1 | 沿用官方拓扑。D 每个 DP 副本由四个 attention TP rank 协作。并行度是本机配置，不代表所有机器的最优解 |
| P 兼容 | zigzag 改 interleave，CP32 | 同一版本、同模型开启 Prefill CP 的硬性兼容要求。没修改模型校验或跳过报错 |
| P 运行值 | 0.73 → 0.84、-1 → 65536 | 环境容量和历史试跑决定，数值属经验选择。没有修改 SGLang 自动调参代码 |
| D 和推测 | D 0.79、不分块、图最大 4。P NEXTN 1/1/2，D 3/1/4。顺序为步数、top-k、验证宽度 | 干净基线已经有 MTP 推测，服务元数据可能显示 EAGLE。不能把它称为完全关闭推测的基线 |
| 共同开关 | 禁用 radix、P 关闭图、D 保留图、DeepEP normal/low_latency、P 通信 INT8、HCCL 缓冲 1200/400、任务队列 2/0、D 调度 skip all-gather 和 overlap plan stream | 继承官方示例，保持组间不变。调度层 skip 与每层 Indexer 的 Top-K all-gather 不同 |
| 原生多流 | 两端 SGLANG_NPU_USE_MULTI_STREAM 显式 1 或 0 | 这次做受控切换。版本[环境定义](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/environ.py#L1301)默认 False。设置 STREAMS_PER_DEVICE=32 也不会强制这条路径启用。0 仍保留其他通信流与调度重叠 |
| 环境适配 | 指定网卡、地址、端口、权重、数据集、上下文 163840、路由器 no-tokenizer，未传解析器 | 本地连接及输入约定。原始 /generate 不测工具调用解析。显式上下文长度不能增大物理 KV 池 |
| FuseEP | D DeepEP → ascend_fuseep，mode 1，显式禁用共享专家融合，dispatch 上限由 8 提到 32 | 调用原生后端。较大的上限为较宽验证窗口和图批量留余量，[后端确实读取该上限](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/hardware_backend/npu/moe/fuseep.py#L29-L61)。没测出 32 是必要最小值。关于关闭共享专家融合，只确认这一组命令在本环境跑通，没有验证去掉该选项一定失败 |

原生多流影响 [V3.2 attention 的辅助流](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_v2.py#L3070-L3090)、[NextN](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_nextn.py#L111-L123) 和 [Indexer 权重投影与等待事件](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py#L364-L409)。它可能隐藏独立工作，也会增加同步、资源争用。两端同开同关的结果只能说明整套服务净变化，不能区分 P 与 D 的单独贡献。

### 上轮实际代码修改

以下行号指打包的补丁文件，可直接对照。新 Indexer 和仓库原分片基于同一份干净代码，属于互斥实验分支，不能把三个补丁盲目按顺序叠上。各实验只在两台 Decode 上修改工作树，P 维持原版。

| 文件和行号 | 实现或修补 | 原因、约束与经验项 |
|---|---|---|
| pd_index.patch 15–103，dsa_npu_indexer.py | 新逻辑。按 attention TP 切连续验证行，按相交请求切页表，局部 KV 长度扣掉未覆盖尾部，第一层建立元数据，后续层复用，Top-K all-gather 恢复全序 | 减少重复评分、页表展开与跨层构造。长度修正是因果正确性要求，汇总是后续完整注意力布局的要求。非整除、DCP、量化 Index-K 等不满足条件时走原路径 |
| 同一补丁 48–57 | 图捕获兼容修补。使用设备端 arange 和截断，替换第一版从主机列表直接创建张量的写法 | 第一版实际因 ACL 图捕获禁止主机复制失败。该修补保留图执行，不单独记性能收益 |
| 同一补丁 117–195，deepseek_v2_attention_mla_npu.py | 新逻辑。将 MLA 查询端独立计算提前到单独流，原流运行 Indexer，显式做依赖等待和内存生命周期管理 | 实验性并行。与基线多流独立。它没有改写集合通信算法，也没有设备时间线证明隐藏了多少通信 |
| 窗口补丁 1–92，eagle_worker_v2.py | 插入候选替换、短草稿以及动态窗口控制器。宽档七步只做三项 MTP 预测，尾部用候选占位，目标模型仍验证 | 减少串行草稿步数。七步、三步属试验值。位置补偿及空闲 rank 同步执行同样次数是实现正确性要求 |
| 同一补丁 93–160，pd_window.py | 新逻辑。跨 32 个 rank 汇总观测，统一切换验宽 4/8。原生自适应路径[明确拒绝不同步的 attention DP](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/adaptive_spec_params.py#L77-L81) | 保持 EP 集体操作顺序一致是必需的。32 和归一化除 4 依赖拓扑。每 8 个周期、至少 4 轮、3.25/3.3、37.5% 等阈值均为经验值，未证明最优。未删上游限制 |
| 同一补丁 161–末尾，pd_suffix.py | 新逻辑。只查当前请求的输入尾部和已提交输出，命中后校验起点 token，替换草稿候选 | 4096/256 的搜索长度与匹配阈值为经验值。只覆盖本地 batch 1、贪心等条件。random 重复文本可能放大收益 |
| 原仓库补丁 335–580、581–676 | 上游分支的跨层索引复用与验证分片。复用用 stride 2、guard 4，跳过索引计算的是第 5、7、…、55 层，仍执行 61 层模型 | 复用改变了每层候选集合，是有损近似。stride 和 guard 是经验设置。旧验证分片逐 token 展开页表，与新分片分别评测 |
| 同一仓库补丁 1–334、677–末尾和 Pyramid 分支 | 包含 DCP peer、重映射、LSE 压缩、wave prefill、按层削减 Top-K 等可选代码 | 此处 DCP1 且未打开对应功能，P 也未打该补丁。没有把这些未激活的能力列为收益 |

**高并发解释尤其要注意**，完整窗口补丁在本地 batch 大于 1 时会跳过后缀替换，窗口统计也只在本地单请求时累加。短草稿的执行决策仍由所有 rank 一致做出。客户端 C8 不一定触发这一限制，因为请求可能分散在 8 个副本。不能拿 C1 的候选命中率直接外推到 C32。

### 为什么固定输入回放和服务结果不同

- 固定输入只量一层的 Indexer 选择和必要的汇总。128K、宽度 4、本地 1 请求时，完整计算 230.38 μs，仓库展开 128.49 μs，新分片 102.11 μs。55.68% 是相对完整计算的算子降幅，针对之前已有的展开分片则为 20.53%。新分片计时模拟后续层复用，没把第一层建表算进每层。
- 即使直接按 61 层乘算子差值，也只是每轮验证约 7.82 ms 的局部账面差值。一次验证可以提交多个 token。真实系统还需前端、传 KV、MLA、MoE、MTP、调度和等待。生成路径不同还会改变验证轮数，不能把这个差值直接当成每个 token 或每条请求的节省。
- 宽度 8 的回放中有少量返回次序变化。合成样本的 Top-K 集合一致不代表全模型生成逐 token 相同。缺少实模逐层时间线和固定提交路径，当前只能确认端到端实测差异，无法判定各原因的占比。
- 单并发一条请求可近似写为 TTFT + (输出长度 − 1) × TPOT。128K、输出 512 时，完整窗口方案 TPOT 由 26.72 降到 12.29 ms，同时 TTFT 从 13.98 增至 15.26 秒，整条请求从 27.64 降至 21.54 秒。实测输出吞吐只从 18.50 升到 23.73 token/s。多并发时须用整段墙钟耗时，不能再把单请求耗时相加。

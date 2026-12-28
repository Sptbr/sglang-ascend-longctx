# 四机 PD 实验复现说明

## 本轮实现

参考 [SmartSpec](https://arxiv.org/abs/2406.14066) 根据接受情况调整推测长度的思路，以及 [SuffixDecoding](https://arxiv.org/abs/2411.04975) 使用历史后缀预测后续 token 的思路。这里用当前请求的有界匹配和双档阈值规则，没有实现论文中的完整收益模型、后缀树或树形验证。

SGLang v1.0.0 自带的 adaptive 路径会拒绝 attention DP，原因是各副本原先独立决策。见 [上游检查](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/speculative/adaptive_spec_params.py)。本实验复用上游的运行状态管理，在 Decode 侧加入开关和跨副本同步，未改动上游的通用检查。

- Prefill 维持原版。Decode 同时准备宽度 4 和 8 的验证图。宽度指每轮最多验证的 token 数，包含起点。额外一套图在 adapt 的 TP0 初始化约 24.49 秒，报告额外显存约 0.46 GB。
- 保留上轮 Hybrid 的 3 项 MTP 预测。宽档允许从当前提示词最后 4096 token 和已提交输出末尾最多 256 token 寻找更长的候选。窄档也允许匹配。候选仍交给全部 61 层目标模型验证，使用原版提交路径。
- 每 8 个调度周期汇总已提交 token 的增量、有效轮数和存在候选的次数。使用 TP 的 CPU 通信组做求和，空闲副本也参加。当前拓扑的每个 attention DP 副本由 4 个 TP 进程组成，所以归一化除以 4。一次候选出现不代表被接受。计数是已提交历史的滞后信号。
- 单次汇总少于 4 轮则保持原档。宽档下每轮提交不足 3.25 个时缩窄；窄档下每轮提交至少 3.3 个且候选出现比例至少 37.5% 时放宽。初始为宽档，状态在请求之间保留。阈值为经验选择。命中率变化时可能反复切换。
- fuse1 在相同策略上试用 [SGLang Ascend FuseEP](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/hardware_backend/npu/moe/fuseep.py) 模式 1。按后端需要关闭共享专家融合，并将每 rank 的 dispatch 上限从 8 改到 32。因此只能比较整组配置。

## 使用范围

这是研究补丁。只在 4 台 A3、2P2D、每机 16 个逻辑设备、Decode TP32/EP32、attention DP8、单并发、贪心、NEXTN top-k=1、关闭拒绝采样的配置验证。不要在其他拓扑中直接开启。通信组所有 rank 必须在同一步执行集体操作，单个节点单独切换可能导致卡死。不得凭此实验断言多并发、非贪心或不同模型下的正确性。

## 复现流程

1. 采用 `quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3` 及官方提交 `168f85b3a1d85935da845cef2dd7fdd777329db1`。使用独立、干净的源码副本。保持两台 Prefill 为官方实现。两台 Decode 均应用随包的独立补丁，不能与上轮补丁叠加。
2. 在两台 Decode 的 ${LOCAL_PATH} 根目录执行下列命令，按本机路径替换补丁位置。各组内的 install_pd.py 是实验现场脚本，使用 git apply 时无需执行。
   
   ~~~bash
   git apply --check /path/to/sglang-v1.0.0-pd-window.patch
   git apply /path/to/sglang-v1.0.0-pd-window.patch
   ~~~
3. 选择 adapt 或 fuse1，核对 launch.sh 中的网卡、地址与端口。模型位于 ${LOCAL_PATH}，bench.sh 和 mixed.py 依赖原 ShareGPT 文件。所有机器使用同一组启动脚本。两台 Decode 同时开启 PD_SYNC_TIERS、PD_SHORT_DRAFT、PD_SUFFIX_PROPOSALS。不要另开上游 speculative-adaptive。
4. 在 P0 和 P1 分别运行 `bash launch.sh prefill 0` 与 `bash launch.sh prefill 1`，在 D0 和 D1 分别运行 `bash launch.sh decode 0` 与 `bash launch.sh decode 1`。两端都就绪后在 P1 运行 `bash launch.sh router`，另开终端依次执行 `bash bench.sh`、`python3 mixed.py` 和 `python3 retrieve.py`。归档中的 run.sh 使用本次机器路径，仅自动执行路由和正式压测。
5. 收集结果后停止本次服务，可在两台 Decode 的源码根目录运行 `git apply -R /path/to/sglang-v1.0.0-pd-window.patch` 回滚。reference 使用原版代码与 3 步 NEXTN。
6. 在归档根目录执行 `python compare_windows.py`、`python window_checks.py adapt fuse1` 和 `python inspect_windows.py`。脚本检查输入摘要和 token 预算、回放切换规则并估算每条请求的提交轮数。日志摘录来自 D0 的 TP0 控制器，删除了无进展窗口。按时间间隔切分请求仅适用于本次串行试验，少量起止 token 不在观察窗口内。

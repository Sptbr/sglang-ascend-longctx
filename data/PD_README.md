# DeepSeek-V3.2 W8A8 四机 PD 的候选续写实验

测试日期为 2026-12-26，机器为四台 Ascend 910 A3，每台 16 个逻辑设备。模型配置为 61 层、163840 上下文、ModelSlim W8A8。代码基于 [sglang v1.0.0](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1)，容器镜像为 `quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3`。这组实验从官方代码出发，没有叠加旧分支的跨层 Top-K 复用和索引分片补丁。

## 设计

Prefill 保持 2 机 TP32、CP32 interleave、65536 分块、静态显存比例 0.84 和 NEXTN 1 步。Decode 使用另外 2 机 TP32、EP32、attention DP8、静态显存比例 0.79，图捕获最大批次为 4。并发 1、贪心、top-k=1 时，在 Decode 侧的 EAGLE 草稿图执行后、建立验证树前尝试替换候选。

1. Decode 读取本请求已有的提示词尾部最多 4096 个 token 和已提交输出末尾最多 256 个 token，尝试匹配长度 32、16、8 的后缀，也支持短周期续写。查找成本有界，未新增 P 到 D 的消息。
2. 调度器与推理重叠时，主机上的输出可能滞后。代码从 CPU 序列长度和已提交输出长度计算偏移，在设备上检查候选起点是否和本轮 bonus token 一致。无匹配或起点不符时仍使用 MTP 原候选。查找仅提供猜测，不直接写入输出。
3. 目标模型每轮最多验证 8 个 token，保留官方验证、KV 提交和草稿扩展逻辑。只在 Decode 端显式打开开关。仍执行原始 MTP 草稿图，因此低接受率时额外草稿成本可能超过收益。算法未绕过任何一层。输出一致性和任务准确率需另行评估。

## 最终方案 hybrid

在上述 suffix7 版本上进一步限制草稿计算。Decode 保留宽度 8 的验证图。草稿扩展已给出第一项，之后只执行 2 次串行模型前向，从而得到 3 个 MTP 候选。余下 4 个位置先重复最后一项作为备选。可靠匹配可以替换整条候选链，匹配失败时这些备选也必须逐个通过目标验证。图执行器末尾恢复位置时仍按完整宽度回退，因此补齐位置增量。空闲 DP 副本同步缩短循环，避免 EP 通信轮数不一致。所有 Decode 进程必须使用一致的配置。

最终使用 **sglang-v1.0.0-pd-hybrid.patch** 和 **hybrid/launch.sh**。后者在 D 侧同时设置 PD_SUFFIX_PROPOSALS=1 和 PD_SHORT_DRAFT=1。只在本次单请求、贪心、无拒绝采样、非多模态的 NEXTN 配置下验证。不要用于未经验证的其他采样方式。日志里步骤数仍是 7，这是验证图要求的形状。实际草稿循环按上面的说明缩短；该变化独立于每个请求是否匹配。两个补丁为独立版本，只选一个。最终版应用步骤如下。

~~~bash
cd ${LOCAL_PATH}
git apply --check /path/to/sglang-v1.0.0-pd-hybrid.patch
git apply /path/to/sglang-v1.0.0-pd-hybrid.patch
~~~

随后使用下面第 2 至 4 步，把 suffix7 换成 hybrid。也可以用 hybrid 目录内配套的 install_pd.py 代替 git apply。主机单测和容器内 check_refine.py 分别验证查找与候选替换。后者需安装 PyTorch。

## 早期版本 suffix7 复现

1. 仅在两台 Decode 的干净 v1.0.0 源码目录应用 `sglang-v1.0.0-pd-suffix.patch`。在仓库根目录执行 `git apply --check /path/to/sglang-v1.0.0-pd-suffix.patch`，再执行 `git apply /path/to/sglang-v1.0.0-pd-suffix.patch`。也可从仓库根目录执行随包提供的 `python3 /path/to/install_pd.py`，两种方式任选一种。Prefill 保持原版。
2. 在容器中挂载模型和数据集，按机器调整 suffix7/launch.sh 中的网卡、IP、路径和端口。当前脚本面向 ${LOCAL_PATH} 和 ${LOCAL_PATH}。将下列命令分别在对应节点的 suffix7 目录执行。不要在同一前台 shell 串行启动四个 worker。

| 节点 | 命令 |
|---|---|
| P0 | `bash launch.sh prefill 0` |
| P1 | `bash launch.sh prefill 1` |
| D0 | `bash launch.sh decode 0` |
| D1 | `bash launch.sh decode 1` |
| P1 两端健康检查通过后 | `bash launch.sh router` |
| P1 新终端 | `bash bench.sh`，完成后 `python3 mixed.py` |

3. `suffix7/launch.sh` 在 Decode 设置 `PD_SUFFIX_PROPOSALS=1`。其他进程默认关闭。在 Decode 启动日志检查每请求 8 个验证 token，运行日志中 `PD suffix proposal available` 表示找到了候选，不代表目标已接受。撤销可在停服后对同一份补丁运行 `git apply -R` 并恢复原启动参数。归档的 run.sh 为实测时使用的自动脚本，依赖原机路径和地址。
4. `python -B test_pd_suffix.py` 运行 CPU 单元测试。解压整个包后执行 `python summarize_pd.py` 校验正式请求并重建 CSV。原始 JSONL 中的 Infinity 表示无限请求发出速率，实际最大并发由客户端限制为 1。

## 数据口径

- results 为首次官方 3 步测试，off3 为相同配置复测，plain7 为官方 7 步，suffix7 为 7 步加本次候选逻辑。pilot1 是单步 MTP 的 48K 试跑，D 侧最大图批次从 1 调回 4 后成功。若复现 pilot1 需在两台 Decode 上使用其 launch.sh，在 P 侧使用 results/launch.sh。pilot1 的统计包装只记录文本重复特征。
- 正式测试使用同一份 ShareGPT 文件、seed 42、SGLang random、输入 token ID，按 49152、65536、131072 运行。每档预热 1 次后测 3 次，忽略 EOS，输出 512。每档检查总输入为 3 倍目标长度、输出为 1536。长输入由单个提示词重复或截断构成，容易出现可复制片段。
- 辅助测试 mixed.py 从多条不同的问题拼接输入，追加同一个写作任务。每套配置统一短预热后，每档只跑一次，使用同一输入摘要和 512 输出。输入摘要用于检查测试一致性，文本摘要只比较最终字符串，不是精度评分。原始提示词和输出内容未在辅助结果里留存。
- TPOT 按首 token 后的平均每 token 时间计算。验收使用各档均值 ≤30 ms 且相对首次官方均值下降 ≥30%。输出吞吐包含首 token 耗时。实测分轮顺序执行，样本量小，未验证多并发、答案准确率和跨模型推广。

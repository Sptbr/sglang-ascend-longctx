# DeepSeek-V3.2 W8A8 满层四机 PD 测试记录

2026 年 12 月 26 日，四台昇腾 A3，每台 16 个逻辑设备。两台共同运行一个 Prefill 实例，另两台运行一个 Decode 实例。路由和客户端位于第二台 Prefill 服务器。

## 版本与可比性

- results 使用 [SGLang v1.0.0](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1)，镜像为 `quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3`。启动前校验提交及 python/sglang 目录的已跟踪文件。
- 仓库 [main](https://github.com/Sptbr/sglang-ascend-longctx/tree/13a2e630831dc0ae030c855b3a22e8cfe6e0231c) 的 DeepSeek 预设针对单机，四机比较采用 [PD 分支](https://github.com/Sptbr/sglang-ascend-longctx/tree/c4bfd896f816a5c3b2195771071de06e8f8a8896)。服务器检出 74314cec，和该分支的后两次提交在补丁上无差异。补丁 SHA256 为 316f5eb57d14e9393f203c0016e5705a0897b8996bbf96e34272c72d64ae88a9。
- optimized 使用 decode_opt6，启用目标验证索引分片，Decode 第 5、7、…、55 层复用 Top-K，Prefill 逐层计算。lossless 仅启用目标验证索引分片。两者在本次专用容器内应用相同补丁。名称沿用仓库，未验证逐 token 等价或任务准确率。

## 参数核对

| 参数 | main 单机 lossless 预设 | 四机方案 A 默认值 | 三组实测共同设置 |
|---|---|---|---|
| 模型和量化 | DeepSeek-V3.2 W8A8 / ModelSlim | 同左 | 同左，61 层 |
| 上下文和缓存 | 163840，关闭 Radix | 同左 | 同左 |
| TP / EP / DCP | 16 / 16 / 2 | 32 / 32 / 1 | 32 / 32 / 1，P CP32 interleave，D DP8，attention TP4 |
| DeepEP | auto | P normal，D low_latency | 同四机默认 |
| NEXTN 步数 / top-k / 草稿数 | 3 / 1 / 4 | P 1 / 1 / 2，D 3 / 1 / 4 | 同四机默认 |
| 静态显存比例 | 0.902 | P 0.73，D 0.79 | P **0.84**，D 0.79 |
| 分块大小 | 8192 | P 和 D 均为 -1 | P **65536**，D -1 |
| 图捕获 | Decode 4、16 | P 关闭，D 最大 4 | 同四机默认 |
| 最大运行请求数 | 自动 | P 1，D 32 | 同四机默认，压测端并发 1 |

P 端采用服务器现有的长输入配置。基线实际可容纳 141184 个 KV token，131072 输入占约 93%。D 端容量为 167296。未把 0.73 与 0.84 做独立速度对照，现有选择优先保证三档都可运行。未启用依赖 DCP 的优化或与 PD 调度不兼容的 Wave Prefill。

## 测量方法

各组按 49152、65536、131072 的顺序测试。每档用 SGLang benchmark.serving 预热一次，正式串行请求三次。random 数据集使用 ShareGPT 样本重复或截断为指定 token 数，直接传 token ID，seed 42，温度 0，忽略 EOS，生成 512 token。按服务端生成数量核验，文本再分词的数量可能不同。使用原生 /generate 流式响应，镜像中 /v1/responses 的依赖告警不涉及此接口。

comparison.csv 中变化率均相对 results 计算，延迟为负表示改善，输出吞吐为正表示改善。吞吐包含首 token 的等待时间。每档仅三次，需结合中位数看待均值变化，尤其不宜据此判断高并发容量和长尾。

复算命令为 `python compare.py results optimized lossless`。各目录内保存启动和压测脚本、逐档日志与原始 JSONL。run.sh 依赖四台容器已分别执行 launch.sh 并挂载对应目录。基线和优化需使用相应代码版本。

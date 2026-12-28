# DeepSeek-V3.2 四机 P/D 分离实验档案

2026 年 12 月 28 日快照。四台昇腾 A3 服务器，2 台 Prefill、2 台 Decode，满 61 层 W8A8。[SGLang v1.0.0](https://github.com/sgl-project/sglang/tree/168f85b3a1d85935da845cef2dd7fdd777329db1) · [本轮优化代码 e35233d](https://github.com/Sptbr/sglang-ascend-longctx/tree/e35233d45e4cdda12ddd758ec1a89631a7b2e6c7/pd)

**写材料先看 [20 页复测报告](reports/05-pd-full-report.docx)、[最新实验说明](data/PD_exact/README.md) 和 [全表索引](tables.csv)。** 第 10 页列出九档性能，第 12～13 页看多轮波动，第 15～17 页看答案变化和 128K 复核。归档分支独立保存数据，不改变开发分支。

## 哪些数字可以一起比较

最新主实验对比修复基线 fv 和长窗口版 wideb。所有组使用相同的 D 端 RoPE 修复，长窗口版保留逐层选择至多 2,048 个候选的规则。每行吞吐按总输出除以总秒数计算。时延列按基线 → 长窗口列出均值。

| 负载 | 每组正式请求 | 输出 token/s | 增幅 | E2E 秒 | TTFT 秒 | TPOT 毫秒 |
|---|---:|---:|---:|---:|---:|---:|
| 定长合计 | 288 | 160.62 → 212.74 | +32.45% | 55.47 → 40.79 | 35.84 → 35.01 | 20.64 → 6.09 |
| 一次发完 | 80 | 95.13 → 135.55 | +42.49% | 43.60 → 27.78 | 27.37 → 23.05 | 21.11 → 6.20 |
| 完成一条补一条 | 208 | 200.42 → 254.55 | +27.00% | 60.04 → 45.79 | 39.10 → 39.61 | 20.47 → 6.05 |
| 允许自然结束的问答 | 1,084 | 44.82 → 52.06 | +16.16% | 13.66 → 11.91 | 10.23 → 8.21 | 22.52 → 23.71 |

[定长汇总](data/PD_exact/analysis/wideb/pooled.csv)里的 17 批有 10 批同时满足吞吐增幅 ≥30%、平均 TPOT ≤30 ms。合并增幅受请求构成影响。定长样本存在大量[长片段重复](data/PD_exact/analysis/fixed_text.csv)。[自然问答](data/PD_exact/analysis/qa_timing.csv)每分钟答对数从 13.81 增至 15.79，提升 14.31%。相对修复基线，长窗口版有 33 题对变错、31 题错变对。逐层检索版和长窗口版对同一套题的正误结果一致，13 条回答文字不同。

## 按研究问题找数据

| 阶段 | 报告和方法 | 数据入口 |
|---|---|---|
| 初始四机部署与 512 输出基线 | [部署参数](data/parameters.md) · [首轮结果](data/report.md) | [初始对比](data/comparison.csv) · [解码方案](data/pd_summary.csv) |
| 混合解码、窗口切换 | [解码说明](data/PD_README.md) · [窗口方法](data/PD_WINDOW_METHOD.md) · [窗口结果](data/PD_WINDOW_RESULTS.md) | [定长](data/windows.csv) · [混合负载](data/windows_mixed.csv) · [窗口采样](data/window_samples.csv) |
| DSA 索引器与消融 | [设计](data/DSA_METHOD.md) · [结论](data/DSA_REPORT.md) · [表格](data/DSA_TABLES.md) | [算子回放](data/index_replay.csv) · [端到端](data/latency.csv) · [精度](data/accuracy.csv) |
| 官方配置、多流、并发上限 | [核查](data/PD_throughput/AUDIT.md) · [报告](data/PD_throughput/REPORT.md) | [并发扫描](data/PD_throughput/attempts_1024.csv) · [多流复测](data/PD_throughput/repeat.csv) |
| P 端分块、交接、复用 | [原理](data/PD_prefill/METHOD.md) · [首轮 Word](reports/01-prefill.docx) | [逐批配对](data/PD_prefill/paired.csv) · [中止和排除项](data/PD_prefill/aborted.csv) |
| 128K 重复现象及定位 | [故障现象](data/repeat128/REPORT.md) · [NEXTN](data/repeat128/nextn/REPORT.md) · [RoPE](data/repeat128/fix/REPORT.md) | [修复前后](data/repeat128/fix/paired.csv) · [定位统计](data/repeat128/fix/stats.csv) |
| 修复后的复测与吞吐波动 | [RoPE 复测](data/PD_rope_retest/README.md) · [Word](reports/02-rope-retest.docx) · [后续配置](data/PD_margin/README.md) · [Word](reports/03-margin.docx) | [配对](data/PD_rope_retest/paired.csv) · [compact](data/PD_margin/compact/summary.csv) · [spread](data/PD_margin/spread/summary.csv) |
| 逐层检索、长窗口与双组预填充 | [简版 Word](reports/04-exact-ablation.docx) · [完整 Word](reports/05-pd-full-report.docx) | [逐层检索](data/PD_exact/analysis/exact/summary.csv) · [长窗口](data/PD_exact/analysis/wideb/summary.csv) · [双组筛选](data/PD_exact/analysis/twinb/summary.csv) |
| 大样本正确性 | [判分说明](data/PD_exact/README.md) | [总表和区间](data/PD_exact/analysis/quality.csv) · [错误类型](data/PD_exact/analysis/flips.csv) · [双项消融逐题表](data/PD_exact/analysis/exact_to_both.csv) |

上表按阶段保留历史结论。早期数据涉及不同版本、样本、分块和修复状态。复测主结论只取 PD_exact 内的同负载配对。原报告中未以链接形式提供的相对路径通常指解密后的工作区。涉及历史机器的公开说明以 P0、P1、D0、D1 代称。

## 明细与复算

- [119 张原始表格的索引](tables.csv)列出相对 data 的路径、行数和公开版移除的列。含有重复对照、负载采样和派生表，不可相加当作独立请求数。
- [51 批定长计时](details/fixed_batches.csv)记录 3 组各 17 批。[864 条请求](details/fixed_requests.csv)从流式事件重建首 token 后用时。一次事件可返回多个 token。重建的 E2E、TPOT 带 estimated 前缀，引用正式指标用批次表。按 group、batch、i 可关联重复检查。
- [6,504 条正式作答](details/qa.csv)为 6 组各 1,084 题，按 uid 和 digest 配对。n、cap、tokens 分别为输入 token 数、输出上限和实际输出数。[另列的 181 条](details/qa_controls.csv)包含 53 条试跑和 128 条复答。分母按实验设计选取。
- 六个版本为 fv 修复基线、exact 逐层检索、wideb 长窗口、reuse 跨层复用、half 中间候选减半、both 两项近似同时开。twinb 仅作并行分组筛选。
- 公开明细不含完整题干、整段生成文本或环境记录。Word 和历史分析保留了解释问题所需的少量例题与片段。

在分支根目录运行 `python verify.py` 即可检查 [SHA-256 清单](SHA256SUMS)，复算两组定长吞吐、三项时延、六组答题得分及配对翻转。该步骤只用 Python 标准库，无需机器、模型或密钥。

## 如何恢复实验原件

仓库公开，完整输入和日志经过加密。下载本分支全部内容并保持目录结构，使用另存的 PD-20261228.key。以下命令使用 Python 3.10 或更高版本。请把密钥路径替换为自己的保管位置，输出目录需在仓库外且尚未创建。

```shell
python -m pip install cryptography numpy
python restore.py --key ../PD-20261228.key --check
python restore.py --key ../PD-20261228.key --out ../pd-recovered
python recompute.py ../pd-recovered
```

[恢复程序](restore.py)逐块验证 AES-256-GCM 认证标签、文件长度和 SHA-256，并为每卷写出内部清单。仅查实验原文可在恢复命令追加 `--volume evidence`。重新分析需要两卷。

| 加密卷 | 文件数 | 内容 |
|---|---:|---|
| [evidence](sealed/evidence/manifest.json) | 2,194 | 运行日志、回答、原始时延、失败记录、代码补丁、历史打包件、报告与生成脚本、固定提交的 pd 源码 |
| [inputs](sealed/inputs/manifest.json) | 6 | 评测源数据、分词器、题目包及输入校验信息 |

[离线复算](recompute.py)在临时目录用固定版本的分析代码处理已恢复的证据，重建输入摘要、双组筛选、吞吐和精度结果，逐项比对最近一轮的 24 张表。原启动脚本里的集群地址已替换。复算时分别核对[脱敏文件摘要和日志记录的原始摘要](twinb-digests.json)。多个 Python 版本的浮点末位可能不同。程序不会启动推理服务。

归档范围为本次工作区已落盘的实验。部分环境字段已替换，旧压缩包经过重新打包。未归档登录凭据、模型权重、容器镜像、开发环境、第三方完整源码检出或仅存在于远端机器的临时文件。重新部署还要提供模型、软件环境和本地网络配置。请将恢复密钥与公开仓库分开保管，切勿提交解密目录。


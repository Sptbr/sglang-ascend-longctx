## 复跑说明

在原工作区执行 `python repeat128/analyze.py`。只依赖标准库。读取同级 PD_prefill 下的原始回答与本目录两份新输出，写入 summary.csv 和 detail.csv。检查相同题目跨配置的请求哈希，以及新配对实验的题号、长度和答案。loop_tokens 是发生开头循环的整条回答的 token 数，包含循环以外内容，不能当成冗余 token 数。

### 两机联合推理

使用原始镜像 quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3，两机各 16 个逻辑设备。复用原有独立测试容器。确认设备空闲、网卡、地址和挂载路径匹配后，在两机分别执行 `bash joint.sh prefill 0` 和 `bash joint.sh prefill 1`。这里 prefill 是沿用原启动脚本的分支名称，实际无 disaggregation 参数。服务仅监听 rank 0 本地回环。待服务就绪并确认实际缓存足够，在 rank 0 顺序执行以下命令，输出到新目录。

```bash
python3 replay.py > original.jsonl
python3 probe.py 32 65536 131072 > new.jsonl
```

replay.py 取原 fresh.py 中第 8–11 题。probe.py 使用同一份数据和分词器，固定种子 7710 打乱，筛选去重的首轮文本，拼接后从相隔 136,000 token 的四处截取。每个文档绑定一个目标值与相对位置。两轮分别提交 4 条，第二轮把每个文档对应的长度互换。服务端最大运行请求数 1。客户端核对 prompt_tokens，未打开自动截断。raw_ids 为 false 时 ids 由输出文本重新编码，分析仅按文本判分。

| 文件 | SHA-256 |
|---|---|
| ShareGPT_V3_unfiltered_cleaned_split.json | 35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4 |
| tokenizer.json | cd050be35cae877f8f0aa847f45aa87e23835a56ca32b29b28545597852784e5 |
| joint.sh | 87d0bc8b691949d635e464164fb5a7b5476dc323cdb5a0d780b4153862639525 |

### 排除记录

原四机中一台正在执行其他任务。三机尝试在 Prefill TP16 下权重加载后静态内存比例至少需 0.973，原值 0.84 无法建缓存，未形成完整服务。两机联合推理首次沿用 0.84，缓存 112,896，实际输入上限 112,889，128K 返回 HTTP 400。该轮全部排除。正式实验调整为 0.885。所有启动尝试只使用原实验容器和临时启动文件。

最后运行 `python3 qa.py 16 24 > directory.jsonl`，使用未修改的原目录任务脚本。客户端四线程，服务仍限制单请求运行。original、new、directory 依次运行，均不强制忽略 EOS。用于联合推理的两机为 D0 和 D1。本目录中的原始结果用于核验，请将复跑结果写到单独目录，避免覆盖。

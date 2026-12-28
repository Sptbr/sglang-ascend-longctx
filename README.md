# SGLang-Ascend-LongCtx: Huawei Ascend 910 A3 长上下文推理七项系统优化

> 基于官方 [**SGLang v1.0.0**](https://github.com/sgl-project/sglang/tree/v1.0.0)（精确基线提交 `168f85b3a1`，对应官方昇腾镜像 `quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3`）构建的轻量级开源优化补丁与一键部署仓库。  
> **全部 7 项优化均为 100% Opt-in（默认全关闭 `0`）且带严格架构/硬件保护守卫，绝不影响任何其他模型（Qwen3 / Qwen4 / Llama-3 / GLM-4 / DeepSeek-V2 等）及 GPU/NPU 默认部署。**

---

## 四机 P/D 分离实验

DeepSeek-V3.2 W8A8 满 61 层的四机实验使用两台 Prefill 和两台 Decode。请从干净的 SGLang v1.0.0 开始，按 [P/D 部署与复现指南](pd/README.md) 单独应用补丁，避免叠加下方单机方案。可在[实验归档](https://github.com/Sptbr/sglang-ascend-longctx/tree/archive/pd-experiments-20261228)查阅分负载吞吐、E2E、TTFT、TPOT 和逐题精度对照。

## 一、单机核心成果总览

在 **单机 16 卡华为昇腾 910 A3（16 × 64 GiB = 1,024 GiB HBM）** 上针对超长上下文（**48k / 64k / 128k**）推理实现了 **7 项正交协同的系统优化**（5 项 100% 数学无损 + 2 项带严格保护的轻量近似）：

- **DeepSeek-V3.2（61L 满血 W8A8 · TP16+EP16+DCP2 · MTP NEXTN=3）**：
  - **100% 绝对无损档（优化一 ~ 五）**：
    - **48k**：`14.25 → 32.97 tok/s`（**+131.4%**，TPOT `32.38 ms`，MaxITL `13.2s → 86.4ms`）
    - **64k**：`12.90 → 23.70 tok/s`（**+83.7%**，TPOT `33.99 ms`，MaxITL `18.6s → 103.6ms`）
    - **128k**：`7.32 → 9.90 tok/s`（**+35.2%**，TPOT `49.62 ms < 50ms`）
  - **全栈极限性能档（优化一 ~ 七）**：
    - **48k**：`14.25 → 38.20 tok/s`（**+168.1%**，Mean TPOT `28.15 ms` / P99 `29.76 ms < 30ms`）
    - **64k**：`12.90 → 26.26 tok/s`（**+103.6%**，Mean TPOT `27.88 ms < 30ms`）
    - **128k**：`7.32 → 11.40 tok/s`（**+55.7%**，Mean TPOT `38.91 ms < 50ms`）
- **跨模型零改动直接收益（优化五 Wave Prefill）**：在 **Qwen3-8B (+70.2%)**、**Qwen3-30B-A3B (+106.8%)**、**DeepSeek-V2-Lite (+53.8%)**、**Qwen4-35B-A3B (+61.9%)** 上仅加 1 个环境变量即可生效，将多并发长文卡顿（`2.4s–22.3s`）压缩 **81×–652×**。

---

## 二、仓库目录结构

```text
sglang-ascend-longctx/
├── README.md                                  # 完整安装、环境变量开关、部署预设与实测文档
├── pd/                                       # 四机 P/D 独立补丁、启动脚本、性能与精度复现工具
├── patches/
│   └── sglang_v1.0.0_ascend_longctx.patch     # 针对官方 SGLang v1.0.0 的干净标准 unified diff（8 文件, +501/-11 行）
├── sglang_overlay/                            # 全部 8 个修改后完整 Python 源码（按 SGLang 原目录存放，便于直接审阅）
│   └── python/sglang/srt/...
├── scripts/
│   ├── install.sh                             # 一键安装 / 克隆 / 还原脚本（含零冲突检查与语法校验）
│   ├── launch_deepseek_v32_lossless.sh        # 预设 1：DeepSeek-V3.2 100% 数学无损档（优化一 ~ 五）
│   ├── launch_deepseek_v32_fullstack.sh       # 预设 2：DeepSeek-V3.2 全栈极限档（优化一 ~ 七）
│   └── launch_generic_wave.sh                 # 预设 3：任意模型零改动开启 Wave Prefill（Qwen3/Qwen4/Llama/V2）
└── tests/
    └── test_isolation_and_ops.py              # NPU/CPU 跨模型隔离守卫、Triton 比特等价性与安全不变量单元测试
```

---

## 三、如何安装与验证（1 分钟上手）

推荐在官方昇腾镜像 `quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3` 内执行：

### 方式 A：直接给容器内已有的 `/sgl-workspace/sglang` 一键打补丁（推荐）

```bash
git clone https://github.com/Sptbr/sglang-ascend-longctx.git
cd sglang-ascend-longctx
bash scripts/install.sh                     # 默认自动打补丁到 /sgl-workspace/sglang 并做编译检查
python3 tests/test_isolation_and_ops.py     # 运行 NPU & 跨模型安全隔离自检
```

### 方式 B：从零克隆官方 SGLang v1.0.0 并自动集成优化

```bash
git clone https://github.com/Sptbr/sglang-ascend-longctx.git
cd sglang-ascend-longctx
bash scripts/install.sh --clone ./sglang    # 自动拉取 sgl-project/sglang@168f85b3a1 并应用补丁
pip install -e ./sglang/python --no-deps
```

### 随时一键还原为官方原版

```bash
bash scripts/install.sh --revert /sgl-workspace/sglang
```

---

## 四、七项优化环境变量说明（全部默认 `0` 关闭）

| 编号 | 优化名称 | 环境变量开关 | 默认值 | 推荐值 | 精度属性 | 适用模型 |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **优化一** | Ascend Triton 融合 DCP 稀疏索引重排 + 原生 `aclnnSort` | `SGLANG_NPU_FAST_DCP_REMAP` | `0` | `1` | **100% 无损** | DeepSeek-V3.2 / DSA + `dcp_size > 1` |
| **优化二** | FP32-LSE 位打包单次 BF16 跨卡通信 | `SGLANG_NPU_BITPACK_LSE`<br>`SGLANG_NPU_BITPACK_LSE_MIN_BS` | `0`<br>`64` | `1`<br>`64` | **100% 无损**<br>(0-bit LSE 误差) | **任意开启 CP/DCP 的模型**（DeepSeek / Qwen3 / Llama-3 / GLM-4 / Gemma-2） |
| **优化三** | DCP=2 正交横向小组 Prefill 按 Token 切分 | `SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD` | `0` | `1` | **100% 无损** | 每词独立稀疏索引 MLA（DeepSeek-V3.2 / DSA + `dcp_size > 1`） |
| **优化四** | Target Verify 16 卡闪电索引器按行分摊 | `SGLANG_NPU_VERIFY_INDEXER_SHARD` | `0` | `1` | **100% 无损** | DSA + MTP/EAGLE 多词投机校验（`tp_size > 1`） |
| **优化五** | 波次预填充（Wave Prefill · 单机时分 PD 隔离） | `SGLANG_WAVE_PREFILL_SIZE`<br>`SGLANG_WAVE_TTFT_BUDGET_MS` *(可选)* | `0`<br>`0` | `2` / `3` / `4`<br>`0` (不限) | **100% 无损** | **全模型架构通用**（DeepSeek / Qwen3 / Qwen4 / Llama / GLM 等） |
| **优化六** | 全生命周期跨层稀疏索引复用（6A Decode + 6B Prefill） | `SGLANG_NPU_DECODE_SKIP_TOPK_STRIDE`<br>`SGLANG_NPU_DECODE_SKIP_GUARD`<br>`SGLANG_NPU_PREFILL_SKIP_TOPK_STRIDE`<br>`SGLANG_NPU_PREFILL_SKIP_GUARD` | `0`<br>`4`<br>`0`<br>`8` | `2`<br>`4`<br>`2` *(64k 建议 `0`)*<br>`8` | **轻量近似**<br>(48k 20题 20/20, `对→错=0`) | DeepSeek-V3.2 / 带独立索引器的 DSA 模型 |
| **优化七** | 昇腾 DCP 稀疏张量尾部 `-1` 金字塔宽度裁剪 | `SGLANG_NPU_PYRAMID_PREFILL_TOPK`<br>`SGLANG_NPU_PYRAMID_START_LAYER`<br>`SGLANG_NPU_PYRAMID_END_LAYER` | `0`<br>`24`<br>`last-4` (`56`) | `1024`<br>`24`<br>`56` (61L 自动) | **轻量近似**<br>(截断仅 2.33%, 48k 19/20) | 昇腾 NPU + DSA + `dcp_size=2`（必须保留前 24 层 + 末 4 层） |

> **如何设置 `SGLANG_WAVE_PREFILL_SIZE`（波次上限 `W`）？**
> - `W` 是**单波最大并发上限**，不是死等下限：当在线请求数 `c < W` 且等待队列为空时，调度器 **0 ms 立即发车**；
> - 工程上保持 **`W ≥ 预期并发数 c`** 且不超过单机 KV 显存安全容量（单机 16×64 GiB 跑 61L DeepSeek-V3.2 W8A8 时：`48k → W=3`、`64k → W=2`、`128k → W=0`）。

---

## 五、如何保证绝不影响其他模型部署？（跨模型隔离设计）

1. **全开关默认关闭（Default `0`）**：不导出上述任何环境变量时，所有模型（Qwen3、Qwen4、Llama、GLM、DeepSeek-V2/V3/V3.2，NPU 或 GPU）100% 执行官方 SGLang v1.0.0 原始逻辑，零额外算子、零额外显存。
2. **按需初始化通信域**：优化三的 `_DCP_PEER` 通信组仅在 `decode_context_parallel_size > 1` 且 `SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD=1` 时创建，并在 `destroy_model_parallel()` 中自动销毁；其他模型或 `dcp_size=1` 部署零额外 HCCL 开销。
3. **跨平台安全降级**：优化一采用 `topk_indices.device.type == "npu"` 与 `_remap_dcp_fp32_kernel is not None` 双重守卫，在 CUDA/CPU 或无 Ascend Triton 环境下无缝回退官方实现，不会触发 `AttributeError`。
4. **运行期强不变量保护**：
   - 优化六动态读取 `get_token_to_kv_pool().layer_num`（不硬编码 61 层），且强制约束 `S_prefill ⊆ S_decode`——若用户误只开 `PREFILL_SKIP` 而未开匹配 `DECODE_SKIP`，自动安全禁用 Prefill 跳层，杜绝读到未初始化 `index_k_buffer` 脏缓存崩溃；
   - 优化七严格守卫 `uses_dcp_partial_attention`、`attn_dcp_size > 1` 和 `is_extend()`，绝不会在 `dcp_size=1` 或 Decode 阶段裁剪有效 Token。

---

## 六、开箱即用启动示例

### 1. DeepSeek-V3.2 — 100% 无损档（优化一 ~ 五）

```bash
MODEL_PATH=/models/DeepSeek-V3.2-W8A8 CTX=48k bash scripts/launch_deepseek_v32_lossless.sh
# 也支持 CTX=64k（自动 W=2）或 CTX=128k（自动 W=0）
```

### 2. DeepSeek-V3.2 — 全栈极限性能档（优化一 ~ 七）

```bash
MODEL_PATH=/models/DeepSeek-V3.2-W8A8 CTX=48k bash scripts/launch_deepseek_v32_fullstack.sh
# CTX=64k 会自动将 PREFILL_SKIP 置 0（实测 26.26 tok/s @ 27.88ms，较基线翻倍 +103.6%）
```

### 3. 其他模型零改动开启 Wave Prefill（Qwen3 / Qwen4 / DeepSeek-V2 / Llama 等）

无需设置任何 DeepSeek 专属变量，仅开启 `SGLANG_WAVE_PREFILL_SIZE`：

```bash
# Qwen3-30B-A3B（TP=2，32k：48.32 → 99.92 tok/s，+106.8%，MaxITL 7.44s → 34.3ms）
MODEL_PATH=/data/Qwen3-30B-A3B TP_SIZE=2 WAVE_SIZE=4 CTX_LEN=65536 \
  bash scripts/launch_generic_wave.sh

# Qwen3-8B（TP=1，32k：33.82 → 57.55 tok/s，+70.2%，MaxITL 14.23s → 44.8ms）
MODEL_PATH=/data/Qwen3-8B TP_SIZE=1 WAVE_SIZE=4 CTX_LEN=65536 \
  bash scripts/launch_generic_wave.sh

# DeepSeek-V2-Lite（TP=2，48k：57.16 → 87.94 tok/s，+53.8%，MaxITL 6.45s → 27.4ms）
MODEL_PATH=/data/DeepSeek-V2-Lite-Chat TP_SIZE=2 WAVE_SIZE=3 CTX_LEN=131072 \
  bash scripts/launch_generic_wave.sh
```

### 4. 部署任意其他模型且保持 100% 原版行为

**不设置任何本仓库环境变量**，直接按官方 SGLang v1.0.0 命令启动即可。

---

## 七、华为昇腾 910 A3 实测汇总

### 7.1 DeepSeek-V3.2（61L W8A8 · TP16+EP16+DCP2 · Full NPU Graph `bs=[4,16]`）

| 档位 | 48k 吞吐 / TPOT / 增幅 | 64k 吞吐 / TPOT / 增幅 | 128k 吞吐 / TPOT / 增幅 |
| :--- | :--- | :--- | :--- |
| **官方原版基线 `A0`**（合法 `c=1`） | `14.25 tok/s` · `37.66 ms` | `12.90 tok/s` · `35.29 ms` | `7.32 tok/s` · `49.51 ms` |
| **100% 无损档（优化一 ~ 五）** | **`32.97 tok/s`** · `32.38 ms` (**+131.4%**) | **`23.70 tok/s`** · `33.99 ms` (**+83.7%**) | **`9.90 tok/s`** · `49.62 ms` (**+35.2%**) |
| **全栈极限档（优化一 ~ 七）** | **`38.20 tok/s`** · **`28.15 ms`** (**+168.1%**) | **`26.26 tok/s`** · **`27.88 ms`** (**+103.6%**) | **`11.40 tok/s`** · `38.91 ms` (**+55.7%**) |

### 7.2 48k 20 题精确标准答案精度与消融实测

| 配置（48k · 8 单针 + 2 双针求和 + 10 GSM8K · `temp=0`） | 总正确率 | 单针 / 双针 / 数学 | 由对变错 (`C→W`) | 数学 ROUGE-L | 关键验证 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `A0_lossless`（官方无损基线） | **18/20 (90%)** | 8/8 · 2/2 · 8/10 | 0 (基准) | 100.0% | 基准对照 |
| `Solo_O6AB_G8`（优化六官方：Dec 4L + Pre 8L） | **20/20 (100%)** | 8/8 · 2/2 · 10/10 | **0 题** | 54.8% | Prefill 降 4L 则跌回 18/20 (`C→W=1`) |
| `Solo_O7_Pyr`（优化七官方：金字塔 `L24–56`） | **19/20 (95%)** | 8/8 · 2/2 · 9/10 | **1 题** | 56.1% | 奇偶截断仅 2.33%（保留 97.67%） |
| `Solo_O7_All61`（反例：全 61 层裁剪 `L0–60`） | 11/20 (55%) | 6/8 · 2/2 · 3/10 | **7 题** | 28.0% | 丢 Page 0 Sink 崩塌，验证金字塔保护必要 (+40pp) |
| **`Full_P7`（全栈七项齐开, `c=3`）** | **18/20 (90%)** | **8/8 · 2/2 · 8/10** | **1 题** | 49.9% | 与官方无损基线总分持平，检索 10/10 全准 |

### 7.3 跨模型实测汇总（优化五 Wave Prefill · 全开 Full NPU Graph）

| 模型（架构 · 部署 · 长度） | 官方合法基线 (`c=1`) | 同并发连续批（违约对照） | 零改动 Wave 合法结果 |
| :--- | :--- | :--- | :--- |
| **Qwen3-8B**（Dense GQA · TP=1 · 32k） | `33.82 tok/s @ 21.1ms` | `c=4`: `57.54 @ P99 62.0ms` (卡顿 **14.23s**) | `W=4`: **`57.55 (+70.2%) @ 34.6ms`** (MaxITL **44.8ms**) |
| **Qwen3-30B-A3B**（MoE GQA · TP=2 · 32k） | `48.32 tok/s @ 15.7ms` | `c=4`: `99.54 @ P99 35.0ms` (卡顿 **7.44s**) | `W=4`: **`99.92 (+106.8%) @ 20.3ms`** (MaxITL **34.3ms**) |
| **DeepSeek-V2-Lite**（Dense MLA · TP=2 · 48k） | `57.16 tok/s @ 13.3ms` | `c=3`: `87.28 @ P99 32.4ms` (卡顿 **6.45s**) | `W=3`: **`87.94 (+53.8%) @ 20.0ms`** (MaxITL **27.4ms**) |
| **Qwen4-35B-A3B***（GDN+QSA · TP=4 · 32k） | `29.36* tok/s @ 18.6ms` | `c=4`: `45.90 @ P99 71.9ms` (卡顿 **22.31s**) | `W=4`: **`47.54 (+61.9%) @ P99 28.4ms`** (MaxITL **34.2ms**, 降 652×) |

> `*` Qwen4-35B-A3B 基于官方 40 层 `config.json` 与真实分词器配合 `--load-format dummy` BF16 权重在 4×A3 上实测真实计算图时延与吞吐（不测精度）。

---

## 八、修改源码文件清单（共 8 文件 · 501 行新增）

| 源码路径（相对 SGLang 根目录） | 优化项 | 改动摘要 |
| :--- | :---: | :--- |
| `python/sglang/srt/layers/dcp/layout.py` | 优化一 | Ascend Triton `_remap_dcp_fp32_kernel` + `torch.sort(fp32, desc=True)`，带 `device.type == "npu"` 降级 |
| `python/sglang/srt/layers/dcp/comm.py` | 优化二 | `cp_lse_ag_out_rs_mla_npu` 新增 `SGLANG_NPU_BITPACK_LSE` 0-bit 误差 FP32-LSE 位打包通信 |
| `python/sglang/srt/distributed/parallel_state.py` | 优化三 | 仅当 `SGLANG_NPU_DCP_PREFILL_TOKEN_SHARD=1` 时按需创建 `_DCP_PEER` 通信组并规范销毁 |
| `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py` | 优化三 | Prefill Token 切分下注入分片后的累积 query 长度元数据 |
| `python/sglang/srt/hardware_backend/npu/attention/dcp.py` | 优化三 | 横向 Token 切分规划、融合 `q_nope + q_pe` 重分配与输出还原 |
| `python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py` | 优化四 | Target Verify 16 卡按行分摊闪电索引器 + 128 KB `All-Gather` |
| `python/sglang/srt/managers/scheduler.py` | 优化五 | Wave Prefill 三态时分 PD 隔离调度状态机（全模型通用） |
| `python/sglang/srt/hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py` | 优化三/六/七 | 动态层数全周期奇偶对齐复用（强制 `S_prefill ⊆ S_decode`）与 DCP=2 金字塔尾部 `-1` 宽度裁剪 |

---

## 九、开源协议

沿用上游 [SGLang](https://github.com/sgl-project/sglang) 的 [Apache-2.0 License](LICENSE)。

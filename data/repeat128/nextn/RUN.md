# 四机 PD 的 NEXTN 消融复现实验

## 环境与顺序

原始镜像 quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3，SGLang 提交 168f85b3a1d85935da845cef2dd7fdd777329db1，DeepSeek-V3.2 W8A8 61 层，Ascend A3 四机。P 端 P0/P1，D 端 D0/D1，各 TP32。所有配置均关闭 radix cache，P 端交错 CP32、分块 49,152，D 端 DP8、EP32。P、D 静态显存比例分别为 0.84、0.79。均用原始模型和数据挂载，[文件指纹](../RUN.md)。

仅在这四台机器空闲、网络及模型路径符合脚本时执行。在独立目录操作，避免覆盖结果。三轮依次为 on、off、back。每轮重新启动独立容器。back.sh 是 on.sh 的逐字节副本。启动前确认脚本对源码提交及工作树的检查通过。每台容器都放入对应脚本。以下以第一轮为例，四机分别运行前四行，客户端在 P1 上运行最后一行，等待服务就绪后自动开启路由。

```bash
bash on.sh prefill 0  # P0
bash on.sh prefill 1  # P1
bash on.sh decode 0   # D0
bash on.sh decode 1   # D1
bash test.sh on       # P1
```

等待 on.done 出现，保存结果后停止本轮专用容器。另两轮按相同步骤替换 on。客户端依次运行 replay.py、probe.py、qa.py，分别对应 original、new、directory。请求完成顺序可能变化，按任务、长度、题号匹配。所有请求均允许 EOS。检索精确匹配，推理沿用原脚本的整数判分。每批在文档准备后开始计时，包含请求构造、排队与生成。三轮均未另做客户端预热。test.sh 完成后仍会等待路由进程退出。

在本目录执行 `python analyze.py`。标准库即可，依赖上级目录的联合推理请求以及 PD_prefill 下的历史 fv 文件。matched.csv 提供配对回答开头，tokens.csv 比较第一轮和第二轮首个不同 token（从 1 计数，空白表示相同），cycles.csv 的 start0 从 0 计数，summary.csv 为各批吞吐和正确完成速率，new 是两档混合计时。原始 JSONL 保存完整回答和 token ID。每轮的两份 txt 是 P、D 主节点日志节选与源码校验。

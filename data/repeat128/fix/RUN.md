# 四机复现与回滚

使用原测试环境 Ascend A3、quay.io/ascend/sglang:v1.0.0-cann9.1.0-a3、DeepSeek-V3.2 W8A8 和 SGLang 168f85b3a1d85935da845cef2dd7fdd777329db1。仅在空闲的独立容器运行，端口、网卡、模型及数据挂载见 base.sh。新建空实验目录 ${LOCAL_PATH}，以下命令从该目录执行。保留交付数据，复跑时只复制脚本和补丁。

## 部署最小补丁

两台 Decode 各执行一次。只在独立副本改动一个 Python 文件。Prefill、router 和客户端使用原源码。下次复现实验若目录已有内容，另选空容器，避免嵌套复制及混入旧文件。

```bash
set -eu
test "$(git -C ${LOCAL_PATH} rev-parse HEAD)" = 168f85b3a1d85935da845cef2dd7fdd777329db1
git -C ${LOCAL_PATH} diff --quiet HEAD -- python/sglang
mkdir -p clean/python
cp -a ${LOCAL_PATH} clean/python/
(cd clean && git apply --check ../rope.patch && git apply ../rope.patch)
sha256sum clean/python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py
```

预期 SHA-256 为 25b0d35f2d2aff9a1f35cf64bcb7e717b0f1cee992bcf468cd66cbe6fb420dfc。四机各执行自己的启动行。两端同时启用 NEXTN。第五行在 P1 的另一终端执行，等待两端健康，启动路由，依次运行检索、变前缀检索和目录题。脚本写入 fixed.done 后继续等待路由进程，后续命令另开终端运行。

```bash
bash base.sh prefill 0  # P0
bash base.sh prefill 1  # P1
bash fixed.sh decode 0  # D0
bash fixed.sh decode 1  # D1
bash clean_test.sh fixed  # P1
```

```bash
# P1, after fixed.done
python3 sweep.py 0 131068 131071 131073 130944 114688 98304 122880 132096 >fixed.edge.jsonl
python3 holdout.py 32 65536 131072 >fixed.holdout.jsonl
bash bench.sh
```

回滚时停止实验服务，D 端改用 base.sh 重启，或在 clean 目录执行 `git apply -R ../rope.patch` 后重启。本次没有更改原始仓库、镜像或权重。

## 离线核验

在本目录运行 `python analyze.py` 生成 paired.csv 和 stats.csv。依赖上级 nextn 中的 on 组输出。再运行 `python compare.py` 查看原始图模式下的位置、草稿、目标分数、验收及 KV 样本对照，运行 `python check.py` 查看额外插桩的 eager 和图回放与参考计算的差异。以上三个脚本仅用标准库。

## 诊断与复现范围

- 在原版的临时副本内，instrument.py 和 trace128.py 记录交接缓存和首步 logits，launch.sh 让 Python 优先导入该副本。trace4、trace6、trace8 分别为三台记录节点汇总。每个请求比较 5 层 × 3 类缓存，每 128 token 取第一个槽位，哈希与四个接收 rank 逐个比对。并未逐字节校验所有 KV。
- hook.py 用于第二阶段诊断，D 端分别以 audit.py 记录 eager 路径，以 capture.py 代替 audit.py、capturetrace.py 代替 trace128.py 记录图模式。check.py 检查第 0、2、10、20、30、40、50、60 层第一查询行，索引参考计算使用实际查询与键，注意力参考计算使用实际选出的索引。诊断插桩改变时序，不作性能数据。
- kernel.py 测试随机输入的独立 NPU 算子。graph_test.py 则从两个版本读取真实的缓存条件分支，在空闲 NPU 上用合成查找表、同一个批对象先预热两次再捕获并回放。需要先准备上述 clean 副本，运行 `python3 graph_test.py`。它检验缓存刷新，模型质量以整机结果为准。

## 新题及吞吐复测

补丁测试结束后用四机 base.sh 原参数重新启动。将 clean_test.sh 换成 `bash control.sh control`，先跑 holdout.py，再在独立 baseline 子目录执行同一份 bench.sh。两轮均使用 seed 7、8 个 131,072 输入、1,024 输出的固定长度请求，并发上限 8，另有 1 条预热。holdout.py 的数据打乱种子另设为 17292。

在补丁和原版各自的压测结果目录执行 `python3 extract.py`（按实际位置引用脚本）提取关键字段，分别输出到 fixed.perf.json、baseline.perf.json。在放有两份结果的客户端目录执行以下命令，从本机同一份 ShareGPT 文件按相同种子重新构造输入，核对预期延续。periods.py 不向服务发请求。离线运行 performance.py 从两个 JSON 和 periods.json 生成 perf.csv，exact=1 表示全部输出字符与输入周期的自然延续完全相同。压测没有记录服务端逐条输入哈希，周期来自重建。

```bash
PYTHONPATH=${LOCAL_PATH} python3 periods.py
python3 performance.py
```

首次带插桩启动时一台节点出现外部任务占用，Prefill 未能加载权重。另一次临时缩小拓扑的准备也在原机器恢复空闲后取消，两次均未计入任何结果。所有对照和正式数据均使用四机。单卡算子和图单测单列。

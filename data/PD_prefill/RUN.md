# 复现步骤

## 离线核对

本目录执行 `python verify.py` 会重新生成吞吐、逐题配对和失败表，检查每组正式计数、吞吐、服务参数、实测补丁标识及校验记录。只依赖 Python 3.9 以上标准库。若已安装 PyTorch，再执行 `python test_layout.py` 验证 CPU 置换。单卡测试需另在空闲的同版 A3 环境执行 `python3 kernels.py`。压缩包内的 SHA256SUMS 可用于校验原始交付文件，重建表格前核对。

## 四机运行

每台机器单独使用干净工作树，提交固定为 `168f85b3a1d85935da845cef2dd7fdd777329db1`。正式服务需要可用的权重、同一份 ShareGPT 文件及可通信的 NPU 和网卡。原始启动脚本里的主机和数据路径均为测量环境值，迁移时按实际环境修改。不要将两个不同补丁装在同一个工作树。

| 组名 | 启动脚本 | P 补丁 | D 补丁 |
|---|---|---|---|
| fb | 主基线 | 无 | 无 |
| fp | 成对分块 | p.patch | 无 |
| fc | 四路交接及 D 窗口 | all.patch | decode.patch |
| fr | 叠加 P 复用 | all.patch | decode.patch |
| fv | 小分块基线 | 无 | 无 |
| fr2 | 小分块复用 | all.patch | decode.patch |

每组在每台机器的独立运行目录中放置对应 launch.sh。P 节点放 P 补丁，保持表中所列文件名。D 节点只将相应 decode.patch 复制为运行目录中的 all.patch，原始启动脚本用这个名字做反向检查。fp 的 D 端不放补丁。表中 all.patch 只包含 P 端需要的修改。补丁已经包含完整变更，无需再执行根目录里的生成脚本。

在源码根目录对本机补丁先执行 `git apply --check /path/to/file.patch`，再执行 `git apply /path/to/file.patch`。检查 `git apply -R --check /path/to/file.patch`。运行结束停止该组服务，在同一源码根目录执行 `git apply -R /path/to/file.patch` 恢复。D 的两个新文件在运行期为未跟踪文件，交付的 decode.patch 已包含它们。日志中的普通 git diff 未包含这两个文件，另列 all.patch 校验值及反向检查结果。

在运行目录分别执行以下命令，P 和 D 共四个进程，待两端健康后在 P1 再启动路由。fp 在 P1 用 router_launch.sh 启路由，修正了启动时对 P 工作树的检查。该组首次路由未启动，未提交模型请求，见 initial_no_router.log。

```bash
# P0
bash launch.sh prefill 0
# P1
bash launch.sh prefill 1
# D0
bash launch.sh decode 0
# D1
bash launch.sh decode 1
# P1
bash launch.sh router
```

两端需同时匹配四路发送开关。独立实验容器之外的共享实例不适用。fo、fl 为失败记录，fr 在更换种子后也曾显存不足。以上均为实验代码。

## 客户端

在 P1 准备空结果目录。默认主测顺序为 bench.sh、more.sh、repeat.sh、xtra.sh。复制这些脚本以及 qa.py、boundary.py、watch.py，分别用 Bash 运行并将输出写到同名 log。用 `python3 watch.py >load.jsonl` 在服务健康后独立采样。第一次基线中两档 128K 曾使用同名文件，正式 8 条的数据在运行下一档前备份到 x0，16 条结果取 x1 最后一行。备份脚本保留。其他组使用 x1 和 x9，复跑推荐直接用 fc 目录下已区分文件名的脚本。

第二轮使用 fr2 客户端，将其中引用初始目录下 qa.py 的绝对路径替换为本目录中的 qa.py。然后运行 hold.sh 和 seed8.sh，同时准备 fresh.py。x7 和 x8 是不同批次的文件编号，两者随机种子均为 **7**。两组的 init 只用于预热建连。原始 JSON 经精简，保留聚合指标、服务关键参数和原始修改时间，详见各批次目录。详细开关和脚本以各组实际文件为准。

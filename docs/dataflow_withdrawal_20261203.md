# 撤下 4acc7e6 默认改造：性能回归处理

用户确认：“并发相同，4acc7e6本次改造比之前的版本慢”。因此对照是整个 `4acc7e6` 与其父版本 `1150086`，不能只归因于后续 `f3d20ba` 的 Gather 分段。没有前后耗时、完整设备时间线或新现场库身份，以下是源码成本与撤回决策，不给出虚构的时间占比。

## 成本复核

| 4acc7e6 改动 | 减少的工作 | 同时引入或保留的工作 |
|---|---|---|
| 四等级 LUT 重建 | 逐元素 FP32 重建及大量小 BF16 转换 | 整块索引 Muls、Add、FP32→INT32、间接 Gather；重建段 PIPE_V 从每次 4 处增至 19 处。K/V GM 发布量未变。 |
| later-MTP 行压缩 | 满足条件时 CV/merge/store 从 N 行缩为 B 行 | 尾部检查 2 个张量操作、补零/填充 3 个操作；prepare 与 4 次旋转 GEMM 仍处理完整 N 行。减少的计算是否抵消发射成本没有测量。 |
| merge 预取并直接发布 BF16 | 合并连续 split 的 DMA，省独立转换/复制步骤 | 标量 run 规划、核内单 repeat RNE、UB 增加；读取字节并未因 DMA 合并减少，收益依赖实际 split 工作量。 |
| decode score 有效行裁剪 | 减少部分 score 读写/scale | 没有整轮净收益证据；随同一批默认改造一起撤下，避免保留未隔离的组合变量。 |

以 D256、完整 KV256、K+V、两个 AIV 合计为口径：旧最终 RNE 有 2048 次单 repeat 源码调用；LUT 建表转换为 32 次，`f3d20ba` 的分段 Gather 为 1024 次。不能据此说新路径总调用数比旧路径多，更不能把源码调用当硬件指令或耗时。主要变化是工作种类、全量索引处理和同步，而不是简单的调用数量比较。两侧 K/V BF16 的 GM 发布仍为 **256 KiB/tile**；L2 命中和真实 HBM 流量没有设备证据。

## 实际交付

1. q4/q1 共用 decode、C4、C16 的**完整生产源**恢复为 `1150086`；解包和发布端原 RNE 成对恢复。不是重新启用曾发生 UB 故障的大 count Gather。默认生成器同样关闭 LUT 与 score 变换，重新构建不会覆盖回新路径。
2. `candidate`、`baseline`、`native` 强制关闭 `experimental_compact_later_attention` 和 `experimental_merge_prefetch`，覆盖旧 effective config 中的 `true`。保留严格布尔校验；`variant=None` 仅供显式研究。绕过安装入口直接对旧 JSON 调用 `tools.target_cli` 不受这个归一化策略保护。
3. 保留 `1150086` 已有 C4 L1 复用、precise/task/store 优化，保留 `bca8799` Ctrl+C 清理修复。PC、卸载、MTP、PT/clip、量化公式、图模式、预算、设备、端口及 timer 不变。没有新增长度阈值、跨 step BF16 历史副本或生产回读。

`impl.py` 和 `official_math.py` 的研究分支保留，默认路径还有少量 Python 分支、view 和地址检查；本轮未声称整个主机代码逐字回滚。CPU 操作轨迹证明关闭后恢复旧设备计算调用序列与形状，不执行新增尾部谓词/填充或新 merge。

## 证据与边界

亲读启动文档 D.4 完整原始日志与档案 #126/#145/#164/#172；本轮仍是有界 fused reader，不恢复 D.4 失败的整段历史 BF16 展开结构。三份完整源 SHA、默认生成、五个 publisher、旧 helper/冻结 guard/退出修复/计时器，以及原 `1150086` Python forward 对照均有主机回归。后者比较两轮固定 arena、真实 CPU 张量操作顺序/形状、四次 GEMM、输出位值及 live store 内容；AscendC 操作由测试替身承担。

最终联合回归 **385 passed、5 failed、2 skipped**。5 项失败与先前已归档的 PD 配置/历史源码快照失配一致，未放宽门；2 项为本机 C++ 工具链缺失。新增撤回与配置专项合计 85 项通过。默认生成 `--check`、实际启动 plan、完整 reader SHA 和 variant 严格逆变换通过。详情见[验证汇总](../reports/dataflow_withdrawal_20261203/validation.json)。

没有 CANN SDK，未连接真机；CANN 编译、SDK CPU-debug、NPU、图捕获/回放、模型质量及性能均未验收。撤回未证明 LUT 是唯一慢因，也不代表原 q1 故障已获设备复验。此处只确认回到指定的生产计算路径，不能声称吞吐已恢复。

同步当前分支后，保持既有 MemCache 服务和协议配置，在工程目录使用原入口：

```bash
git pull --ff-only && bash scripts/start_node93_oscar.sh
```

前四卡 **0,1,2,3**、TP4、端口 **7878**，PC 和 MemCache 异步卸载继续开启。固定 `git pull --ff-only && bash scripts/install_serve.sh --variant candidate` 也会采用本次撤回后的源与策略，其 PC 等选项仍遵循该入口原设置。

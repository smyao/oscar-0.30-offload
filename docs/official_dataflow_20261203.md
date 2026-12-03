# OSCAR 有界重建与 attention 搬运改造

> 当前状态：用户确认 `4acc7e6` 同并发变慢，整批默认改造已撤下；三份生产 reader 回到 `1150086`，compact/merge-prefetch 默认关闭并清除旧配置残留。以下保留为历史实现与验证记录，不代表当前启用状态。见[撤回决策与验证](dataflow_withdrawal_20261203.md)。

基底：`oscar-new-7-offload` 的 `1150086`。这次按用户要求实施源码对比后的改造；所有结果均为本地主机验证，不新增真机故障档案，不宣称吞吐或模型精度验收。

## 实际启用的改动

| 路径 | 原工作 | 本轮改动与保留条件 |
|---|---|---|
| q4/q1/C4/C16 历史 INT2 | 每个元素执行 FP32 重建并逐段转 BF16 | 每行先算四个原表达式的 BF16 等级，再 Gather 对应位模式。仍是原 FP32 Sub→Mul→BF16 RNE，不改 metadata、clip、PT 或错误域。mode1 保留原路径。 |
| q4/q1 score | 对 16 行执行 DMA 与 scale，随后覆盖 padding | 仅搬运和 scale 实际有效行，后续 softmax 补齐、检查、归约顺序及事件不变。 |
| eager later-MTP attention | 模型保留 N 行，其中仅 B 行有效，attention 仍处理 N 行 | 严格确认原生 later-draft 所有权后，CV/partial/merge/store 只处理前 B 行。完整 N 行 prepare、4 次原形状旋转 GEMM、最终输出与 guard 保留，S 仍由原 N 决定。capture/dummy/prefill/first-draft 等不进入该裁剪。 |
| merge→逆旋转 | 每个非零权重 split 分别 DMA；FP32 merge 写出后再 copy 转 BF16 | 合并最多 8 个连续非零权重 partial 的 DMA，仍按原 split 顺序 Muls→Add。新核保留 FP32 输出，并同时发布最终 BF16，替代后续独立转换/拷贝。零权重行不读取 poison。 |

生产 merge 每次只运行新核或显式旧分支之一；旧新配对只属于功能 probe。N 行逆旋转没有缩成 B 行，避免改变硬件矩阵乘法归约路径。没有去掉原生校验、修改 split 划分或增加跨 step BF16 历史副本。

## 静态收益与新增成本

- 单侧 H64 历史 tile 的最终 BF16 Cast 发射从 256 次变为 4 次；H32 从 128 次变为 2 次。仅此局部减少 64 倍，**不是总解包、attention 或吞吐快 64 倍**。新索引 Muls/Add、同宽 FP32→INT32 Cast、Gather 与建表仍有成本；原 Shift/And/int16→FP32 仍执行。详见[四等级数值及布局证明](official_lut_unpack_20261203.md)。
- score 路径的有效行数为 R 时，原 16 行读/scale 降为 R 行；Cube 的固定 tile、softmax 对齐和其他计算没有消失。GM 请求减少不等于实测 HBM 流量按同样比例下降。
- later-MTP 若原 N=4B，CV/merge/store 的行范围可降至 B；四次旋转仍为 N。为保留非法尾 slot 的错误域新增两个固定缓冲上的谓词操作，并补齐最终 BF16/LSE/status 尾部，不能忽略这些成本。
- merge 只在相邻非零权重行上合并 DMA，不改变字节总量。最多从 8 次输入 DMA/所有权循环变成 1 次，另有 scalar run 规划。UB 从 3712B 增至 11392B/core；无新增 GM arena。保留 FP32 写出与 BF16 读入，省去中间 FP32 读回及单独 copy 发射，不声称全部中转已消除。

## 精度、错误域和源码保护

修改前亲读 D.4 全部原始打点和档案 #126/#145/#148/#164/#172。原大 repeat BF16 Cast 回归没有复活；LUT 仍使用 normal-mask 64/repeat1 `CastRne`。新增索引转换是同宽完全 alias，各 repeat 地址不交叉；其 API 依据和未验证边界单列。

旧 aligned helper、decode/C4/C16 母源、merge、status_guard、PT/精度合同和启动参数不动。三条 reader 及 impl/runtime/variant 的授权差异均能精确逆变换回基底完整字节；没有更新旧 SHA 掩盖其他改动。原 metadata finite/error 覆盖顺序保持，未使用的量化等级即使溢出也不新增错误。MTP 尾部非负非法 slot 和已有 rotation error 均进入原最终 guard。

[源码与启动证据](../reports/official_dataflow_20261203/source_and_launch.json)记录 6 项完整逆变换、11 项冻结文件比对和实际启动计划。新 helper、binding 与 probe 均加入源码签名；新 merge 能力缺失时失败，不静默改走旧内核。

## 验证和部署

[验证汇总](../reports/official_dataflow_20261203/validation.json)保留完整主机结果、已有失败和跳过原因。本地 Unix socket 测试最初被沙箱禁止 `bind`；允许本地 IPC 后，该组 72 项通过。已有的 6 项失败与基底记录相同：5 项历史 PD 配置快照/授权差异失配，以及 legacy-v3 测试带有 official 限定的 `fp32_metadata` 策略；未改配置或放宽旧门使其变绿。[既有失败证据](../reports/decode_task_efficiency_20261202/baseline_failures.json)。

独立重建 oracle 覆盖 524288 个编码组合、327680 个 BF16 边界/特殊值和 606208 个实际选择值。主机 fake-op 测试覆盖固定地址两轮、padding、非法 slot/offset、MTP/GDN/PC/卸载接缝及最终旋转形状；它们不执行 AscendC。新 merge 真 NPU probe 已接入原 official 功能门，要求与冻结 merge 的 FP32/LSE/status 及 native BF16 转换逐位一致，包含 poison、非有限值、舍入边界、canary 和固定地址两轮。

本机没有可用 CANN SDK，C++ 工具链缺 CommandLineTools。**CANN 编译、SDK CPU-debug、目标 NPU、图捕获/回放、模型质量、性能均未验证**。尤其新增 Gather/同址 Cast 的实际指令行为及 BF16 subnormal 行为仍需设备证据；主机 oracle 不能代替这些门。没有连接真机或运行 benchmark，也没有改 timer。

取得本轮代码后，在原 MemCache 服务环境运行原命令：

```bash
bash scripts/start_node93_oscar.sh
```

物理卡 **0,1,2,3**、TP4、端口 **7878**、融合 PD、PC、MemCache 异步卸载和 16384 token 预算保持。`candidate` 统一启用新 reader、`compact_later_attention` 和 `merge_prefetch`，无需另传开关。直启仍仅编译安装及启动，不冒充功能探针；既有中央服务和协议配置保持。固定 `install_serve.sh --variant candidate` 同样启用本轮优化，PC 等参数继续遵循该入口自身的显式选项。

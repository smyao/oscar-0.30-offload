# Q1 PipelineUnpack 越界定位与有界 Gather 候选

> 后续状态：用户确认原 `4acc7e6` 改造同并发变慢，当前默认已撤下整套 LUT 及其发布端，恢复 `1150086` 完整 reader；下文分段 Gather 候选保留为历史记录，当前生产不调用它。没有把尚未复验的故障签为通过。见[完整撤回记录](dataflow_withdrawal_20261203.md)。

## 已定位的现场范围

用户在 node93 的 `bca8799` 运行推理请求时，PID102996、device1 的
`oscar_attention_cv_official_decode_q1_kernel_26` 报 VEC UB read/write out of bounds。
库为 `liboscar_ascend_kernels_5fcc2149a86a795a.so`，SHA256 为
`0253df694006091702d1e0c2fb1c6d929eeffd74d8ebb5e8400e03e43952dc26`；用户确认 manifest 匹配。
Python 后来在 GDN 的 H2D 调用收到错误，不能将异步错误的上报位置当成故障算子。

修正后的设备 PC offset 是 `0x2323b8`。用户用未剥离的 AIV `device.o` 核对三个入口，均得到地址差 `0xc69a8`：

| 入口 | device.o 地址 | 最终 ELF 地址 |
|---|---:|---:|
| decode | `0x157294` | `0x21dc3c` |
| decode_q1 | `0x1580c8` | `0x21ea70` |
| cluster4 | `0x16ca24` | `0x2333cc` |

因此 object PC 为 `0x16ba10`，唯一覆盖的 LOCAL FUNC 是
`AttentionCv<256,1>::PipelineUnpack(TBuf<VECCALC>&, bool)`：起点 `0x16ab68`、长度 3780 (`0xec4`) 字节。
函数内偏移 `0xea8`，距函数末尾 28 字节。
这确认了函数，尚未确认具体 vector 指令；末尾 `PipeBarrier<PIPE_V>` 也可能暴露前面发射的错误。
不能把相邻的 C4 符号、H2D 或 MemCache 端口作为本次已证实根因。

现场参数包括 D256、N3、HQ6、HK1、tasks9、blockDim20、blockTokens2304、blocks795、
sink64、recent256、speculative3、splits1、dequantMode0。这个 launch 每个逻辑工作核至多一项任务，
不支持以同核跨 source 任务切换解释此次故障。

## 本轮生产改动

仅修改 `csrc/kernels/attention_official_lut_unpack.h` 最后的 UINT16 Gather：

- 原来一个 `count=H*256` 调用，改为显式 normal mask128、repeat1、dstRepStride8 的循环。
- source table 与 base 地址固定，只推进 UINT32 索引窗口及 UINT16 输出窗口。
- 保留原最终 PIPE_V 和发布侧 DMA 所有权事件，不新增 UB、GM 或全历史 BF16 副本。
- FP32 Sub→Mul、原 BF16 RNE、metadata 校验及错误顺序、索引生成、mode1、窗口、量化、MTP、PC、卸载、图地址与 timer 均保持。

q1/q4 与 C4/C16 使用同一 helper，因此一起得到这一修正，无输入长度选择、运行异常后回退或新增服务开关。
这是避开大计数发射形式的保守候选；没有故障指令反汇编及目标设备对照，不宣称已证明原 Gather 是唯一根因。

## 地址与位值合同

令 H 为每次重建的历史行数；LUT 索引为 `2*(code*H+row)`，以字节为单位。

| 项目 | H64（decode） | H32（C4/C16） |
|---|---:|---:|
| 原 natural 分配 | 34816 B | 17408 B |
| 最终 BF16 输出 | 32768 B | 16384 B |
| UINT32 索引 | 65536 B | 32768 B |
| scratch 分配 | 2048 B | 1024 B |
| 实际 BF16 LUT | 512 B | 256 B |
| 最大 source byte offset | 510 | 254 |
| 单次读索引 / 写输出 | 512 B / 256 B | 512 B / 256 B |
| Gather 调用次数 | 128 | 64 |

每轮输出基址增加256B、索引基址增加512B，均保持32B对齐；最后一轮刚好到达逻辑输出/索引末端。
LUT 复制 raw UINT16，不解释为 half，不改变 signed zero、subnormal 或 NaN payload。
这些是源代码及主机地址模型的证明，不是硬件访问轨迹或设备 NaN 行为认证。

[CANN A2 Gather 文档](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0092.html)
给出 UINT16、UINT32 字节索引、mask128、repeat1 和以32B为单位的 dstRepStride。
公开文档与现场9.1的具体实现可能存在版本差异；不能用旧文档的 count 限制直接宣称现场 SDK 有同一限制，
也没有证据支持“UINT16 会把地址截成16位”。

## 验证、成本与交付边界

新增主机测试逐段枚举地址覆盖、对齐和 guard，覆盖全部65536种 raw UINT16 位模式。
整份 helper 精确逆变换回 `bca8799` 的 SHA256，限定生产差异只有 Gather 块及说明注释。
已有独立 scalar FP32/BF16 oracle、三族生成器、运行路由和启动回归继续执行。
命令和结果见 `reports/q1_pipeline_unpack_20261203/validation.json`。

本轮 Gather 发射从1次增至H64的128次 / H32的64次，数据量与缓冲容量不变；
这里优先限制单次访存范围，不能声称消除了性能开销或已经更快。
agent 未连接真机，当前主机无 CANN SDK；编译、NPU执行、图回放、模型质量与性能均未验收。

同步本次源码后继续使用 `bash scripts/start_node93_oscar.sh`，前四卡、端口7878、PC与卸载保持原设置；
该入口仍走 candidate 安装/编译，源码签名覆盖本 helper，不复用旧源码签名的库。
固定 `bash scripts/install_serve.sh --variant candidate` 也编译同一 helper；该通用入口原有参数策略未变。
用户只需复验原来失败的请求，先确认推理完成及无同类设备错误，无需重跑性能数据集。

## 档案与 D.4 对照

参照档案 #126/#145 的读写所有权、#164 的有界normal-mask转换、#172 的短输入保护，新增真机记录 #186。
D.4(1) 对应 fused attention 内有界历史重建；(2) 不恢复旧6499.8–6655.1ms的全历史展开结构；
(3) 复用现有缓冲、数值与所有权，只改变 Gather 分段；(4) 单列新增发射成本及尚无设备/速度证据，
不以主机通过覆盖现场故障或吞吐验收。

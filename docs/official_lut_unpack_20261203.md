# Candidate 四等级精确重建

> 当前状态：LUT 已从全部生产 reader 撤下，解包及 BF16 发布端成对恢复 `1150086`；helper/变换仅保留研究与故障追踪。下文是历史设计，不代表当前默认路径。见[撤回决策](dataflow_withdrawal_20261203.md)。

母源为 `1150086` 的 official decode（precise/tasks 已启用）、C4 和 C16。
本次仅替换历史 INT2 的 bounded unpack 及其 BF16 发布转换；原共享 helper、模式 1、错误谓词、task/split/PC/MTP、原 GM 布局和所有权事件保持。

先亲读启动文档 D.4 全部原始日志及档案 #126/#145/#148/#164/#172。
D.4 的旧整段恢复 6499.8–6655.1 ms 只是失败结构的证据，不能算作当前开销比例或优化收益。

## 数值与存储合同

对每行 FP32 metadata `(scale, normalized_zero)`，原实现逐元素计算
`BF16_RNE(FP32(FP32(code - zero) * scale))`，其中 code 属于 0、1、2、3。
新 helper 计算四个完全相同的表达式，再通过 UINT16 Gather 复制被实际使用的 BF16 位模式。
没有改写为 affine bias，没有 FMA，没有 metadata 附加舍入，没有全历史 BF16 缓存。

原 metadata 检查逐字保留：仅在原 `liveKvRows` 范围判断 scale 正值/有限、zero 有限，原错误覆盖顺序保持。
不会检查所有四个等级的有限性：未使用等级可能溢出，不能扩大原错误域。
原 mode1/非法 mode 路径明确调用旧 helper，并执行原发布 Cast。

既有缓冲复用：

| 缓冲 | 本次内容 | 生命周期 |
|---|---|---|
| natural | FP32 metadata `[0,2H)` | 原检查、建表期间 |
| natural | 临时 row base `[2H,3H)` | 生成索引后死亡 |
| natural | 四等级 FP32 `[2H,6H)` | BF16 小表转换后死亡 |
| scratch | `H*8` FP32 广播 | 索引计算后死亡 |
| scratch | `[4,H]` BF16 小表 | Gather 完成前保持 |
| dequant | 原代码 FP32，随后同址 INT32 byte offset | Gather 完成前保持 |
| natural | 最终 `[H,256]` BF16 | 原 MTE3 发布完成前保持 |

H32/H64 的布局均在原分配范围内，额外 UB/GM 容量为 0。
Gather 的三个参数处于独立缓冲；byte offset 为 `2*(code*H+row)`，范围 `[0,8H-2]`，保持自然 row/D 顺序。
C4/C16 原 H32 两段 H16 的交错发布保持。

2026-12-03 用户将 q1 的 UB 越界 PC 定位到 `PipelineUnpack`，具体故障指令仍未知。
末尾 Gather 现改为 normal-mask128、repeat1、dstRepStride8，LUT 基址固定，仅推进输出与索引。
H64/H32 分别为128/64次调用，原数据量和位值保持；不据此声称根因或设备修复已确认。
详见[定位、候选修正与边界](q1_pipeline_unpack_20261203.md)及档案 #186。

## 新旧静态工作量

单侧 K 或 V、单个 H 行 subtile：原最终 BF16 转换处理 `H*256` 个值，新表只转换 `H*4` 个值。
沿用原 normal-mask 64 / repeat1 `CastRne`，因此 H64 的 BF16 发射从 256 次变为 4 次，H32 从 128 次变为 2 次。

这是局部转换的静态数量，不是总算子或吞吐加速比。
新路径增加完整代码张量的索引 Muls/Add、四次 FP32→INT32 Cast、UINT16 Gather、row base 构造和四等级表操作；原 Shift/And/int16→FP32 仍存在。
新增索引 Cast 是同宽完全 alias、各 repeat 不相交；它不是 #164/#172 已禁用的 BF16 大 repeat 转换。
索引和 Gather 的代价可能抵消收益，须以真机完整算子和端到端测量判断。

## API 依据与验证边界

- [CANN Gather](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0092.html)：A2 支持 UINT16，索引是 UINT32 字节偏移，三个 operand 基址 32B 对齐。
- [CANN ArithProgression](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0856.html)：A2 支持 FP32，使用 count32/64、first0、diff2。
- [CANN Cast](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha002/API/ascendcopapi/atlasascendc_api_07_0073.html)：支持 FP32→INT32 CAST_TRUNC；完全重叠且没有跨 repeat 依赖的地址使用符合约束，禁止部分 overlap。这里每个 index 都是精确小整数，无舍入误差。

`tools/validate_official_lut_unpack.py` 采用独立 scalar struct FP32 逐次舍入，与 NumPy FP32 建表比较。通过 524288 个原始 word/plane 组合、327680 个 BF16 RNE 边界/特殊位模式、606208 个实际选择重建值，覆盖 K/V、H32/H64、±0、subnormal、无效 metadata、padded rows、未使用等级溢出。
NaN 的主机规范化仅用于主机 oracle 比较；不据此声称设备 NaN payload 已认证，设备仍使用原 CastRne。

三条生成链均有整源 hash 与精确 inverse，修改任何非授权字节将失败。
本机没有 CANN SDK/bisheng；`/usr/bin/clang++` 也是缺失 CommandLineTools 的 xcrun stub。
本轮不连接 NPU、不测速；CANN 编译、设备完成、图回放、模型质量和性能均未验收。

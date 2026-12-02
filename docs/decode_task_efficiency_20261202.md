# 融合推理：减少空任务和无效行工作（2026-12-02）

基于 `c1f5d5ed7ca9136e9578e3983f789ea142fd5317`，接续[重新定位](fused_pd_reaudit_20261202.md)。本轮修改默认生成的 official q4/q1 decoder 与 aligned store。KV 卸载继续开启；没有调整 split 数、split 区间、FP32 累加顺序、调度、MTP、PC、旋转/PT/clip、启动参数或 timer。没有连接真机、运行性能实验。

## 实际改动

| 路径 | 原工作 | 本轮实现 | 保留的合同 |
|---|---|---|---|
| q4 task metadata | 同一个全局4-token tile逐条DMA、逐条等待 | 一次有界strided DMA读取最多4条128B记录；q1保持逐条 | 全部leader/follower/hole及其顺序；leader不必在tile首位；AIC缓存失效仍在 |
| 合法空KV区间 | 完整acc/stats初始化、Q发布和padding、空归一化 | 保留Q/QR逐lane Cast+ReduceSum检查，直接写原partial/LSE/status | 空history也检查QR；NaN/Inf及有限BF16的ReduceSum溢出仍返回原错误2；lane错误不合并 |
| padding与有界错误任务 | 初始化每lane16个D行和stats，再逐行输出 | 每个有输出的lane只初始化一个常量D行并只读复用 | 原输出地址、单token错误写域、+0/NaN及−inf/NaN LSE；无输出lane仍写status |
| store无效行 | 量化完K/V后才用metadata覆盖错误或丢弃 | 前移既有只读slot/position读取，跳过明确无效行的量化；全无效tile跳K/V DMA和Cast | 合法行原批次Cast、K→V量化顺序、K错误优先、INT2/BF16窗口/tag字节与发布顺序 |

q4每AIV metadata UB从128B变为512B，整核显式UB从158656B变为159040B；q1不增加。task GM布局、ABI和workspace地址不变。若HK导致DMA的uint32 stride字段放不下，使用原int64地址逐行读取到这4个独立UB槽，避免截断；这是表示范围保护，不是按context长度选择数学版本。

store新增2×8个int64、8个bool和1个bool标量局部量（137B有效载荷，不推定编译器放置和对齐），不增加显式UB/GM。binding原本禁止这些输入与输出重叠，所以同一次调用内slot/position可提前读取。错误优先级仍为padding→0、slot越界→1、负position→4，其后才是合法行的量化错误。

## 可以计入的工作量减少

- 完整q4 tile的AIV metadata DMA发射与等待最多4次变1次，记录字节数没有减少。
- D256合法空任务不再向GM发布32×256个BF16 Q，即每任务16KiB；原Q有限性检查仍执行。此为逻辑发布字节，不是实测HBM流量。
- 原padding发布每AIV初始化16×D个FP32 accumulator；现在仅有输出lane初始化D个值，没有改变最终输出写入范围。
- 若later-MTP保留N=4B且仅B行有效，3B无效行不再进入store量化，量化调用数可减少75%。这不等于整个store快75%，更不等于整轮吞吐提升75%；混合tile仍保留原批次DMA/Cast，其他旋转与attention工作也仍在。

任务槽数量、follower状态发布、非空history解包和展开KV→GM→Cube的主链没有减少。不能把本轮改动说成已消除全部反量化开销。

## 数值与所有权保护

亲读D.4完整原始打点及#126/#145/#148/#164/#172。历史6.5秒全历史恢复结构不重启；只处理有界任务和新token写入。

空区间不调用Cube也不新增跨核flag（原空Cube本就不发/等flag）。省掉Q MTE3后，新增V→MTE2依赖保护BF16 query缓冲再次载入；常量行复用在前后保留MTE3→V和MTE3→S依赖。原非空数学函数、跨核flag顺序、LoadQueries、PublishRows、ClipQuantize、Read/WriteRaw/WriteTag和bindings保持字节一致。

两个独立正逆变换严格恢复冻结母源，任何额外源码漂移拒绝通过：

| 源 | 控制SHA256 | 候选SHA256 |
|---|---|---|
| decoder | `5a067267a8cc0cb9ab9de976bb12db2b8671fc0e74738928002ca82dd60e00b8` | `6ac2f91af043214a0ea0477b933a58124e7f16b428e1fd75d558c240879a585b` |
| store | `b9c44ddd1cf6c003173c6470d8596e5d1b8d10d8a51862a22694077d4050e134` | `634bc72ac567653c48c01fc2e4752cfae44014a0b33677502e14a4d547ae8dda` |

decoder再撤销上一轮precise变换，仍严格恢复232b源SHA `817a5cbb…`。没有替换旧冻结hash或放宽精度oracle。旧precise验证器默认拒绝验证当前新候选；显式历史模式仅用于复现其旧配对，不冒称新候选已验证。

## 旋转和merge链的复核结论

现有contiguous projection已是零拷贝。Q桥接还执行padding与有限性检查；merge后的copy是FP32→BF16舍入点；最终copy_validate负责LSE异常清零、+0规范化和有限性错误。bindings还禁止这些缓冲alias。因此未把它们当作可直接删除的中转；融合它们需要单独的数值/ABI实现与设备验证，直接删拷贝会破坏当前合同。冻结merge及原累加次序保持。

## 验证与启动

联合主机回归 **272 passed、6 failed、3 skipped**，见[JUnit](../reports/decode_task_efficiency_20261202/host_suite.xml)。6项失败已在**隔离的原始HEAD快照**同因复现：5项旧配置冻结门未包含既有PD扩展，1项legacy-v3用例仍带official限定的fp32_metadata策略；没有修改这些期望来掩盖失败。见[基底复现](../reports/decode_task_efficiency_20261202/baseline_failures.json)。3项C++检查因本机缺少CommandLineTools跳过。

新增decode专项10项主机检查通过，覆盖寻址/stride、Q/QR错误、lane1独立错误、leader跨global tile、holes、all-padding、taskError与qcount0写域。23病例×两轮×两mode是**验证脚手架配置**，不是执行92次设备核；健康fixture执行32次独立v4主机oracle。配对工具使用实际prepare、相同GM地址的两轮变输入、不同输出poison，逐位检查partial/LSE/status及未写区域，但尚未运行SDK核。详见[专项证据](../reports/decode_task_efficiency_20261202/host_validation.json)。

源码生成检查、严格inverse和diff检查通过。CANN SDK不可用，**CANN编译、官方CPU-debug、NPU、图回放、模型质量及性能均未验证**。主机oracle结果不证明异步DMA时序或模型精度已通过，更不代表已拿到吞吐收益。

默认candidate已生成新q4/q1和store源，原路由直接使用对应算子，无需新开关。核对[主机启动计划](../reports/decode_task_efficiency_20261202/launch_plan.json)：物理卡0/1/2/3、TP4、端口7878、融合PD、PC开启、MemCache开启且load_async=true、token budget16384均保持。

取得本轮代码后，在原服务环境执行：

```bash
bash scripts/start_node93_oscar.sh
```

脚本仍要求已有中央MemCache服务；不改变协议或配置。是否已同步到真机须核对代码/构建签名，不能用本机提交或启动计划冒充现场运行证据。

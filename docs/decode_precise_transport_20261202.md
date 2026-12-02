# q4/q1 精确 BF16 数据发布优化（2026-12-02）

基底为 `oscar-new-7-offload` 的 `53dd817`。用户反馈上一轮 C4 改动在 PD 融合真机验证中没有明显性能差异，本轮针对实际 decode 的重复转换与尾部发布，不将 C4 的条件字节账记作已测收益。

## 范围与数据流

只有 `attention_cv_official_decode.cpp` 的 Q padding、精确 window/current 加载与发布改变。q4 和 later-MTP q1 共用此源，现有 candidate 路由直接使用新产物，无新开关。生成器的 `decode(precise=True)` 为本轮候选；`decode()` 保留完整 `817a5cbb7738e9ad572e39796838cd915a902c98301c452e21caefe6ceaebc22` 控制源。精确 inverse 必须恢复每一个原始字节，退役的 multi-repeat Cast 禁止与本候选组合。

```text
原精确源：BF16 → FP32 检查 → BF16 RNE → 64 行 GM 发布 → Cube
新精确源：BF16 保存在有界 natural UB ────────────────→ GM → Cube
               └→ 原 FP32 检查（原顺序、原 status）
                  非有限检查失败时仍执行原 BF16 RNE
```

- window 的多个物理页/ring run 现在拼入 `naturalBuf[(j+begin)*D]`；FP32 检查从同一 `j*D` 区间读取。此前 run 都复用 UB 开头，只把转换结果拼入 FP32 缓冲，不能直接跳过 Cast 而不修复 BF16 行排列。
- 每次 K 或 V 的 `LoadPrecise` 都先清零整个 BF16 tile，再检查 token/物理地址/tag。坏页、坏 tag、提前退出和对齐尾行均保持 `+0`，不读取毒化的无效窗口内容。
- 原 FP32 Cast、逐行 ReduceSum 与 `physical → tag → finite` 的错误覆盖顺序保留。`preciseNeedsRne` 独立记录本次加载是否出现非有限归约，不替代 `error`，不会被后来的 tag 错误清掉；异常输入继续执行原 CastRne，保留 NaN/Inf 的转换行为。
- 正常有限 BF16 值经 FP32 往返不增加可表示信息。该推导依据 [CANN Cast 文档](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta1/API/ascendcopapi/atlasascendc_api_07_0073.html) 的 BF16/FP32 表示与 RINT 规则；主机位模式测试不替代设备 subnormal/NaN 指令验证。
- 精确发布限制为每个 64 行 producer 的 `ceil(live/16)*16` 行。所有 producer 的区间恰好覆盖 Cube 原 `TailColumns`，对齐零行仍写入；从不删去 Cube 会读取的行。D256、current 仅1或4行时，该 tile 的 K+V 发布为16KiB，原为64KiB。这只是逻辑 GM 字节数，不是实测 HBM 或吞吐收益。
- Q 无效补齐行用 uint16 零直接构造 BF16 `+0`，保留逐任务初始化及所有权屏障；不引入跨任务或跨 replay 的“只初始化一次”假设。

## 不变项与所有权

INT2 读取/FP32 metadata/解包/重建/RNE、QK/PV 形状和计算顺序、FP32 softmax/LSE/merge、source 分片与任务调度均不变。C4/C16、store、旋转/PT/clip、PC/GDN/checkpoint、MemCache、MTP 状态和服务 argv/timer 没有修改。

不新增 UB/GM 分配，复用现有 `naturalBuf`，只有一个每次加载重置的标量状态。原 `PublishKv` 和 history pipeline 保持逐字不变。精确发布末尾的 `MTE3_V` 与下一次 natural UB 的 Vector 清零、`V_MTE2` 形成 `MTE3 读 → Vector 覆写 → MTE2 写` 链；每个 window run 原有 `MTE2_V`、`V_MTE2`、`S_MTE2` 保留。跨核 flags 完全不变。

档案依据：#126 防有效 Q 后的 padding 覆写；#145 防 MTE3/MTE2 对同一 UB 并行覆写；#148 不以局部优化代替模型质量；#164 保留正常 mask 的有界 Cast；#172 不重新引入退役 decode 批量 Cast，也不按输入长度切换版本。

D.4 四问：本轮作用于有界融合 FIA 的精确源发布；不恢复旧6499.8–6655.1ms全历史展开；通过保留 BF16 行和限制无消费者尾部发布减少固定工作；不改变工作区容量、数学与状态合同，未声明实测提速。

## 验证与交付边界

源身份门保留完整旧 SHA，并检查新变换可逆、未改方法/flags、实际 q4/q1 路由与参数。独立审查已穷举1–256行尾部发布覆盖并检查跨 run 偏移、坏 tag/物理页、异常标记重置与 DMA 链。具体主机和配对脚手架结果见 `reports/decode_precise_transport_20261202/validation.json`。

本轮组合主机回归为148 passed、5 failed、1 skipped。5项失败均是改造前已有的 PD 配置与旧冻结检查不一致，已用 HEAD 测试对本轮未修改的配置文件复现；没有放宽原 hash 或期望配置。新增专项为13 passed、1 skipped；跳过的是生成脚手架的主机 C++ 语法检查，原因是 Xcode Command Line Tools 不可用。

`tools/validate_decode_precise.py` 提供18个 q4/q1 配对病例，两轮复用同一 GM 地址并改变内容和位置，覆盖页/ring 边界、NaN/Inf、有限值归约溢出、错误覆盖顺序和毒化无效行。脚手架先检查实际 prepare 任务对输出的唯一完整覆盖，再以不同 poison 比较控制/候选的全部 partial/LSE/status，并保留独立 oracle 与越界保护。该脚手架已生成并完成主机测试，尚未执行 SDK CPU-debug；SDK 环境可用以下命令验证，不连接设备、不采集性能：

```bash
python3 -m tools.validate_decode_precise run \
  --output /tmp/oscar-decode-precise-cpu \
  --sdk /usr/local/Ascend/cann-9.1.0 --mode 0 --mode 1
```

本机没有 CANN SDK、CPU-debug 库、Lima 或可用的 Ascend 编译器。本轮没有连接真机、没有运行设备/模型或测速；CANN 编译、真实 DMA 时序、NPU 数值、graph、模型质量、吞吐均未认证。主机检查通过不能承诺“绝无逻辑 bug”。

现有构建签名包含整个 `csrc`，会识别新内核；直启确实使用本轮产物，而不是只更新 probe。融合启动保持：

```bash
bash scripts/start_node93_oscar.sh
```

仍为物理0–3卡、TP4、端口7878、PC与MemCache卸载开启，`load_async=true`，无 `--pd-role`。中央服务沿用现有实例与协议，不新建或重配。直启会编译安装，但不执行测试，不构成设备验收证据。

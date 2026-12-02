# 融合推理无明显收益：重新定位（2026-12-02）

本地基底 `c1f5d5e`，工作区生产代码未修改，KV卸载仍开启。用户反馈改造后性能没有相应改善；本轮没有收到该次真机提交号和前后数值，不能把源码推导当作当前设备瓶颈的实测定论。上轮 GitCode 推送失败，因此现场版本仍需用已有构建记录核对。没有连接真机、修改 timer 或重新运行 benchmark。

## 1. 上一轮优化的覆盖面确实太小

`attention_cv_official_decode.cpp:398/463` 的变化主要作用于 source1 精确窗口和 source2 current；source0 的 `HistoryVectorTask/PrefetchKeys/PrefetchValues/PipelinePublishKv` 解包、FP32重建、BF16转换和GM发布仍保留。Q padding零值生成也减少了转换，但没有减少任务数或Q发布字节。

以每卡Hq6/Hkv1、D256、20个Cube、sink64/recent256、完整q4每请求4行、固定N=4B且current未被native抑制为条件，直接调用当前 `WorkspaceGeometry.splits_for_tokens` 得到以下静态账。每个精确源按原prepare均分S；历史每split按256行发布，旧精确源按64行发布，新精确源按16行发布。每行K+V为1024B。

| cached context | B | S | 历史发布 MiB | 精确发布 MiB（旧→新） | 全部KV发布减少 |
|---|---:|---:|---:|---:|---:|
| 32768 | 8 | 10 | 260 | 7→3 | 1.498% |
| 32768 | 16 | 5 | 520 | 9→6 | 0.567% |
| 32768 | 28 | 4 | 896 | 21→10.5 | 1.145% |
| 65536 | 8 | 10 | 520 | 7→3 | 0.759% |
| 65536 | 16 | 5 | 1040 | 9→6 | 0.286% |
| 65536 | 28 | 4 | 1792 | 21→10.5 | 0.579% |

分母是**单rank、单FULL层、单次q4的逻辑GM发布字节**，不是HBM流量、算子时间或吞吐收益。也没有量化省掉Cast指令的时间。两者都不能由字节占比直接推出；不过上一轮未减少占大多数的数据展开，足以说明不应预期它单独带来明显整轮收益。完整假设、公式及当前源码SHA见 `reports/fused_pd_reaudit_20261202/static_workload.json`。

前一轮C4 B1驻留只减少C4的可能重复B装载；不减少其AIV解包与发布，不覆盖q4/q1或C16。旧GM-B读取可能已命中L2，因此源码装载次数减少也不等于同幅度HBM减少。

## 2. 新确认的任务成本：旧planner与decode owner不一致

`runtime.py:115` 的split planner仍用 `query_tile=floor(128/GQA)`；GQA6时为21。实际decode的 `OwnerTile` 为4或1，见 `attention_cv_official_decode.cpp:150`。`attention_official_tasks.cpp:141` 为三个source统一生成S份任务，而current每请求往往仅4行或1行。

上述完整q4示例：

| B | N | S | task槽 | leader任务（含空） | follower status槽 | 空current leader |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 32 | 10 | 960 | 240 | 720 | 48 |
| 16 | 64 | 5 | 960 | 240 | 720 | 16 |
| 28 | 112 | 4 | 1344 | 336 | 1008 | 0 |

不能把960个槽都称为960次完整attention。`Process:161` 对follower只发status；但 `qcount>0, kvbegin==kvend` 的空任务仍进入 `VectorTask:632`，执行acc/stats初始化、`LoadQueries`、归一化循环及partial/LSE/status发布。非空精确任务也重复读Q、初始化和短Cube操作。`merge_lse.cpp:77` 对每个非零权重split逐次搬入D维partial并按原顺序相加，零权重会跳过partial DMA，但仍保留LSE扫描及归一化处理。

later-MTP的额外padding更值得关注：当前原生Ascend proposer在 `input_batch_size=num_input_tokens` 下保留N，metadata虽设实际B行、qlen1，输入仍可为4B；`compact_later_mtp.py:26` 对N<1024不收缩。在这些形状下q1的720/720/1008个尾槽是 `PublishEmpty`，不是q4的轻量follower。其输出零值、-inf LSE和status有真实消费者，不能直接丢掉。

这是确定存在的冗余工作，不代表已测出其占用毫秒数。混合batch分区保留父 `cv_shape_tokens`，可能选择S1；不能由Running峰值或客户端BS直接断定现场S。

## 3. 融合和MTP仍有未覆盖路径

`cv_dispatch.py:163/174/181` 分别选择later q1、短q4和长C16，其余可走C4/C1。`mixed_decode_split.py:31/112` 只对合格eager混合batch分区，短前缀和长后缀是串行的两次完整FULL forward。current-only路径还会用native FIA。这些路径并不都受q4/q1精确发布优化影响。

`official_math.py:47` 每次FULL forward仍有Q/K/V三次matmul、K BF16中心化和Q校验；`:90` 在merge后仍有BF16 copy、第四次逆旋转matmul和最终校验。store已复用旋转KV，不能再计一遍K/V旋转。MTP3还会执行首draft及两次后续draft；draft仅运行MTP模型层，并非将整个主模型重复三次。此前PD_STEP_STATS的纯decode百分比是主步计数，不能当时间占比或attention调用占比。

官方SGLang缓存对应固定提交 `218d3ff3036ea4cae54da66e388e2737c072503d`。其 [decode kernel](https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L915) 在program内解包后直接dot；本地Ascend仍有Vector→GM→Cube数据交接，不能把CUDA实现的局部数据生命周期直接当A2的无GM接口。官方BF16 metadata取舍和部分spec场景限制也不能覆盖本地FP32 metadata、MTP3、PC状态合同。

## 4. 卸载开销要单独核算，不能凭同步点归因

`load_async=true` 将恢复放入每rank单一IO线程，可与其他ready请求重叠；该命中请求仍必须等全TP完成。manifest RPC、对象完整性/尺寸校验、传输锁及串行分批没有因此消失。每个非空主步还会克隆2个小计数张量，align为3个，并记录event。保存发布仍有生产者event等待和PUT。

但原生AscendStore也有event等待和发送队列join，因此这些等待并非全部OSCAR独有。恢复直接写固定原池地址，没有发现本地新增全KV CPU中转或逐次pin/register。当前日志没有这些成本的设备或关键路径占比，不能据此关闭卸载或删去一致性检查。

## 5. 改进次序与精度边界

1. **先压缩任务执行开销，保留原split区间。** 合并任务管理/重复Q处理、为健康空区间建立等价发布路径、缩小明确padding的初始化工作。必须保留Q有限性检查、原错误覆盖顺序、每个partial/status槽唯一写者和图地址；直接跳过空任务会留下旧数据或掩盖错误。
2. **检查later-MTP padding与固定操作。** 先区分原生继承开销和OSCAR附加量化/旋转/任务开销；在设备上提前识别明确无效slot可避免其量化。不能从解析失败推断discard，不能未经原生shape/通信合同验证就把N改成B。
3. **覆盖所有FULL路径的旋转、merge搬运及最终输出链。** 有界批量读取partial可以保持原s累加顺序；原冻结merge需独立候选，不能照搬tree reduce改变FP32求和顺序。融合旋转也必须保持BF16中心化/舍入与原校验优先级。
4. **再评估owner一致的split planner或source专用split。** 它能减少短窗口/current的拆分，但会改变FP32归约分组，不属于无数值影响的参数修正，需独立精度门和完整相关路径验证。不能现在直接降低S宣称已优化。

不继续把精确源的小块搬运作为主收益来源，也不重启已记录回退的全NZ publisher。当前没有证据把任一候选称为本次真机主要瓶颈；旧10/19计时对应不同提交，不能套其百分比到当前版本。

已有现场证据优先：提交号、`build/ascendc/oscar_build_signature.json` 中decode SHA（应为 `5a067267a8cc0cb9ab9de976bb12db2b8671fc0e74738928002ca82dd60e00b8`）、既有 `attention_dispatched` 的cv_operator/source_splits，以及已有本轮profile的kernel/整步时间。加载器检查产物与csrc签名，构建身份和实际路由仍需同时匹配。不要求重新跑完整AISBench。

档案关联：#126/#145要求padding和DMA所有权完备；#148禁止局部结果冒充模型收益；#164/#172禁止复活已有回归的decode批量Cast或用长度特判保性能。本轮仅分析和记录，未新开生产优化或修改冻结合同。

# OSCAR PD 分离（MemCache）

从 `oscar-new-7-offload` / `b18f7e0` 增加显式 P/D 角色、完整状态交接和 OpenAI HTTP 代理。不传 `--pd-role` 时保持原来的融合服务和卸载策略。只改外部插件及入口；原生参考树、CANN、PT/clip/旋转、q4/q1/C4/C16、MTP3、图模式、16384 预算与 timer 不改。

档案依据：#27/#77/#78（外部接缝与轻量加载）；#34/#36/#37–49（容量、页所有权与提交状态）；#94/#125（错误可见）；#127/#128（none/align 物理页）；#157/#163（真实 prefill 与 MTP 已提交 GDN 游标）；#171（共享页生命周期）；#172/#174（保护计算实现）；#182/#183（外部 prefix 语义和缺失索引查询）。本地测试不是新真机记录。

只读原生依据：`references/vllm-ascend/.../kv_p2p/mooncake_connector.py` 的 `_state_prefill_token_count` / `_truncate_request_for_prefill` / `request_finished`；`references/vllm/vllm/v1/core/sched/scheduler.py` 的 `_free_request` / `has_finished_requests` / `_update_from_kv_xfer_finished`；Ascend `model_runner_v1.py` 的 `handle_preemptions`、postprocess 与空步执行顺序。

## 交接流程

1. 代理将原始请求发给 P，指定 `do_remote_decode=true`、`max_tokens=1`，禁用 P 的 streaming/stop/EOS 提前终止；用户采样参数留给 D。
2. 外部 `Scheduler.add_request` hook 在原生 prefix 查找之前把 P 的 tokenized prompt 截为 N−1，同时截断 token 列表和完整 block hashes。原生 chunked prefill/APC/MTP 继续工作。P 产生的一个采样结果丢弃。
3. P 完成后返回含 nonce、原始完整 prompt 摘要和 namespace 的 `kv_transfer_params`，并通过原生 `delay_free_blocks=True` 保留源页。下一 worker 步（包括最后空步）在请求移除/页复用前，按 worker 确认的提交游标保存 packed/metadata、window K/V/tags、canonical GDN conv/SSM。末尾半页保存完整物理页，读取范围受已提交 token 约束。
4. 每 rank 保存成功后报告 `finished_sending` 和交接回执。原生聚合器收齐全部 TP；scheduler 验证完整 payload、发布 manifest，再释放源 HBM 页。缺 rank、提交位置错误或 SDK 失败不发布。
5. 代理把凭据随**未改变的原始请求**交给 D。D 验证完整 prompt tokenization/cache salt 及模型/PT/math/layout/TP namespace。manifest 尚未发布时限频等待；超过 `kv_offload.timeout_seconds` 明确报错，不转为普通 prefix miss 重算长 prompt。
6. D 分配物理页后进入原生 `WAITING_FOR_REMOTE_KVS`，复用异步恢复线程和新页清零 event。所有 TP 完成前不得 forward；实际准入时先重置 GDN/MTP 游标，再计算原始最后一个 prompt token，生成全部用户输出。

这是原生混合模型的 h(N−1) → h(N) 边界，避免 GDN 重复推进。N=1 显式声明 0 个可复用 token，不传输不存在的状态，D 正常计算该 token；未增加按长度选择内核/数学版本的策略。

PD 使用独立索引，不要求对齐 prefix 命中；none/align 均支持。若本地命中已覆盖 N−1，可使用原生已验证状态。D 后续抢占继续使用原有私有 swap。

## 生命周期和成本

- P 的源页保留至全部保存回执；D 取消时目标页仍由原生持有至全 TP receive completion，不提前回收 DMA 地址。请求、等待和匹配记录在完成/取消时清理。
- P 失败/取消不返回有效交接；HTTP 客户端断开会关闭上游连接；P 失败或缺凭据时代理不调用 D。
- 交接 payload 是独立、不可变的 MemCache 缓存对象，由存储水位驱逐回收，不在 D 读完后删除，也没有长期 lease。客户端不再提交 D、进程崩溃或取消后，已写缓存可能驻留到驱逐。已发布 payload 被驱逐会明确失败。
- 每次交接有一次完整压缩状态保存和恢复，存在网络、DRAM、同步和 host manifest 成本；没有全历史 BF16 物化，不承诺吞吐提升。
- N−1 边界可能改变与融合运行的分块舍入轨迹；字节恢复正确不等于模型输出逐位等价或质量通过。

## 部署

两实例必须连接同一可达 MemCache，使用相同模型/PT、OSCAR 数值配置、TP 数及 none/align 布局。`KV_OFFLOAD_READY namespace=...` 应一致。沿用已配置 SDK；SDK 本机服务/地址配置须能同时容纳所选实例。项目不启动或修改中央服务。

已配置 node93 环境时，同机前后各四卡示例，在三个终端依次启动，先完成 P 的安装/编译：

```bash
# P：0–3 卡，7878，沿用 node93 的 APC 开启默认值
bash scripts/start_node93_oscar.sh --pd-role prefill --port 7878

# D：4–7 卡，显式使用不同 HTTP 端口
bash scripts/start_node93_oscar.sh --pd-role decode --rear-cards --port 7880

# 标准库代理；客户端访问代理地址
python3 -m tools.pd_proxy --prefill-url http://127.0.0.1:7878 \
  --decode-url http://127.0.0.1:7880 --host 0.0.0.0 --port 8989
```

跨机器部署时各自可保留前四卡/7878，代理填写实际 P/D 地址。两侧复用同一 PT，并满足已有 namespace 的模型文件身份要求，不能分别生成不同旋转后强行兼容。

固定直启入口已接通：`bash scripts/install_serve.sh --variant candidate --pd-role prefill` 或 `--pd-role decode`；同机 D 叠加 `--rear-cards --port 7880`，需要 APC 时两侧都传 `--enable-prefix-caching`。不指定角色的固定 candidate 命令保持融合运行。`install_probe_serve.sh` 也接受 `--pd-role`，现有 probe 验证本实例算子/卸载/服务，不冒充跨实例 PD 验收。

只读计划：

```bash
python3 -m tools.install_serve --variant candidate --pd-role prefill --plan
python3 -m tools.install_serve --variant candidate --pd-role decode --rear-cards --port 7880 --plan
```

`tools/serving_variants.py` 统一处理角色和端口。服务实际收到专用 connector、`kv_producer`/`kv_consumer`、对应 `pd_role` 和 `load_async=true`。baseline/native variant、显式关闭卸载、非法角色/端口与 PD 冲突时拒绝。

代理支持文本 `/v1/completions`、`/v1/chat/completions` 和 SSE，n=best_of=1；`/health` 检查两侧，`/v1/models` 转发 D。完整 prompt logprobs、批量 prompt、MM/embedding、LoRA、可追加输入的 streaming session 暂不支持且明确报错；HTTP streaming 输出正常支持。高级工具调用/chat 模板未取得现场验证。代理是一对 P/D 的路由器，没有多实例负载均衡或生产网关的认证管理。

## 验证

新增测试覆盖独立实例、TP1/TP4、none/align、完整/半页 FULL/GDN 字节、原生最后空步/延迟释放/异步完成/游标重置、全 TP 屏障、错误提交位置/ticket/提示词、损坏或被驱逐 payload、超时、取消、N=1、启动配置、真实本机 HTTP/SSE/断连。

最终命令、结果和文件指纹见 `reports/pd_separation_20261119/host_validation.json`。既有卸载、prefix、插件、真实 prefill 状态和固定入口回归一并执行，没有放宽断言或冻结 hash 门。

未连接真机、未运行性能实验；真实 SDK/NPU 跨实例传输、模型 PD 生成、图回放、质量和吞吐仍待设备验收。本机 HTTP stub 与 CPU tensor 证据不升级这些状态。

## 2026-11-19 用户现场反馈与日志消噪

用户随后提供 P 的同一请求、同一 29952-token `KV_OFFLOAD_PREFIX_HIT` 重复行和 D 的运行片段。D 原始附件按字节保存在 `reports/pd_feedback_20261119/decode_user.log`，哈希与逐请求/采样统计见同目录 `analysis.json`。此处是用户现场证据，不是 agent 连接设备或运行评测。

- D 共出现 15 个唯一 `kind=pd` 恢复请求，其中前 14 个都有 TP0–3；最后一个在片段末尾只有 TP0/2/3，不能据此判定 TP1 失败。日志有首次调度、持续生成及 aclgraph replay，证明片段中的交接后解码链路已实际运行；流式 HTTP 200 不等于完整响应结束，不据此宣称整轮、质量或性能验收通过。
- 11:07:13–11:08:53 的 11 次采样都是 Running 1–2、Waiting 1、Deferred 1，KV 使用率 3.4%–7.3%，D 总生成吞吐 44.0–74.1 tokens/s。原生 `v1/metrics/loggers.py` 的 Waiting 已包含 Deferred，所以普通 waiting 在这些采样点为 0。末次 2100 个有效主模型步中 2086 个为纯 decode（99.33%），这是步数比例，不能解释为耗时或利用率。
- AISBench 最大 BS=26 是客户端整个 P→交接→D 请求生命周期的在途上限。代理使用 `ThreadingHTTPServer`，不同请求可跨阶段并行；当前仓库默认 `max_num_seqs=128`，无 D=2 的固定门，但片段缺少完整现场 argv。低 Running、低 KV 占用且普通 waiting 为 0，更符合 D 的到达/就绪供给不足。P 同步保存、D 每 rank 单线程恢复队列及 transport 读锁是明确的串行成本；没有阶段耗时，不能将其中任意一项定为现场唯一瓶颈。客户端实际发压、P 排队/prefill/恢复/保存和 D 等待 manifest/恢复各自的贡献尚不能分离。

参照档案 #183 的“控制路径重复日志不等于实际传输”边界，本轮移除 connector 两处查询阶段的 `KV_OFFLOAD_PREFIX_HIT` 打印。原生 scheduler 在成功分配前可以重试匹配，因此同请求重复 HIT 不是重复 DMA 的证据。保留每请求一次的 `PREFIX_CACHE_REQUEST`、真实保存/恢复及所有错误；查询与传输行为不变。服务 probe 改为以完整四 rank `kind=prefix` 恢复为必要证据，旧 HIT 仅保留为可选报告字段，单 HIT 或缺任意 rank 均不能通过。

本地主机回归 47 项通过（prefix lookup、服务 probe、请求级命中统计），命令和结果见 `analysis.json`。未改调度、并发、启动配置、CANN/PT/数值或 timer；移除打印不等于已经解决 D 的低并发，也没有本轮修改后的现场速度证据。

## 2026-11-20 P 侧暖前缀异步准入卡住修复

用户确认新日志末尾持续卡住：P有26条waiting、0条running、KV占用0%；D收到此前20次交接后排空。两份原始日志与哈希保存在 `reports/pd_prefill_stall_20261120/`，档案 #184 区分现场事实、源码结论和主机复现。

此前只检查主线Scheduler不足以覆盖实际P执行路径。Ascend的 `patch_balance_schedule` 在导入时替换Scheduler；vLLM0.23下P的 `kv_producer` 角色启用原生禁抢占策略，因此即使balance关闭也执行BalanceScheduler自己的schedule副本。该副本缺少主线已有的异步接收保护：外部prefix命中先设置 `num_new_tokens=0`，随后进入Mamba splitter，结果仍为0便直接 `break`，尚未执行页分配或恢复派发。这准确产生无Running、无页占用、无Deferred且队首不断重试的状态；它也解释旧的同request PREFIX_HIT刷屏。D默认委托主线，不会触发这个P专属选择条件。

外部插件对已加载或随后导入的该模块安装精确的函数内存修复，仅把WAITING分支条件补为 `self.need_mamba_block_aligned_split and not load_kv_async`。保留0-token异步分配、源页生命周期、全TP完成屏障和恢复后的真正计算；RUNNING/普通prefill对齐及原生P禁抢占策略不变。修复保留原函数globals、默认参数、签名和 `super()` 所需的类闭包；已有正确guard的版本保持原样，无法识别的代码结构明确报错。原生源码文件与CANN产物不改，也不改kv_role、PC、MTP、16384预算、128并发上限或timer。

固定candidate和node93入口自动安装，无新增启动参数。更新代码并重启P后，受影响版本应在启动时打印一次：

```text
[oscar] ASYNC_PREFIX_ADMISSION_FIX scheduler=BalanceScheduler zero_compute_receive=enabled native_files=unchanged
```

214项主机回归通过：执行真实Ascend方法，覆盖冷请求正常推进、原始暖命中26条队列卡住、修复后的零计算异步分配、完成前不forward及恢复后续算，并验证主线委托、加载/卸载和既有PD生命周期。与已有request-window schedule hook不能组合的安装顺序均明确报冲突，不静默漏装；当前candidate未启用该实验开关。最终命令与结果见 `reports/pd_prefill_stall_20261120/host_validation.json`。准入测试的allocator spy隔离了状态机，不证明任意物理容量下26条请求都能同时驻留。agent未连接真机或测速；这是已复现代码缺陷的修复，现场恢复与模型质量/性能仍需真实运行证据。P同步保存、控制查询锁耦合等吞吐成本仍存在，不能将本次进度修复写成吞吐验收通过。

### 独立的容量准入缺口（未修复，非本次零占用根因）

同一Ascend副本还缺少主线WAITING分配的 `full_sequence_must_fit`、`reserved_blocks` 和 `_inflight_prefills` 登记。用真实KVCacheManager、AscendMambaManager和2304/768四组布局，在**合成651页池（650可用，非现场配置）**上复现：26条33945-token请求各恢复29952-token prefix、各占25页，池耗尽后连续5轮全部无法分配3072-token续块；P禁抢占使该状态不能靠抢占解除。复现代码与结果见同目录 `capacity_reproduction.py` / `capacity_reproduction.json`。

本轮仅补零计算异步接收guard，未改变既有容量策略；这一缺口在高占用时仍可能形成第二种停滞，不能宣称本轮消除了所有PD挂起。现场末尾KV为0且缺少实际池页数，不符合该容量反例，不能据此认定现场BS26容量不足。容量保护应单独覆盖恢复中、运行中、完成/取消和混合冷暖请求的预留生命周期，不能通过固定降低并发或仅增加单个kwargs冒充完整修复。

## 2026-11-20 P 单步预算调整为 24576

用户新日志已出现3个外部prefix请求的四rank完整恢复，随后P继续调度并发布交接；D在03:37:40达到Running26、Waiting0、KV88.8%、生成328.1 tokens/s，已越过#184的零占用停滞。P冷请求阶段仍为Running2–4、Waiting19–22、KV10.5%–16.1%；暖命中后Running最高9、Waiting归零。P与D的片段范围不同，不能用两侧记录数量差判丢请求，也不能将后段低Running直接判为挂起。原始附件、哈希与逐条采样见 `reports/pd_prefill_budget_20261120/analysis.json`。

按用户本轮“prefill可以适当调大”的授权，仅为PD的P增加默认单步token预算：`16384 → 24576`（+50%）。这项明确授权覆盖此前仅P的16K冻结值；D和融合入口仍为16384，max_num_seqs仍为128。对日志中33703–34263-token冷prompt，忽略混排/对齐时最少切块数由3变2，24576与32768在此都至少需要2块，因此先选较小增幅。实际步数由原生调度、Mamba对齐和共享预算决定，不能据此宣称吞吐提高50%。这不是输入长度阈值策略，所有P请求使用同一个固定预算。

默认启动命令不变：

```bash
bash scripts/start_node93_oscar.sh --pd-role prefill --port 7878
```

`configs/target.json` 新增 `pd_prefill_max_num_batched_tokens=24576`，由 `tools/serving_variants.py` 仅在prefill角色选择；实际服务argv、effective-target、OSCAR workspace使用同一个有效预算。固定candidate、node93与probe入口共用该策略，`PERF_RUNTIME_CONFIG.max_num_batched_tokens` 应显示24576。自定义配置没有该角色字段时保留其原预算；D/融合忽略该角色字段；显式native-token-budget仍省略预算参数。

如需显式保留此前16K设置，可在P命令追加 `--prefill-token-budget 16384`；该选项覆盖角色配置，仅允许P，不能与native-token-budget混用。非法值直接报错。

此次不改内核/PT/精度策略、图模式、MTP、PC、设备/端口、客户端BS或timer。OSCAR工作区随预算增大并在原生KV profiling前分配，原生激活也可能增加；KV占用不代表总HBM余量。此前独立容量预留缺口仍未修复，增大预算不构成修复。163项本地启动配置和相关主机回归通过，记录见 `reports/pd_prefill_budget_20261120/host_validation.json`；未连接设备或启动测速，24K的实际内存及性能效果尚未验证。

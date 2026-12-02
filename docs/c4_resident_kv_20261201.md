# C4 展开 KV 的 L1 复用（2026-12-01）

本轮按用户要求减少展开 KV 的中转，修改基底为 `oscar-new-7-offload` 的 `f5bb116`。实现接入已有 candidate 的 `attention_cv_official_cluster4_out`；q4/q1 decode、C16、解包与反量化、KV 存储/卸载、prefix checkpoint、GDN/MTP、PT、timer 和服务参数没有修改。

## 数据流与范围

原 C4 的 AIV 每轮只展开一次 KV256，但 Cube 对同一 K/V 分别调用四次独立的 GM-B Matmul，没有显式的跨调用驻留契约。新实现让 K、V 各占一个独立 128 KiB B1 缓冲，使用现有 C16 的 ND2NZ、外部 B1 和事件接口，四个 query tile 复用这两份数据：

```text
INT2/FP32 metadata → AIV 按原顺序重建 FP32 → 原 BF16 Cast → 固定 GM tile
                                                             │
                        KvReady 后：K → L1 K（128 KiB）       │
                        P0 ready 后：V → L1 V（128 KiB）      │
                                                             ▼
         QK0 → QK1 → PV0 → QK2 → PV1 → QK3 → PV2 → PV3
          K     K     V     K     V     K     V     V
```

每轮源码显式执行一次 K、一次 V 的 GM→L1 DataCopy，总计 256 KiB。若旧 SDK 为每次独立消费完整重装 B，条件账为 1 MiB→256 KiB；当前未测旧 SDK 的实际搬运，不能将该条件账写成已测 75% 带宽节省或吞吐提升。AIV→GM 的一次发布仍存在；没有引入跨 decode step 的 BF16 历史副本。q4/q1 每 tile 原本只有一次 QK/PV，C16 已有显式 B1 复用，本轮不重复修改或计入它们的收益。

## 保持的边界

- 使用一个 MatmulImpl，K/V 为两个独立 TBuf；不依赖大 LocalTensor 切片长度约定。编译期强制 `shareL1Size + 256 KiB <= 512 KiB`，以及原 `baseM/N/K = 64/64/128`；不适配的 SDK 直接编译失败。
- 新轮 K 等待 `KvReady`；V 等待首个 P，保留原八次 QK/PV 顺序、两个 score 槽、FP32 atomic 累加以及全部跨核 flags。每次装载保留 `MTE1_MTE2` 覆盖保护和 `MTE2_MTE1` 消费保护。
- `CubeTask`、`VectorTask`、`VectorCluster`、Softmax、Unpack 等原函数逐字保留。C1/precise/current 的 Matmul 装载实现改为显式 B1，每次调用仍加载一次，需纳入数值验证；不能据函数主体未改宣称 C1 的实现完全没变。
- 原 232b C4 SHA 仍固定为 `5069fa48b89a72d78b269b42c50be833007dd24e3bd05eceda0a62ceec722858`。生成器 `cluster(4, optimize=False)` 保留控制源；新 transform 的精确 inverse 必须恢复该 SHA，拒绝其他改动。旧 aligned 母源和 FE0 guard 不改。

档案依据为 #126/#129/#145/#148/#164/#172 及启动文档 D.4 完整日志。D.4 四问：本轮作用于有界融合 FIA 内的 Cube B 装载；规避旧全历史恢复 6499.8–6655.1 ms 的结构；用固定 tile 驻留复用保持数学和所有权；只减少可能的重复装载，不宣称消除全部中转或已有端到端提速。

## 验证与实际限制

主机回归检查生成一致性、逆变换 SHA、原数值函数/flags、SDK 容量门、candidate 路由和启动参数。配对脚手架 `tools.validate_cluster4_l1` 固定控制源，在同一 GM 地址顺序执行两臂、以不同 poison 重置输出，并逐字节比较 partial/LSE/status/stats，再验证原冻结 v4 oracle。六个 fixture 覆盖 KV256 多轮、物理页边界、尾 C1、双 KV 头、第二轮 metadata 故障、第四个 member 的 QR 故障和全遮罩 history。正常与异常输入的主机 fixture 检查不等于运行 AscendC 内核。

本机缺 CANN SDK、Lima 和可用 Xcode 编译器，**CANN 编译、SDK CPU-debug、NPU、graph、模型精度与性能均未验证**。本轮没有连接真机。不能给出“绝无逻辑 bug”或收益已达标的保证。具体主机结果及原 HEAD 已存在的冻结配置测试失败单列在 `reports/c4_resident_kv_20261201/validation.json`，不为变绿修改既有 PD 配置。

已有本地 CANN CPU-debug 环境可复现（不属于正式启动前置要求）：

```bash
python3 -m tools.validate_cluster4_l1 run --output /tmp/oscar-c4-cpu \
  --sdk /usr/local/Ascend/cann-9.1.0 --mode 0 --mode 1
```

正式启动沿用原入口，已运行 host-only plan 核实物理 **0、1、2、3** 卡、TP4、HTTP **7878**，默认同时开启 prefix caching 与 MemCache 卸载（`load_async=true`）：

```bash
bash scripts/start_node93_oscar.sh
```

该入口编译安装当前候选后启动服务，要求原 MemCache MetaService 已在运行；它不新建中央服务，也不更改现有 host_shm/device_rdma 配置。不使用 `--rear-cards`。

2026-12-02 用户反馈：PD 融合真机验证“没有明显的性能差异”。未提供本轮具体时长或采样区间，故不填造倍率，也不将条件字节账转为实测收益。后续改造转向 [q4/q1 精确数据发布](decode_precise_transport_20261202.md)，本 C4 实现保持。

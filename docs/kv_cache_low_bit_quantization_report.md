### 5.1.2.5 KV Cache 极低 bit 量化

#### 5.1.2.5.1 需求分析

- **长序列占用高**：KV Cache 随上下文长度增长，挤占可用显存，限制同时处理的请求数，导致 Batch Size（BS）难以提高。
- **缓存复用受限**：显存不足时，历史前缀更易被驱逐，重复请求需要重新执行 Prefill。

#### 5.1.2.5.1.1 功能需求

- **降低存储开销**：将历史 Attention KV 压缩为 INT2，保留必要的量化元数据和 BF16 精确窗口。
- **支持更大 BS**：降低单请求 KV 占用，在相同显存预算下容纳更多并发请求，为吞吐提升提供空间。
- **支持前缀复用**：使有限显存能够驻留更多前缀，并保持完整缓存状态，减少容量驱逐造成的命中损失。

#### 5.1.2.5.1.2 性能需求

暂不展开。

#### 5.1.2.5.2 设计方案

**（1）OSCAR 整体流程与 KV 混合精度**

OSCAR 对 KV 采用混合精度读取：**远端历史使用 INT2 压缩数据，sink/recent 精确窗口与当前 KV 保留 BF16 精度**。INT2 用于降低缓存占用，参与 Attention 前按块反量化为 BF16；累加、Softmax 及结果合并保持 FP32。

```mermaid
flowchart TB
    I["Prefill / Decode<br/>生成本步 Q/K/V：BF16"] --> R["K 先中心化<br/>Q/K/V 逐头旋转：BF16"]
    R --> Q["Q：BF16"]
    R --> C["当前 K/V：BF16"]

    subgraph CACHE["跨步 KV 缓存：压缩存储＋精确快照"]
        H["压缩 KV 数据<br/>INT2 码＋FP32 量化元数据"]
        W["sink / recent 精确窗口<br/>BF16 K/V＋位置标签"]
    end

    H -->|历史区读取| U["按块拆包<br/>FP32 反量化 → BF16"]
    U --> A["Attention<br/>QK/PV：BF16 操作数、FP32 累加<br/>Softmax / partial：FP32"]
    W -->|精确区读取| A
    Q --> A
    C -->|当前 K/V| A
    A --> M["FP32 LSE 合并"]
    M --> O["一次最终逆旋转<br/>输出 BF16，继续后续模型计算"]

    C -.-> S["本步 Attention 读取完成后<br/>按有效位置更新缓存"]
    S -.->|INT2 量化与装包| H
    S -.->|保留 BF16 精确快照| W

    classDef compressed fill:#fff3e0,stroke:#d97706,color:#111827;
    classDef precise fill:#eff6ff,stroke:#2563eb,color:#111827;
    classDef compute fill:#ecfdf5,stroke:#059669,color:#111827;
    class H compressed;
    class I,R,Q,C,W,O precise;
    class U,A,M compute;
```

图示为含历史缓存的主路径，虚线表示读后写缓存；历史区、精确窗口与当前 KV 按位置划分，避免重复计算。精确窗口保留独立 BF16 快照，不从 INT2 恢复；GDN 的 conv/SSM 状态保持原生 BF16。无历史时使用 current-only 单源路径。

**（2）OSCAR 量化与读写原理**

对 K 做中心化，并对 K/V 进行逐头旋转后量化为 INT2。装包时，每字节存放 4 个 2-bit 值，同时保存 FP32 缩放与零点元数据。读取时，在 Attention 算子内按块拆包、反量化并计算，避免生成完整历史 KV 的 BF16 副本。

```mermaid
flowchart LR
    A["K 中心化<br/>K/V 逐头旋转"] --> B["INT2 量化与装包"]
    B --> C["压缩 KV 存储"]
    C --> D["分块拆包<br/>反量化为 BF16"]
    D --> E["Attention<br/>FP32 合并"]
    Q["旋转后的 Q<br/>BF16 精确窗口与当前 KV"] --> E
    E --> F["逆旋转输出"]
```

以 K/V 头维度均为 256 为例，每 token、每 KV 头由 BF16 的 **1024 B** 降为 **144 B**（INT2 数据 128 B＋元数据 16 B）。该比例仅针对压缩历史数据，整体显存收益还需计入精确窗口、GDN 状态及页池开销。

**（3）昇腾 KV 布局方案**

沿用原生混合 KV 页池与物理页 ID。FULL Attention 页利用 SSM 对应字节区保存压缩数据，padding 区保存 BF16 精确窗口及位置标签；GDN 页保持原生 conv/SSM 状态，两类页使用不同物理页 ID。

```mermaid
flowchart LR
    P["原生混合 KV 页池<br/>逻辑视图"] --> F["FULL Attention 页"]
    F --> K["SSM 区<br/>INT2 K/V＋FP32 元数据"]
    F --> W["padding 区<br/>BF16 精确窗口＋位置标签"]
    P --> G["GDN 页<br/>原生 conv / SSM 状态"]
```

**（4）Prefix Cache 方案**

保留原生前缀 Hash 与查找机制，要求 FULL 历史及精确窗口与同位置 GDN 检查点联合命中。命中的完整前缀页共享只读，后缀使用独立可写页；通过保留活跃请求最后可读检查点的页引用，避免必要状态被提前回收，并随请求生命周期释放引用。

```mermaid
flowchart LR
    A["请求前缀 Hash"] --> B["查找 FULL＋GDN<br/>共同有效检查点"]
    B --> C["复用命中前缀<br/>共享完整缓存页"]
    C --> D["计算剩余后缀<br/>写入独立尾页"]
```

压缩增加前缀驻留容量，有利于提高复用机会；实际命中率仍取决于请求的前缀重复程度及缓存容量。

#### 5.1.2.5.3 涉及变更的组件

更新 **vllm-ascend 外部适配 patch**，接入 OSCAR KV 布局、量化读写算子及 Prefix Cache 联合检查点管理。

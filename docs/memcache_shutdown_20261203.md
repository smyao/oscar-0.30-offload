# Ctrl+C 停服时 MemCache 退组日志修复

档案引用：#185（本次现场症状），#37–49/#127/#128（传输完成前保留物理缓冲），#140（区分关停日志与推理错误）。

用户于 2026-12-03 确认在 OSCAR 启动终端按 Ctrl+C 后，大量出现
`TryCleanOldEvent: current submit rank:... has old version, try remove event!`。
现场提供了 rank 1/2/3 的三行 INFO，没有完整退出时长和安装包源码；不将这三行写成端口冲突、缓存损坏或已确定的 SDK 死锁。

## 源码证据

- 官方 [MemFabric 动态组实现](https://github.com/Ascend/memfabric_hybrid/blob/master/src/smem/csrc/net/smem_net_group_engine.cpp) 的 `TryCleanOldEvent` 检查组事件版本：版本为奇数、提交者为本 rank、与 `lastSubmitVersion_` 不同，随后尝试生成 STOP 事件并 CAS 更新。`GroupLeave` 的 busy 重试可调用它。这里的 version 是成员事件版本；打印发生在清理成功之前。
- 官方 [MemCache ResourceTracker](https://github.com/Ascend/memcache/blob/master/src/memcache/csrc/mmcache_store.cpp) 用原生 `sigaction` 接管 SIGINT/SIGTERM/SIGHUP，在信号回调中同步 `TearDown()`，返回后才恢复默认处理并再次发出信号。它绕过了 Python/vLLM 的信号退出路径，且可能在已有清理过程中重入。
- 官方 [Python 绑定](https://github.com/Ascend/memcache/blob/master/src/memcache/csrc/python_wrapper/pymmc.cpp) 的 `close → TearDown` 没有释放 GIL；仅靠 Python 看护线程不足以限制卡住的关闭操作。[mmc_uninit](https://github.com/Ascend/memcache/blob/master/src/memcache/csrc/mmc.cpp) 对顺序重复调用有初始化标记保护；这不保证第一次退出及时完成。
- 本地原生参考 `WorkerProc.worker_main` 在创建 worker 之前安装一次性 SIGINT/SIGTERM handler；退出时经 `AscendWorker.shutdown → ensure_kv_transfer_shutdown → connector.shutdown` 排空传输、注销缓冲并关闭 SDK，随后释放模型和分布式资源。

上游证据为 2026-12-03 读取的官方 master；未取得固定提交与现场二进制对应关系，不将其冒充安装包 `1.2_260917` 的逐行证据。

## 改动

仅修改 `oscar_ascend/offload/transport.py` 的初始化/生命周期管理。

1. SDK 导入、构造及 `ensure_initialized` 前保存进程原有退出 handler，成功或异常后无条件重新安装。原生 `sigaction` 替换不一定改变 Python 的 `getsignal()` 缓存，所以不能先比较是否相同再恢复。恢复原对象，保留 vLLM 的一次性退出语义；不添加第三套关闭回调，不移除 SDK 的 atexit。
2. SDK 看护子进程使用独立 session。终端 Ctrl+C 或托管入口的进程组 SIGTERM 不再先杀死看护。真实本机反例中，旧实现的看护退出后，所有 `unregister_buffer/store.close` 都因 `watchdog unavailable` 在调用前被跳过。
3. 保留现有清理次序与超时策略：排空已经接受的异步读 → 等待读租约 → 注销已注册区域 → SDK close → 关闭看护。SDK 卡住仍由独立进程限时终止该 worker，不能返回并允许复用可能仍被 DMA 使用的内存。owner 异常退出时管道 EOF 让看护自然退出。

SDK 初始化要求在进程主线程执行；无法保存的原生未知 handler 明确报错。运行阶段不新增逐 token、逐层操作。量化/反量化、PC/MTP、页数据、图地址、SDK 配置、传输协议、端口和 timer 不变。

## 验证与使用

主机测试用真实隔离子进程、进程组信号和 libc 原生 signal 覆盖验证两个缺陷，而非仅 mock Python 的 `signal.signal`。覆盖正常/重复停止、后台传输排空、持 GIL 的 SDK close 卡住、owner 异常退出，以及 worker/scheduler 初始化成功和失败后的实际信号处理恢复。完整结果见 `reports/memcache_shutdown_20261203/validation.json`。

本轮没有连接真机或启动模型；主机通过不等于现场 SMEM 退组已验收。初始化期间 SDK 刚接管信号而尚未返回的窗口，以及 SIGKILL，不属于 graceful shutdown 保证。

同步本次代码后仍用原入口：

```bash
bash scripts/start_node93_oscar.sh
```

无需为本修复调整 MemCache 协议、服务端口或缓存目录。停服时在 OSCAR 终端按一次 Ctrl+C，等 worker 退出；独立运行的中央 MetaService 保持运行，若需一并关闭则放在模型退出之后。少量退出过程 INFO 不等同于失败；验收关注 worker 是否退出、日志是否持续循环及资源是否释放。本修复没有过滤 `TryCleanOldEvent` 日志。

# AdaLN_Cache

MiniMaxH3AdalnCache.build 接收整个请求的 step_timesteps。_plan_key 保留每个 FP32 时间值的位模式与顺序；不同条件噪声水平会改变键，单用采样步号无法识别。build 先去重并查 GPU 槽位，命中时刷新使用次序，缺失时尝试主存层或流式读取投影权重。重建保留每个计划的原始 GEMM 行数，避免不同形状触发不同舍入。

prepare_adaln_plans 可事先解析槽位，forward 通过 block_all 获取各层六组调制量，final 读取末层。缓存跨请求复用还要求权重、时间嵌入及数值路径相容；更新权重应沿 refresh_weight_derived_caches 检查失效。比较冷构建时间、主存调入字节数、GPU 命中延迟及容量压力后，才能评估 Lauda 上预计算的收益。

## 源码入口

* [python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_adaln_cache.py](../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_adaln_cache.py) — 为各层保存按时间计划预投影的 AdaLN 小表，提供显存槽位与可选主存层。 `native_adaln_weight_files`, `MiniMaxH3AdalnCacheStats`, `MiniMaxH3AdalnHostTier`, `MiniMaxH3AdalnCache`
* [python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py](../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py) — 共用的原生 DiT。MiniMaxH3DiTModel 将打包布局交给并行 Block，终层按任务投影视听媒体行。 `MiniMaxH3MLP`, `MiniMaxH3AdalnProj`, `MiniMaxH3TokenRefinerBlock`, `MiniMaxH3TokenRefiner`, `MiniMaxH3DiTBlock`, `MiniMaxH3FinalLayer`, `MiniMaxH3DiTModel`

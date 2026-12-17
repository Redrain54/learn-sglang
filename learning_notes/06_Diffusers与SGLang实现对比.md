# Diffusers与SGLang实现对比

Diffusers 的两个顶层 DiT 类显式拆分 Image 与音视频的输入、输出接口。SGLang 用 MiniMaxH3DiTArchConfig.audio_enabled 调整同一原生 DiT，并通过专用 Image Pipeline 装载 PDD。与 diffusers 的分别投影和按行 index_select 相比，引擎路径包含融合 QKV 的权重重排、局部头布局以及可预计算的 AdaLN 表。

MergedColumnParallelLinear 把 QKV 与门控 FFN 的第一层分别按输出切片；每个 rank 保留完整的局部头与成对的门控通道。RowParallelLinear 将局部输入通道乘对应权重，归约部分和后才得到完整输出。跨 rank 的量化分组边界及尺度必须与分片一致。

序列并行切分 token 行，不能把各局部片段当成独立请求计算注意力。沿 _attend 检查 Ulysses 的序列/头轴交换与 ring 分支，保持 cu_seqlens、旋转坐标和当前 rank 行范围对应。分别测量 all-to-all、部分和归约及注意力内核耗时，短图像请求可能不足以摊薄通信启动成本。

## 源码入口

* [python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py](../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py) — 共用的原生 DiT。MiniMaxH3DiTModel 将打包布局交给并行 Block，终层按任务投影视听媒体行。 `MiniMaxH3MLP`, `MiniMaxH3AdalnProj`, `MiniMaxH3TokenRefinerBlock`, `MiniMaxH3TokenRefiner`, `MiniMaxH3DiTBlock`, `MiniMaxH3FinalLayer`, `MiniMaxH3DiTModel`
* [python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py](../python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py) — 注册原生 H3 Pipeline。Image 复用父类的阶段编排，只装载图像任务所需组件。 `MiniMaxH3Pipeline`, `FastH3Pipeline`, `PikaH3FlexPipeline`, `PiH3Pipeline`, `MiniMaxH3ImagePipeline`
* [python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_adaln_cache.py](../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_adaln_cache.py) — 为各层保存按时间计划预投影的 AdaLN 小表，提供显存槽位与可选主存层。 `native_adaln_weight_files`, `MiniMaxH3AdalnCacheStats`, `MiniMaxH3AdalnHostTier`, `MiniMaxH3AdalnCache`

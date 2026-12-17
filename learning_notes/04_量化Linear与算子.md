# 量化Linear与算子

首先对 Q/K/V、Attention 输出和 SwiGLU 的两个投影做逐层替换实验。对 Y=XWᵀ，输入展平为 [M,K]，权重为 [N,K]。每个输出通道独立尺度可以处理行间幅度差；沿 K 分组可进一步控制 INT4 舍入误差，但每组部分和必须先应用对应尺度才能跨组合并。逐 token 的 INT8 激活尺度随行变化，参考、文本、生成行应分别统计饱和率。

候选 SmoothQuant 通过 (X/s)(Ws)ᵀ 保持浮点乘积，s 沿输入通道变化。QKV 共用输入时需协调三组权重；AdaLN 在归一化后动态缩放和偏移，不能直接假设固定缩放可折入此前的 RMSNorm。AWQ 可在校准集上搜索保护高响应通道的缩放；单一分辨率或单一步的响应可能无法覆盖全程。

固定随机源，对照原精度，在早、中、晚噪声段及各 PDD 头上采样。覆盖纯文本、图像编辑、多参考音视频、长短视频与多档画布；分层记录速度相对误差、余弦相似度、逐步 latent 漂移，并检查最终画面与音画同步。先保留时间 MLP、AdaLN、终层、VAE 和 Scheduler 的原精度，分别做消融。这些是预研实验设计。

在 MiniMaxH3MLP.forward 里可见 MXFP8 专用融合分支。沿 ParallelLinear 的 quant_method.apply 查看实际乘法实现，需另行验证 W4A8 后端支持。

## 源码入口

* [python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py](../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py) — 共用的原生 DiT。MiniMaxH3DiTModel 将打包布局交给并行 Block，终层按任务投影视听媒体行。 `MiniMaxH3MLP`, `MiniMaxH3AdalnProj`, `MiniMaxH3TokenRefinerBlock`, `MiniMaxH3TokenRefiner`, `MiniMaxH3DiTBlock`, `MiniMaxH3FinalLayer`, `MiniMaxH3DiTModel`
* [python/sglang/multimodal_gen/runtime/layers/linear.py](../python/sglang/multimodal_gen/runtime/layers/linear.py) — H3 的融合 QKV 和 SwiGLU 使用列并行入口，输出层使用行并行入口。 `ParallelLinear`, `ReplicatedLinear`, `MergedReplicatedLinear`, `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear`, `RowParallelLinear`

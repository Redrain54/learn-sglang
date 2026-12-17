# DiT高性能实现

默认单头 128 维，总投影宽 7168。每个 Q/K/V 权重 [7168,5376]，投影后拆为 [B,L,56,128]。三轴各 16 个频率，共旋转前 96 维，末 32 维直通。每头计算 softmax(QKᵀ/√128)V，再合头并用 [5376,7168] 权重回到残差宽度。L 是同一请求所有条件和目标行之和，长视频的空间或时间轴增长都会放大 L² 的全注意力开销。每次去噪更新目标，联合注意力也会改变后续层的条件行，跨步复用全部 K/V 会改变结果。

原生层将 B 与请求布局落实为 total 行，qkv.split 后每个局部张量是 [total,local_heads,128]。Diffusers 在常规未融合路径分别投影。权重导入要核对分组 QKV 的排列。

```mermaid
flowchart TD
 X[打包序列] --> N[RMSNorm 和按行 scale/shift]
 N --> Q[QKV 投影]
 Q --> R[Q/K 头内 RMSNorm 和三轴 RoPE]
 R --> A[双向注意力与输出投影]
 A --> G[gate_msa 乘输出]
 X --> S[残差相加]
 G --> S
 S --> M[RMSNorm 和第二组 scale/shift]
 M --> F[SwiGLU 与输出投影]
 F --> V[gate_mlp 乘输出]
 S --> Y[残差相加]
 V --> Y
 T[时间 MLP] --> U[本层 AdaLN 投影与按模态取行]
 U --> N
 U --> G
 U --> M
 U --> V
```

## 源码入口

* [python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py](../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py) — 共用的原生 DiT。MiniMaxH3DiTModel 将打包布局交给并行 Block，终层按任务投影视听媒体行。 `MiniMaxH3MLP`, `MiniMaxH3AdalnProj`, `MiniMaxH3TokenRefinerBlock`, `MiniMaxH3TokenRefiner`, `MiniMaxH3DiTBlock`, `MiniMaxH3FinalLayer`, `MiniMaxH3DiTModel`
* [python/sglang/multimodal_gen/configs/models/dits/minimax_h3.py](../python/sglang/multimodal_gen/configs/models/dits/minimax_h3.py) — 原生 DiT 的结构字段与参数名映射；注意 Q/K/V 三个检查点张量映射为同一投影的不同分片。 `MiniMaxH3DiTArchConfig`, `MiniMaxH3DiTConfig`

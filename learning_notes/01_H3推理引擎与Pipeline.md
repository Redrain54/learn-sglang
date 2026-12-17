# H3推理引擎与Pipeline

MiniMaxH3ImagePipeline 继承 MiniMaxH3Pipeline。Image 将发布目录 vae 映射到引擎的 video_vae，并在初始化时校验 PDD 头。Ref2VA 使用视觉与音频编码阶段，去噪后分别恢复视频帧和波形。

```mermaid
flowchart TD
 P[提示词与可选参考媒体] --> Q[Qwen3-VL 条件]
 P --> V[对应媒体 VAE 编码参考]
 Q --> L[建立坐标、行索引、条件与目标 latent]
 V --> L
 L --> D[投影与文本精炼后送入联合 DiT]
 D --> H[媒体速度预测]
 H --> S[按对应日程更新目标行]
 S -->|下一步| D
 S -->|结束| Z[解包、反归一化、VAE 解码与后处理]
```

## 源码入口

* [python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py](../python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py) — 注册原生 H3 Pipeline。Image 复用父类的阶段编排，只装载图像任务所需组件。 `MiniMaxH3Pipeline`, `FastH3Pipeline`, `PikaH3FlexPipeline`, `PiH3Pipeline`, `MiniMaxH3ImagePipeline`
* [python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py](../python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py) — 组装参考条件、预计算文本与旋转位置特征，再调用对应任务的完整去噪循环。 `minimax_h3_condition_noise_aug`, `MiniMaxH3DenoisingStage`
* [python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py](../python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py) — 图像与音视频循环分别更新目标行；在每一步保留条件前缀，并传入当前行时间计划。 `MiniMaxH3DenoiseBranch`, `minimax_h3_denoise_loop`, `PackedBranchInputs`, `minimax_h3_image_denoise_loop`
* [python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/decoding.py](../python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/decoding.py) — 从目标行恢复 latent 并反归一化，视觉解码后裁回画布，音频按目标时长裁剪。 `MiniMaxH3DecodingStage`

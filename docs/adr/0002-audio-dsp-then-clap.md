# 音频特征用 DSP，音频语义只由模型产生

音频分三层处理：FFmpeg 解码 → numpy DSP 计算可验证的 Technical Features（响度、峰值、BPM、谱质心/平坦度/滚降、过零率、静音占比、淡入淡出）→ 可选的 CLAP 零样本标签与音文向量。DSP **不**根据阈值直接产出语义标签。

原因是 DSP 只能测信号：频谱质心高不等于「情绪明亮」，BPM 快不等于「积极」，低频强不等于「低沉」。用阈值规则拼出来的伪语义会污染标签词典，且无法解释来源。因此 DSP 输出数值 + 事实性描述模板（「BPM 92 / 响度 -14.2 dBFS / 静音 12%」），语义标签的来源始终记为 `clap` 或 `vlm`，`score` 存模型原始相似度而不是概率。

不引入 librosa：它带来 numba / scipy / soundfile / pooch 依赖链，而本项目只需要 STFT 级特征，用 `numpy.fft.rfft` 加向量化滑窗即可覆盖，且能按块流式解码控制内存。

CLAP 用 `transformers` 的 `ClapModel`（`laion/clap-htsat-unfused`）作为可选 extra；未安装时自动降级为纯 DSP。自然语言描述模型（Qwen2.5-Omni）暂不引入，先验证 DSP + CLAP 的检索质量，避免同时承担三个模型的下载、内存与 MPS 兼容性风险。

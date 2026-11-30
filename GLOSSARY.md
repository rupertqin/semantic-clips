# semantic-video

本地媒体语义化工具：登记原始媒体文件，把它们切成参与检索的语义单元，并给单元打上可溯源的标签。

## Language

**Asset**:
一个原始媒体文件（视频 / 音频 / 图片），按路径唯一登记，永不移动或复制。
_Avoid_: 视频、文件、素材（当指文件时）

**Media Unit**:
参与语义分析与检索的最小对象，属于某个 Asset：视频镜头、音频整首或静音切段、图片本体。
_Avoid_: Scene、Clip、切片（当指存储对象时）

**Derived Slice**:
Media Unit 在源文件上的时间范围，只存起止时间，不落盘、不物理切割源文件。
_Avoid_: 切片文件、片段（当指存储对象时）

**Tag**:
统一标签词典中的一个词（`有字幕`、`夜晚`、`紧张`、`背景音乐`），可被多个 Media Unit 共享。

**Tag Provenance**:
标签的来源与模型信息（`user` / `vlm` / `clap` / `dsp` / `ocr` / `auto`），以及该模型给出的原始分数。
_Avoid_: 置信度（`confidence` 只表示 0~1 的判定程度，与模型分数不是一回事）

**Technical Features**:
可从信号直接测量、可验证的数值（时长、亮度、响度、BPM、谱质心、静音占比）。
_Avoid_: 语义、风格

**Semantic Description**:
对 Media Unit 内容的自然语言描述，由模型（VLM / CLAP）或人工产生。
_Avoid_: 特征、参数

**Asset Kind**:
Asset 的媒体类型：`video` / `audio` / `image`。Media Unit 的类型继承自所属 Asset。

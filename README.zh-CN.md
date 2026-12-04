# Drama 3 Studio

[English](README.md) | **简体中文**

**在 Windows 本地使用 Fish Audio Drama 3，完成语音生成、声音克隆、多人对话和音频编辑。**

Built with Fish Audio.

Drama 3 Studio 将模型推理、参考音频、剧本编辑和生成结果整理在同一个 WebUI 中，提供自带运行环境的 Windows NVIDIA 一键包。模型权重单独下载，日常使用无需配置 Python、Node.js 或 CUDA Toolkit。

## Linux 预览

`linux-preview` 分支为使用 NVIDIA 显卡的 Linux 用户提供原生安装和 Docker Compose 部署两种方式。[查看 Linux 预览分支](https://github.com/nkxx188/Drama3-Studio/blob/linux-preview/README.zh-CN.md)

## 功能

- **语音生成与克隆**：上传参考音频，填写或修改对应文字，生成新的台词；也可从音色库选择已保存的声音。
- **多人对话**：给说话人分配声音，编写带角色标记的对话；支持整段联合生成，以及逐段生成后拼接。
- **声音设计**：用自然语言描述想要的声音，生成后可用作参考音频。
- **音频编辑**：上传已有音频后自动转写，在同一页修改整段表达或重新生成选中片段；点击生成时自动准备原音频。常规生成结果原有的直接编辑流程保持不变。
- **剧本控制**：插入演绎标签、停顿和说话人标记，使用自然语言补充演绎要求。
- **本地管理**：保存音色，查看生成历史，直接播放和下载结果；支持添加其他位置的模型文件夹。
- **模型下载**：在设置中选择模型版本和下载渠道，支持并行下载、断点续传及完整性校验。
- **可选参考音频转写**：检测到本地 ASR 模型时自动转写，文字保持可编辑；也可手动填写。
- **多语言界面**：简体中文、English、日本語、한국어。

这是基于 Fish Audio Drama 3 构建的第三方本地工具。语音能力和模型权重由上游模型提供。

## Windows 一键包

1. 从 [Releases](https://github.com/nkxx188/Drama3-Studio/releases) 下载并完整解压 Windows NVIDIA 一键包，放在有写入权限、空间充足的本地目录，建议使用 SSD。
2. 双击 **`start.bat`**，浏览器会打开 Studio。使用期间保持启动窗口开启。
3. 打开 **设置 → 下载模型**，选择版本和渠道，下载完成后在“可用模型”中选择并点击“使用此模型”。已有完整模型时，也可直接放入 `checkpoints`，或添加其他模型文件夹。
4. 在页面顶部选择模型，上传参考音频或从音色库选取，输入要生成的文本并生成。

默认地址为 `http://127.0.0.1:8879/`。端口被占用时会自动选择其他本地端口；再次运行启动脚本会打开当前这份程序已有的页面。

若发布文件采用 `.zip.001`、`.zip.002` 等分卷形式，请下载全部分卷放在同一文件夹，用 7-Zip 打开 `.zip.001` 并解压。完整的单文件 ZIP 则可直接解压。

### 下载模型

设置页提供 FP8 / BF16、INT4、INT8 ConvRot、W6A8、W4A8 和多种 GGUF 版本。下载器会准备对应版本所需的配套文件，下载目标位于一键包的 `checkpoints` 中。

- FP8 / BF16 和 INT4 提供 Hugging Face、魔搭 ModelScope 两种渠道，也可自动测速选择。
- 其他列出的量化版本目前仅提供 Hugging Face 渠道，下载前需要确保当前网络或代理可以访问该渠道。渠道是否可选以界面显示为准。
- 下载区显示连接、下载和校验状态，以及下载进度、大小和速度。中断或取消后，再次选择同一版本下载即可续传已完成的分块。

手动下载或使用其他工具中已有的模型时，请保留该版本要求的目录结构和配套文件。单个模型文件能否直接使用，取决于其格式及配套文件是否完整。

### 模型放在哪里

默认只需要一键包内的一个 `checkpoints` 文件夹。程序会扫描其中的子目录，不必把每个模型目录逐个添加进去。

```text
Drama3 Studio/
├─ start.bat
├─ checkpoints/
│  ├─ 模型 A/
│  └─ 模型 B/
├─ runtime/
└─ ...
```

已经在其他工具中保存模型时，可在 **设置 → 模型位置** 添加那个文件夹。新增位置和默认目录共用同一个模型列表，不会复制或移动原有模型。不同格式需要的配套文件，以对应模型的说明为准。

支持的模型格式包括原版 FP8 / BF16、INT4 / W4A16、INT8、W6A8、W4A8，以及兼容的 GGUF 模型。模型格式、量化方式和机器的内存配置都会影响速度、资源占用及生成表现。

### 运行环境

- Windows x64，NVIDIA 显卡，支持 AVX2 的处理器，以及与运行环境兼容的 NVIDIA 驱动。
- 一键包包含 Python、所需 Python 依赖和 CUDA 运行库。
- 原生后端包含面向 RTX 20 / 30 / 40 / 50 系列的编译目标；完整实机验证环境为 **RTX 4070 Laptop，8 GB 显存**，其他硬件仍需实际验证。
- 内存和磁盘需求取决于模型。低显存运行会把部分模型数据放在内存或映射文件中，不能只根据显存容量估算整机需求。

### 参考音频与转写

参考音频应包含清晰的人声，转写文字应与音频实际内容一致。自动转写使用单独的 Qwen3-ASR-0.6B 模型；未安装时仍可手动填写，不影响使用参考音频。

转写模型的默认位置为 `checkpoints/Qwen3-ASR-0.6B-hf`，也可通过 `DRAMA_ASR_MODEL_DIR` 指定本地原生 Transformers 格式模型。ASR 模型不属于语音生成模型列表。

### 首次生成与释放资源

打开页面或恢复草稿不会提前加载生成模型。首次点击生成时，程序才会加载模型并准备参考音频，因此首次任务的等待时间通常更长。模型驻留期间会继续复用缓存，更换参考音频时可自动预热。

暂时不再生成时，可点击右上角刷新按钮左侧的插头图标，悬停提示为 **“释放资源”**。程序会取消预热、卸载生成模型并清理其缓存，保留模型文件、音色、草稿和历史记录；下次生成会重新加载。生成任务进行中需要先完成或取消任务。

### 更新与排查

模型、音色、草稿、生成记录和缓存保存在本地。更新前备份自己的 `checkpoints`、`ui_data` 和 `outputs`，再按发布说明更新程序文件。

启动窗口显示服务和任务状态，详细日志保存在本地的 `diagnostics` 目录。复现问题后，可以通过**设置 → 导出诊断日志**下载 ZIP，内含当前模型检查结果、近期排障事件和硬件信息。也可以在终端执行 `start.bat --diagnostics`，导出包含 GPU 自检结果的 ZIP。

## 从源码运行与构建

GitHub 仓库提供程序源码、前端资源、依赖版本、上游补丁及构建脚本，**不包含完整模型权重、Python 运行环境、CUDA 二进制库或用户音频**。仓库保留一个约 4 KiB 的任务控制输出行，供部分量化版本配套使用，其来源和许可见 [NOTICE](NOTICE)。

源码运行与打包步骤见 [开发与构建](docs/development.md)。仅下载 GitHub 的 Source code ZIP 并不能直接获得完整的一键包。

## 项目与作者

作者：**那颗星星188**。如果这个工具对你有帮助，欢迎关注，了解后续更新。

- [B站 · 关注作者](https://b23.tv/86MY5Ia)
- [Fish Audio 官方服务](https://fish.audio/?fpr=nkxx188)
- [YouTube · 关注作者](https://www.youtube.com/@nkxx-188)
- [GitHub · 源码与反馈](https://github.com/nkxx188/Drama3-Studio)

## Linux 适配贡献

- `@ghdt5tdd` 提供了 Docker Compose 部署和容器所用的 CUDA 12 推理程序构建流程。[PR #4](https://github.com/nkxx188/Drama3-Studio/pull/4)
- `@helloHub1212` 提供了 Linux 原生安装、启动脚本和 CUDA 推理程序构建流程。[PR #6](https://github.com/nkxx188/Drama3-Studio/pull/6)

## 上游与许可

感谢 [Fish Audio / Fish Speech](https://github.com/fishaudio/fish-speech)、[audio.cpp](https://github.com/0xShug0/audio.cpp)、[ggml](https://github.com/ggml-org/ggml)、CodeMirror、Lucide 及其他依赖项目。

本项目作者原创并拥有版权的部分使用 [MIT License](LICENSE)。该许可不覆盖第三方或改编代码：例如，[codec.py](src/drama_low_vram/codec.py) 改编自 Fish Speech，仍受 Fish Audio Community License 约束；基于 audio.cpp 的原生修改继续遵循其 Apache-2.0 许可义务。

其他第三方代码、图标和运行库遵循各自许可，详见 [第三方说明](THIRD_PARTY_NOTICES.md) 和 [NOTICE](NOTICE)。完整模型权重单独下载；使用模型前请阅读对应模型附带的许可。

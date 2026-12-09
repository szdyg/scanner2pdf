# scanner2pdf

把扫描版 PDF 重建为“文字高清版” PDF（基于 PaddleOCR-VL）：文字可选中、可搜索、矢量清晰；插图、公式、印章从原图裁切贴回；表格重建为真表格；原书签迁移。

## 流程

1. **OCR**：逐页渲染 -> PaddleOCR-VL（版面分析 + 0.9B VLM）-> 每页一个 JSON 缓存，支持断点续跑。
2. **重建**：读取缓存，按原坐标重新排版并输出 PDF，调版面时不需要重跑 OCR。

## 模块结构

根目录的 `scanner2pdf.py` 只是兼容启动入口，实现位于 `scanner2pdf/` 包：

| 模块 | 职责 |
|---|---|
| `cli.py` | 参数解析、默认路径推导、阶段编排 |
| `ocr.py` / `cache.py` | PaddleOCR-VL 推理、结果规范化、每页 JSON 原子缓存 |
| `fonts.py` / `text.py` / `layout.py` | 字体回退、文本清洗、换行与矢量文字排版 |
| `imaging.py` | 灰度分析、行投影、横线检测、插图裁切 |
| `build.py` | 页面重建、表格回退、元数据与最终 PDF 输出 |
| `outline.py` | 原书签迁移与自动大纲 |
| `constants.py` / `utils.py` | 跨阶段常量与通用工具 |

OCR 与重建仍通过相同的 `<输出名>_work/pages/*.json` 文件解耦，已有缓存无需迁移。

## 环境安装（Windows + NVIDIA GPU）

已在 Python 3.12、RTX 5070 Ti（Blackwell）、CUDA 13.x 驱动上验证。

```powershell
conda create -n scanner2pdf python=3.12
conda activate scanner2pdf

# 安装全部依赖（GPU 版 Paddle 的 cu130 源已写在 requirements.txt 里）
pip install -r requirements.txt

# 验证，应输出 True 和 gpu:0
python -c "import paddle; print(paddle.device.is_compiled_with_cuda(), paddle.device.get_device())"
```

> RTX 50 系（Blackwell）需要 CUDA 12.8 及以上的 Paddle 构建。其他显卡可到 Paddle 官网安装页选择对应的 CUDA 源。

### 常见问题

- **速度很慢 / 实际在用 CPU**：`paddlepaddle`（CPU 版）和 `paddlepaddle-gpu` 共用 `paddle` 目录，同时装会互相覆盖。执行
  `pip uninstall -y paddlepaddle paddlepaddle-gpu`，再只装 GPU 版。
- **`PaddleOCR-VL-1.8 requires additional dependencies`**：缺 PaddleX 的 OCR 附加依赖，执行 `pip install "paddlex[ocr]==3.8.0"`。
- **加载模型时一直卡住**：PaddleX 默认从 HuggingFace 下载模型，国内网络可能连不上。先设置模型源再运行：
  ```powershell
  $env:PADDLE_PDX_MODEL_SOURCE = "bos"
  ```
  模型下载后保存在 `~/.paddlex/official_models`。

## 用法

```powershell
$env:PADDLE_PDX_MODEL_SOURCE = "bos"

python scanner2pdf.py input.pdf -o output.pdf --device gpu:0
python scanner2pdf.py input.pdf --pages 1-20,100 --debug-boxes   # 先试几页
python scanner2pdf.py input.pdf --stage ocr                      # 只做 OCR
python scanner2pdf.py input.pdf --stage build                    # 只用缓存重排版
```

输出 PDF 的第一页底部会叠加醒目的深红色水印（11pt，过长时自动换成两行），声明文件由本项目生成、文字和排版难免有误、请以原始版本为准（见 `build.py` 的 `WATERMARK`、`WM_SIZE`、`WM_COLOR`）。

输出路径必须与输入 PDF 不同（相同时会直接报错退出）；输出文件若已存在且正被其他程序占用，会在开始前报错。若重建完成后保存仍失败，会改存为 `<输出名>_<时间戳>.pdf`。`--pages` 的输出 PDF **只包含所选页面**，书签会按新页码重映射，并不是在完整原 PDF 中替换这些页面。`--debug-boxes` 会把块框和类型直接画进输出，仅用于诊断；最终交付前应去掉该参数重新生成并检查。

缓存目录默认是 `<输出名>_work`，其中 `pages/*.json` 为每页的 OCR 结果；已有有效缓存的页会自动跳过（此前失败的页、缓存损坏、页面尺寸或页面内容指纹与当前输入不符的页会重新识别），加 `--force` 可全部重新识别。

OCR 和重建阶段使用 `tqdm` 按页显示百分比、处理速率、已用时间和预计剩余时间；OCR 进度条附带当前页码和失败数，重建进度条附带文字块、贴图和原页回退数。警告与错误会独立换行，不会打乱进度条。

主要参数见 `python scanner2pdf.py -h`，常用的有：`--dpi`（送入 OCR 的渲染分辨率）、`--table html|image`、`--cjk-serif-font` / `--cjk-sans-font`（指定中文字体）。

自动查找字体时会搜索系统字体目录，Windows 上还包括仅为当前用户安装的字体目录（`%LOCALAPPDATA%\Microsoft\Windows\Fonts`）。若中文字体是 `.ttc`/`.otc` 字体集且第 0 个子字体不是简体中文（如 Noto/思源 CJK 的第 0 个为日文字形），会把其中的简体中文子字体拆到缓存目录的 `fonts/` 下使用。

## GPU 占用与 VLM 服务

PaddleOCR/PaddleX 3.8.0 的本地 `native` 后端把 PaddleOCR-VL 的 VLM 批大小限制为 1，文字块逐个生成，因此 GPU 占用可能不高。需要更高吞吐时，可用独立 vLLM 服务承担 VLM 识别，版面分析仍由本进程执行。Windows 不能原生运行 vLLM，需在 Docker Desktop/WSL2 或 Linux 中启动服务；安装与启动命令见 [PaddleOCR-VL 官方教程](https://www.paddleocr.ai/latest/version3.x/pipeline_usage/PaddleOCR-VL.html#3-vlm)。服务在 8118 端口就绪后运行：

```powershell
python scanner2pdf.py input.pdf -o output.pdf --stage ocr --device gpu:0 `
  --backend vllm-server --server-url http://127.0.0.1:8118/v1
```

## 参考速度

RTX 5070 Ti 上试跑 3 页约 6 秒/页（含预热），模型首次加载约 100 秒。

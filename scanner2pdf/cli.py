"""命令行参数、路径默认值与 OCR/重建阶段编排。"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pymupdf

from .build import run_build
from .fonts import Fonts
from .ocr import run_ocr
from .utils import log, parse_pages

pymupdf.TOOLS.mupdf_display_errors(False)


def create_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="扫描版 PDF -> 文字高清版 PDF（PaddleOCR-VL）",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="扫描版 PDF")
    ap.add_argument("-o", "--output", help="输出 PDF（默认 <输入名>_hd.pdf）")
    ap.add_argument("--pages", help="页码范围，如 1-20,35,40-（默认全部）")
    ap.add_argument("--stage", choices=["all", "ocr", "build"], default="all")
    ap.add_argument("--work-dir", help="缓存目录（默认 <输出名>_work）")
    ap.add_argument("--force", action="store_true", help="忽略缓存，重新 OCR")
    g = ap.add_argument_group("OCR")
    g.add_argument("--pipeline-version", default="v1.8", help="PaddleOCRVL pipeline_version")
    g.add_argument("--dpi", type=int, default=144, help="送入 OCR 的渲染 DPI")
    g.add_argument("--device", help="如 gpu:0 / cpu")
    g.add_argument("--backend", help="VLM 后端，如 vllm-server / sglang-server（默认本地原生）")
    g.add_argument("--server-url", help="VLM 服务地址，如 http://127.0.0.1:8118/v1")
    r = ap.add_argument_group("重建")
    r.add_argument("--cjk-serif-font", help="正文中文字体文件（默认自动查找 华文宋体/宋体/思源宋体）")
    r.add_argument("--cjk-sans-font", help="标题中文字体文件（默认自动查找 黑体/微软雅黑/思源黑体）")
    r.add_argument("--table", choices=["html", "image"], default="html", help="表格：重建为真表格 / 原图裁切")
    r.add_argument("--image-quality", type=int, default=90, help="裁切贴图的 JPEG 质量")
    r.add_argument("--no-outline", action="store_true", help="不写书签")
    r.add_argument("--no-shading", action="store_true", help="不还原原图中的灰色底纹/阴影框")
    r.add_argument("--debug-boxes", action="store_true", help="在输出上画出每个块的框和类型，便于调试")
    return ap


def main():
    ap = create_parser()
    args = ap.parse_args()
    if args.dpi < 1:
        ap.error("--dpi 必须为正整数")
    if not 1 <= args.image_quality <= 100:
        ap.error("--image-quality 必须在 1-100 之间")

    inp = Path(args.input)
    if not inp.exists():
        sys.exit(f"找不到输入文件: {inp}")
    out_path = Path(args.output) if args.output else inp.with_name(inp.stem + "_hd.pdf")
    if out_path.resolve() == inp.resolve():
        sys.exit("输出路径不能与输入 PDF 相同，请用 -o 指定另一个文件")
    work = Path(args.work_dir) if args.work_dir else out_path.with_name(out_path.stem + "_work")
    work.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)  # 避免重建全书后才发现无法保存
    if out_path.exists() and args.stage in ("all", "build"):
        try:
            with open(out_path, "r+b"):  # 被阅读器独占打开时这里就会失败，而不是重建完才报错
                pass
        except OSError as e:
            sys.exit(f"输出文件无法写入（可能正被其他程序打开）: {out_path} ({e.strerror})")

    src = pymupdf.open(str(inp))
    if src.needs_pass:
        sys.exit("输入 PDF 已加密，请先解密后再处理")
    try:
        pages = parse_pages(args.pages, src.page_count)
    except ValueError as e:
        sys.exit(str(e))
    if not pages:
        sys.exit("没有可处理的页")
    # 字体缺失会让重建阶段直接退出：在耗时的 OCR 之前先检查
    fonts = Fonts(args, work) if args.stage in ("all", "build") else None
    log(f"[开始] {inp.name}: 共 {src.page_count} 页，本次处理 {len(pages)} 页；缓存目录 {work}")
    if args.stage in ("all", "ocr"):
        run_ocr(src, pages, work, args)
    if fonts:
        run_build(src, pages, work, out_path, args, fonts)

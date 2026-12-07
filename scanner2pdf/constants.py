"""跨阶段共享的 OCR 块类型常量。"""

# 直接从原图裁切的块（不重排）
IMAGE_LABELS = {
    "image", "chart", "seal", "display_formula", "formula", "header_image",
    "footer_image", "figure", "vertical_text", "spotting",
}
TITLE_LABELS = {"doc_title", "paragraph_title", "title"}
MONO_LABELS = {"algorithm", "code"}
# 多行时按两端对齐（还会再用原图每行的右边界数据验证）
JUSTIFY_LABELS = {
    "text", "abstract", "reference", "reference_content", "footnote",
    "vision_footnote", "aside_text", "figure_title", "content",
}

from pathlib import Path


def extract_text_from_resume_pdf(pdf_path: str) -> dict:

    """
    简历 PDF 不建议直接走论文 RAG 入库，因为简历不是论文
    从简历 PDF 中提取纯文本。
    这个工具只负责 PDF → text，不做岗位匹配，不耦合 RAG 检索链路。
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"Resume PDF not found: {pdf_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF resume files are supported")

    try:
        import fitz
    except ImportError as e:
        raise ImportError("Please install pymupdf: pip install pymupdf") from e

    pages = []
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc, 1):
            text = page.get_text("text").strip()
            if text:
                pages.append(f"[Page {i}]\n{text}")

    full_text = "\n\n".join(pages).strip()

    if not full_text:
        raise ValueError("No text extracted from resume PDF")

    return {
        "pdf_path": str(path),
        "text": full_text,
        "page_count": len(pages),
    }
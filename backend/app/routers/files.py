"""File upload and management APIs."""

import uuid
import hashlib
import logging
import shutil
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import aiofiles

from config import Config
from app.dependencies import get_pdf_parser, get_rag_integration, get_retriever
from app.store import add_file, list_files, delete_file_record

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/files", tags=["files"])

"""
原始上传接口现在所有 PDF 都会 Docling 解析并入库。

现在 file_type=resume 时只保存 PDF，不入 Milvus；file_type=paper 仍走你原来的 RAG 流程。
"""


@router.post("/upload")
async def upload_files(
    files: list[UploadFile] = File(...),
    file_type: str = Form("paper"),
    session_id: Optional[str] = Form(""),
):
    upload_dir = Path(Config.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    if file_type not in ("paper", "resume"):
        raise HTTPException(status_code=400, detail="file_type must be 'paper' or 'resume'")

    max_bytes = Config.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    results = []

    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            results.append({"filename": f.filename, "status": "error", "detail": "Only PDF files are supported"})
            continue

        content = await f.read()
        if len(content) > max_bytes:
            results.append({
                "filename": f.filename,
                "status": "error",
                "detail": f"File exceeds {Config.MAX_UPLOAD_SIZE_MB}MB limit",
            })
            continue

        content_hash = hashlib.sha256(content).hexdigest()
        file_id = str(uuid.uuid4())
        paper_id = Path(f.filename).stem
        save_path = upload_dir / f"{file_id}.pdf"

        async with aiofiles.open(save_path, "wb") as out:
            await out.write(content)

        # 简历 PDF：只保存，不进论文 RAG
        if file_type == "resume":
            record = await add_file(
                file_id=file_id,
                filename=f.filename,
                paper_id=paper_id,
                file_type="resume",
                save_path=str(save_path),
                session_id=session_id or "",
                content_hash=content_hash,
                size_bytes=len(content),
                page_count=0,
                chunk_count=0,
            )

            results.append({
                "filename": f.filename,
                "status": "ok",
                "detail": "Resume uploaded",
                **record,
            })
            continue

        # 论文 PDF：保持原有 RAG 入库流程
        try:
            retriever = get_retriever()
            updater = retriever.get_updater()
            existing_paper = updater.has_content_hash(content_hash)
            if existing_paper:
                save_path.unlink(missing_ok=True)
                results.append({
                    "filename": f.filename,
                    "status": "duplicate",
                    "detail": f"Same content as paper '{existing_paper}'",
                })
                continue

            parser = get_pdf_parser()
            nodes = parser.parse(str(save_path), paper_id)

            integration = get_rag_integration()
            docs = integration.nodes_to_documents(nodes, content_hash=content_hash)
            parents, children = integration.create_chunks(docs)

            integration.store_in_milvus(parents, children)

            record = await add_file(
                file_id=file_id,
                filename=f.filename,
                paper_id=paper_id,
                file_type="paper",
                save_path=str(save_path),
                session_id=session_id or "",
                content_hash=content_hash,
                size_bytes=len(content),
                page_count=max((n.page_num for n in nodes), default=0),
                chunk_count=len(children),
            )
            results.append({"filename": f.filename, "status": "ok", **record})

        except Exception as e:
            logger.exception(f"Failed to process {f.filename}")
            save_path.unlink(missing_ok=True)
            results.append({"filename": f.filename, "status": "error", "detail": str(e)})

    return {"files": results}


@router.get("")
async def get_files():
    return await list_files()


@router.delete("/{file_id}")
async def remove_file(file_id: str):
    record = await delete_file_record(file_id)
    if not record:
        raise HTTPException(status_code=404, detail="File not found")

    save_path = Path(record.get("save_path") or Path(Config.UPLOAD_DIR) / f"{file_id}.pdf")
    save_path.unlink(missing_ok=True)

    if record.get("file_type") == "paper":
        retriever = get_retriever()
        updater = retriever.get_updater()
        updater.delete_paper(record["paper_id"])

        figures_dir = Path("data/figures") / record["paper_id"]
        if figures_dir.exists():
            shutil.rmtree(figures_dir)

    return {"ok": True, "paper_id": record["paper_id"]}
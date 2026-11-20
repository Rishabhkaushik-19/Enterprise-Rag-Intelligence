
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import AppServices, get_services
from app.ingestion.pipeline import ingest_document


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIR = PROJECT_ROOT / "app" / "data" / "raw" / "uploads"

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


def process_document(
    file_path: Path,
    original_filename: str,
    services: AppServices,
) -> dict:
    """Ingest, embed and store an uploaded document."""

    result = ingest_document(str(file_path))

    document = result["document"]
    chunks = result["chunks"]

    # Preserve the original filename in stored chunk metadata.
    document.filename = original_filename

    for chunk in chunks:
        chunk.metadata["filename"] = original_filename
        chunk.metadata["file_type"] = document.file_type

    # Generate embeddings.
    embedded_chunks = services.embedding_service.embed_chunks(chunks)

    # Store embeddings in Qdrant.
    stored_count = services.vector_store.upsert_chunks(
        embedded_chunks
    )

    # Rebuild the lexical retrieval index after ingestion.
    services.sparse_retriever.refresh()

    return {
        "document_id": document.document_id,
        "filename": original_filename,
        "file_type": document.file_type,
        "total_chunks": result["total_chunks"],
        "stored_chunks": stored_count,
        "status": "processed",
    }


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    services: AppServices = Depends(get_services),
):
    """Upload and process a PDF, DOCX or TXT document."""

    original_filename = (file.filename or "").replace("\\", "/").split("/")[-1]

    if not original_filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Only PDF, DOCX and TXT files are supported.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Use a generated filename to prevent path traversal and collisions.
    saved_path = UPLOAD_DIR / f"{uuid4().hex}{extension}"

    total_size = 0

    try:
        with saved_path.open("wb") as destination:
            while True:
                content = await file.read(1024 * 1024)

                if not content:
                    break

                total_size += len(content)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 20 MB upload limit.",
                    )

                destination.write(content)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        result = await run_in_threadpool(
            process_document,
            saved_path,
            original_filename,
            services,
        )

        return result

    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise

    except Exception:
        saved_path.unlink(missing_ok=True)

        logger.exception(
            "Document processing failed: %s",
            original_filename,
        )

        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Check server logs.",
        )

    finally:
        await file.close()


@router.get("/")
def list_documents(
    services: AppServices = Depends(get_services),
):
    """List unique documents currently indexed in Qdrant."""

    documents = {}
    offset = None

    while True:
        points, next_offset = services.vector_store.client.scroll(
            collection_name=services.vector_store.collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            document_id = payload.get("document_id")

            if not document_id:
                continue

            if document_id not in documents:
                documents[document_id] = {
                    "document_id": document_id,
                    "filename": payload.get("filename", "Unknown"),
                    "file_type": payload.get("file_type", "Unknown"),
                    "total_chunks": 0,
                }

            documents[document_id]["total_chunks"] += 1

        if next_offset is None:
            break

        offset = next_offset

    return {
        "total_documents": len(documents),
        "documents": list(documents.values()),
    }

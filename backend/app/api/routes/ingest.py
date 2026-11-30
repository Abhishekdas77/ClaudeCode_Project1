"""POST /ingest (multipart, progress via SSE), job status, documents."""

from __future__ import annotations

from collections import Counter

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile

from app.api import services
from app.api.context import AppContext
from app.api.deps import get_ctx
from app.api.errors import ApiError
from app.api.schemas import ChunkDetail
from app.api.sse import sse_response, stream_job
from app.pipeline.ingestion import make_doc_id

router = APIRouter(tags=["ingest"])
MAX_FILES = 20
STEPS = ["ingestion", "chunk_and_extract", "normalise", "embed", "dual_index", "engine_ready"]


@router.post("/ingest", status_code=202)
async def ingest(
    request: Request,
    files: list[UploadFile] = File(..., description="PDF / DOCX / JSON / CSV"),
    practice_area: str = Form("auto", description="tax | grc | deal | auto (infer from file name)"),
    stream: bool = Query(False, description="true: respond with an SSE stream of the 6 pipeline steps"),
    ctx: AppContext = Depends(get_ctx),
):
    """Upload documents and start ingestion. Returns a job (poll or follow ``events_url``), or SSE if ``stream=true``."""
    if practice_area not in ("tax", "grc", "deal", "auto"):
        raise ApiError(422, "invalid_practice_area", "practice_area must be tax, grc, deal or auto")
    if not files or len(files) > MAX_FILES:
        raise ApiError(422, "invalid_file_count", f"upload between 1 and {MAX_FILES} files")
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > ctx.max_request_bytes + 1024 * 1024:
        raise ApiError(413, "request_too_large", f"upload larger than {ctx.max_request_bytes // 2**20} MB in total")
    job = ctx.new_job("ingest")
    target = ctx.upload_dir / job.id
    saved, docs, seen, total = [], [], set(), 0
    try:
        for f in files:
            data = await f.read(ctx.max_upload_bytes + 1)
            if len(data) > ctx.max_upload_bytes:
                raise ApiError(413, "file_too_large", f"{f.filename}: larger than {ctx.max_upload_bytes // 2**20} MB")
            total += len(data)
            if total > ctx.max_request_bytes:
                raise ApiError(413, "request_too_large", f"upload larger than {ctx.max_request_bytes // 2**20} MB in total")
            name = services.validate_upload(f.filename or "upload", data[:8], data)
            while name in seen:  # same name twice in one request
                name = f"{len(seen)}_{name}"
            seen.add(name)
            target.mkdir(parents=True, exist_ok=True)
            path = target / name
            path.write_bytes(data)
            saved.append(path)
            docs.append({"doc_id": make_doc_id(path), "filename": name, "status": "queued", "bytes": len(data)})
    except ApiError:
        ctx.jobs.pop(job.id, None)
        raise
    job.meta = {"documents": docs, "practice_area": practice_area}
    services.start_thread(services.run_ingest_job, ctx, job, saved, None if practice_area == "auto" else practice_area)
    if stream:
        return sse_response(stream_job(job, request))
    return {"job_id": job.id, "status": job.status, "documents": docs, "steps": STEPS,
            "events_url": f"/api/ingest/jobs/{job.id}/events", "status_url": f"/api/ingest/jobs/{job.id}"}


def _job(ctx: AppContext, job_id: str):
    job = ctx.jobs.get(job_id)
    if job is None or job.kind != "ingest":
        raise ApiError(404, "job_not_found", f"no ingest job {job_id!r}")
    return job


@router.get("/ingest/jobs/{job_id}")
def job_status(job_id: str, ctx: AppContext = Depends(get_ctx)):
    return _job(ctx, job_id).summary()


@router.get("/ingest/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request, ctx: AppContext = Depends(get_ctx)):
    """SSE: ``step`` events (steps 1-6), then ``done`` (stats) or ``error``."""
    return sse_response(stream_job(_job(ctx, job_id), request))


@router.get("/documents")
def documents(ctx: AppContext = Depends(get_ctx)):
    chunks = ctx.indexer.chunk_store.all()
    per: dict[str, dict] = {}
    for c in chunks:
        m = c.metadata
        d = per.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "filename": m.get("filename"),
                                         "doc_type": m.get("doc_type"), "practice_area": m.get("practice_area"),
                                         "chunks": 0, "ingested_at": m.get("ingest_timestamp")})
        d["chunks"] += 1
    return {"documents": sorted(per.values(), key=lambda d: d["doc_id"]), "total_chunks": len(chunks)}


@router.get("/chunks/{chunk_id:path}", response_model=ChunkDetail)
def chunk(chunk_id: str, ctx: AppContext = Depends(get_ctx)):
    """Full text and provenance of one indexed chunk (what a citation points to)."""
    doc = ctx.indexer.chunk_store.get(chunk_id)
    if doc is None:
        raise ApiError(404, "chunk_not_found", "no such chunk (it may have been re-indexed; ask again)")
    m = doc.metadata
    return ChunkDetail(chunk_id=chunk_id, doc_id=m["doc_id"], filename=m.get("filename"), doc_type=m.get("doc_type"),
                       page=m.get("page"), section=m.get("section") or next(iter(m.get("sections") or []), None),
                       sections=list(m.get("sections") or []), practice_area=m.get("practice_area"), token_count=m.get("token_count"),
                       ingested_at=m.get("ingest_timestamp"), text=doc.page_content)

"""Data Analysis Agent API routes."""

from fastapi import APIRouter, File, UploadFile

from app.api.schema.dataAnalysisSchema import (
    DataAnalysisRequest,
    DataAnalysisResponse,
    DataAnalysisUploadResponse,
    TableSchemaInspectResult,
)
from app.services.data_analysis_service import (
    analyze_file,
    save_upload,
    table_schema_inspect,
)

data_analysis_router = APIRouter(
    prefix="/data-analysis",
    tags=["data-analysis-agent"],
)


@data_analysis_router.post("/upload", response_model=DataAnalysisUploadResponse)
async def upload_data_file(file: UploadFile = File(...)):
    """Upload a CSV/Excel file and inspect its schema immediately."""
    file_id = await save_upload(file)
    schema_info = table_schema_inspect(file_id)
    return DataAnalysisUploadResponse(
        file_id=file_id,
        filename=schema_info.filename,
        schema_info=schema_info,
    )


@data_analysis_router.get(
    "/schema/{file_id}",
    response_model=TableSchemaInspectResult,
)
async def inspect_uploaded_table(file_id: str):
    """Inspect schema and preview rows for an uploaded file."""
    return table_schema_inspect(file_id)


@data_analysis_router.post("/analyze", response_model=DataAnalysisResponse)
async def analyze_uploaded_table(payload: DataAnalysisRequest):
    """Run the full data analysis pipeline for an uploaded file."""
    return await analyze_file(
        file_id=payload.file_id,
        question=payload.question,
        enable_chart=payload.enable_chart,
        max_rows=payload.max_rows,
    )

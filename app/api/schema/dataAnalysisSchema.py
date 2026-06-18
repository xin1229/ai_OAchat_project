"""Schemas for the data analysis agent APIs."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    name: str
    pandas_type: str
    duckdb_type: str
    semantic_type: str
    null_count: int
    unique_count: int
    sample_values: list[Any] = Field(default_factory=list)


class TableSchemaInspectResult(BaseModel):
    file_id: str
    filename: str
    table_name: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)


class SQLGenerateResult(BaseModel):
    sql: str
    reason: str
    chart: dict[str, Any] | None = None


class SQLExecuteResult(BaseModel):
    columns: list[str]
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int
    truncated: bool = False


class ChartGenerateResult(BaseModel):
    enabled: bool = False
    type: Literal["bar", "line", "pie", "scatter", "table"] | str = "table"
    title: str | None = None
    x: str | None = None
    y: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class DataAnalysisUploadResponse(BaseModel):
    file_id: str
    filename: str
    schema_info: TableSchemaInspectResult


class DataAnalysisRequest(BaseModel):
    file_id: str
    question: str = Field(min_length=1, description="Natural language analysis question")
    enable_chart: bool = True
    max_rows: int = Field(default=100, ge=1, le=1000)


class DataAnalysisResponse(BaseModel):
    file_id: str
    question: str
    schema_info: TableSchemaInspectResult
    sql_info: SQLGenerateResult
    query_result: SQLExecuteResult
    chart: ChartGenerateResult | None = None
    report_markdown: str

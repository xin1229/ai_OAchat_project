"""Tools used by the Data Analysis Agent."""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.tools import tool
from pydantic import Field

from app.services.data_analysis_service import (
    chart_generate as chart_generate_service,
    markdown_report_generate as markdown_report_generate_service,
    sql_execute as sql_execute_service,
    sql_generate as sql_generate_service,
    table_schema_inspect as table_schema_inspect_service,
)


_FILE_ID_DESC = (
    "已上传文件的唯一标识 file_id（上传接口返回的原始值），不是文件名或路径。"
)


@tool
def table_schema_inspect(
    file_id: Annotated[str, Field(description=_FILE_ID_DESC)],
) -> dict[str, Any]:
    """Inspect an uploaded Excel/CSV file and return table schema, column profiles, and preview rows."""
    return table_schema_inspect_service(file_id).model_dump()


@tool
async def sql_generate(
    file_id: Annotated[str, Field(description=_FILE_ID_DESC)],
    question: Annotated[
        str,
        Field(
            description=(
                "用户的自然语言分析问题原文，例如「按部门统计平均工资」。"
                "不要填入 SQL，SQL 由本工具根据表结构生成。"
            )
        ),
    ],
) -> dict[str, Any]:
    """Generate safe DuckDB SELECT SQL from a natural language question and uploaded file schema."""
    schema_info = table_schema_inspect_service(file_id)
    return (await sql_generate_service(question, schema_info)).model_dump()


@tool
def sql_execute(
    file_id: Annotated[str, Field(description=_FILE_ID_DESC)],
    sql: Annotated[
        str,
        Field(
            description=(
                "要执行的 DuckDB SELECT 查询语句，通常直接使用 sql_generate 返回的 sql 字段。"
                "仅允许 SELECT 查询，不得包含增/删/改等写操作。"
            )
        ),
    ],
    max_rows: Annotated[
        int,
        Field(description="返回的最大行数，默认 100。"),
    ] = 100,
) -> dict[str, Any]:
    """Execute a safe DuckDB SELECT SQL query against an uploaded Excel/CSV file."""
    return sql_execute_service(file_id, sql, max_rows=max_rows).model_dump()


@tool
def chart_generate(
    query_result: Annotated[
        dict[str, Any],
        Field(
            description=(
                "查询结果对象，必须是 sql_execute 返回的原始 dict（含 columns/rows 等字段），不要自行构造或改写。"
            )
        ),
    ],
    chart_hint: Annotated[
        dict[str, Any] | None,
        Field(
            description=(
                "可选的图表推荐配置（如图表类型、x/y 轴字段），没有明确推荐时传 null。"
            )
        ),
    ] = None,
    enable_chart: Annotated[
        bool,
        Field(description="是否生成图表，默认 True；不需要图表时传 False。"),
    ] = True,
) -> dict[str, Any] | None:
    """Generate a frontend-friendly chart config from query rows and a chart recommendation."""
    from app.api.schema.dataAnalysisSchema import SQLExecuteResult

    result = chart_generate_service(
        SQLExecuteResult(**query_result),
        chart_hint,
        enable_chart=enable_chart,
    )
    return result.model_dump() if result else None


@tool
async def markdown_report_generate(
    file_id: Annotated[str, Field(description=_FILE_ID_DESC)],
    question: Annotated[
        str,
        Field(description="用户的自然语言分析问题原文。"),
    ],
    sql_info: Annotated[
        dict[str, Any],
        Field(description="sql_generate 返回的原始 dict（含生成的 sql 及说明），不要自行构造。"),
    ],
    query_result: Annotated[
        dict[str, Any],
        Field(description="sql_execute 返回的原始 dict（含 columns/rows），不要自行构造。"),
    ],
    chart: Annotated[
        dict[str, Any] | None,
        Field(description="可选，chart_generate 返回的图表配置 dict；无图表时传 null。"),
    ] = None,
) -> str:
    """Generate a Markdown analysis report from schema, SQL, query result, and optional chart config."""
    from app.api.schema.dataAnalysisSchema import (
        ChartGenerateResult,
        SQLExecuteResult,
        SQLGenerateResult,
    )

    schema_info = table_schema_inspect_service(file_id)
    chart_model = ChartGenerateResult(**chart) if chart else None
    return await markdown_report_generate_service(
        question=question,
        schema_info=schema_info,
        sql_info=SQLGenerateResult(**sql_info),
        query_result=SQLExecuteResult(**query_result),
        chart=chart_model,
    )


data_analysis_tools = [
    table_schema_inspect,
    sql_generate,
    sql_execute,
    chart_generate,
    markdown_report_generate,
]

"""Deterministic pipeline behind the data analysis agent tools."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import HTTPException, UploadFile
from langchain_core.messages import HumanMessage, SystemMessage

from app.ai.llm import get_model
from app.api.schema.dataAnalysisSchema import (
    ChartGenerateResult,
    ColumnProfile,
    DataAnalysisResponse,
    SQLExecuteResult,
    SQLGenerateResult,
    TableSchemaInspectResult,
)
from app.core.config import settings

UPLOAD_DIR = Path("resource/data_analysis_uploads")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
TABLE_NAME = "uploaded_data"

BLOCKED_SQL_KEYWORDS = {
    "alter",
    "attach",
    "copy",
    "create",
    "delete",
    "detach",
    "drop",
    "export",
    "insert",
    "install",
    "load",
    "pragma",
    "replace",
    "set",
    "truncate",
    "update",
}


def _json_default(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _safe_json_loads(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.I)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [
        re.sub(r"_+", "_", str(column).strip().replace(" ", "_")).strip("_")
        or f"column_{index + 1}"
        for index, column in enumerate(df.columns)
    ]
    return df.where(pd.notnull(df), None)


def _duckdb_type(dtype: Any) -> str:
    if pd.api.types.is_integer_dtype(dtype):
        return "BIGINT"
    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE"
    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "TIMESTAMP"
    return "VARCHAR"


def _semantic_type(column_name: str, dtype: Any) -> str:
    normalized = column_name.lower()
    if pd.api.types.is_datetime64_any_dtype(dtype) or any(
        token in normalized for token in ["date", "time", "日期", "时间"]
    ):
        return "date"
    if pd.api.types.is_numeric_dtype(dtype):
        return "metric"
    if any(token in normalized for token in ["id", "no", "编号", "工号"]):
        return "identifier"
    return "dimension"


def _read_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception as exc:
            last_error = exc
    raise HTTPException(status_code=400, detail=f"CSV 读取失败：{last_error}")


def _read_dataframe(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _clean_dataframe(_read_csv(path))
    if suffix in {".xlsx", ".xls"}:
        try:
            return _clean_dataframe(pd.read_excel(path))
        except ImportError as exc:
            raise HTTPException(
                status_code=500,
                detail="读取 Excel 需要安装 openpyxl：pip3 install openpyxl",
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Excel 读取失败：{exc}") from exc
    raise HTTPException(status_code=400, detail=f"不支持的文件类型：{suffix}")


def _file_path(file_id: str) -> Path:
    metadata_path = UPLOAD_DIR / f"{file_id}.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="file_id 不存在或文件已被清理")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    path = Path(metadata["path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="上传文件不存在或已被清理")
    return path


async def save_upload(file: UploadFile) -> str:
    filename = file.filename or "uploaded_data"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持该文件格式，仅支持：{sorted(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="文件大小超过限制，最大支持 20MB")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex
    safe_filename = re.sub(r"[^A-Za-z0-9_.-]+", "_", filename)
    path = UPLOAD_DIR / f"{file_id}_{safe_filename}"
    path.write_bytes(content)
    (UPLOAD_DIR / f"{file_id}.json").write_text(
        json.dumps(
            {"file_id": file_id, "filename": filename, "path": str(path)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return file_id


def table_schema_inspect(file_id: str) -> TableSchemaInspectResult:
    path = _file_path(file_id)
    metadata = json.loads((UPLOAD_DIR / f"{file_id}.json").read_text(encoding="utf-8"))
    df = _read_dataframe(path)

    columns: list[ColumnProfile] = []
    for column in df.columns:
        series = df[column]
        samples = [
            _json_default(value)
            for value in series.dropna().head(5).tolist()
        ]
        columns.append(
            ColumnProfile(
                name=str(column),
                pandas_type=str(series.dtype),
                duckdb_type=_duckdb_type(series.dtype),
                semantic_type=_semantic_type(str(column), series.dtype),
                null_count=int(series.isna().sum()),
                unique_count=int(series.nunique(dropna=True)),
                sample_values=samples,
            )
        )

    return TableSchemaInspectResult(
        file_id=file_id,
        filename=metadata["filename"],
        table_name=TABLE_NAME,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns=columns,
        preview_rows=json.loads(
            df.head(5).to_json(orient="records", force_ascii=False, default_handler=str)
        ),
    )


def _schema_prompt(schema_info: TableSchemaInspectResult) -> str:
    compact = schema_info.model_dump(exclude={"preview_rows"})
    return json.dumps(compact, ensure_ascii=False, default=_json_default)


def _fallback_sql(question: str, schema_info: TableSchemaInspectResult) -> SQLGenerateResult:
    metric = next((c.name for c in schema_info.columns if c.semantic_type == "metric"), None)
    dimension = next((c.name for c in schema_info.columns if c.semantic_type == "dimension"), None)
    date_col = next((c.name for c in schema_info.columns if c.semantic_type == "date"), None)

    if metric and date_col and any(token in question for token in ["趋势", "每月", "月份", "月度"]):
        sql = (
            f"SELECT date_trunc('month', {date_col}) AS month, SUM({metric}) AS total_{metric} "
            f"FROM {TABLE_NAME} GROUP BY 1 ORDER BY 1 LIMIT 100"
        )
        chart = {"enabled": True, "type": "line", "x": "month", "y": f"total_{metric}", "title": "月度趋势"}
    elif metric and dimension:
        sql = (
            f"SELECT {dimension}, SUM({metric}) AS total_{metric} "
            f"FROM {TABLE_NAME} GROUP BY {dimension} ORDER BY total_{metric} DESC LIMIT 20"
        )
        chart = {"enabled": True, "type": "bar", "x": dimension, "y": f"total_{metric}", "title": "分组汇总"}
    else:
        sql = f"SELECT * FROM {TABLE_NAME} LIMIT 20"
        chart = {"enabled": False, "type": "table", "title": "数据预览"}

    return SQLGenerateResult(sql=sql, reason="模型不可用时的保守默认查询。", chart=chart)


async def sql_generate(question: str, schema_info: TableSchemaInspectResult) -> SQLGenerateResult:
    system = (
        "你是严谨的数据分析 SQL 生成器。只生成 DuckDB SELECT 查询。\n"
        f"唯一可查询表名是 {TABLE_NAME}。\n"
        "字段名必须来自 schema。禁止 INSERT/UPDATE/DELETE/DROP/CREATE/COPY/PRAGMA/LOAD。\n"
        "请输出 JSON：{\"sql\": \"...\", \"reason\": \"...\", \"chart\": {\"enabled\": true, \"type\": \"bar|line|pie|scatter|table\", \"x\": \"列名\", \"y\": \"列名\", \"title\": \"标题\"}}。"
    )
    user = f"用户问题：{question}\n\nschema：{_schema_prompt(schema_info)}"
    try:
        model = get_model(settings.DEFAULT_MODEL)
        response = await model.ainvoke([SystemMessage(content=system), HumanMessage(content=user)])
        parsed = _safe_json_loads(str(response.content))
        if not parsed or not parsed.get("sql"):
            return _fallback_sql(question, schema_info)
        return SQLGenerateResult(
            sql=str(parsed["sql"]).strip().rstrip(";"),
            reason=str(parsed.get("reason") or "根据用户问题和表结构生成查询。"),
            chart=parsed.get("chart") if isinstance(parsed.get("chart"), dict) else None,
        )
    except Exception:
        return _fallback_sql(question, schema_info)


def sql_safety_check(sql: str) -> None:
    normalized = re.sub(r"'.*?'", "''", sql.lower(), flags=re.DOTALL)
    statements = [part.strip() for part in normalized.split(";") if part.strip()]
    if len(statements) != 1:
        raise HTTPException(status_code=400, detail="只允许执行单条 SELECT SQL")
    if not statements[0].startswith(("select", "with")):
        raise HTTPException(status_code=400, detail="只允许执行 SELECT/CTE 查询")
    tokens = set(re.findall(r"[a-z_]+", statements[0]))
    blocked = sorted(tokens & BLOCKED_SQL_KEYWORDS)
    if blocked:
        raise HTTPException(status_code=400, detail=f"SQL 包含禁止关键字：{blocked}")


def sql_execute(file_id: str, sql: str, max_rows: int = 100) -> SQLExecuteResult:
    try:
        import duckdb
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="执行分析需要安装 duckdb：pip3 install duckdb",
        ) from exc

    sql_safety_check(sql)
    df = _read_dataframe(_file_path(file_id))
    conn = duckdb.connect(database=":memory:")
    try:
        conn.register(TABLE_NAME, df)
        result_df = conn.execute(sql).fetchdf()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"DuckDB SQL 执行失败：{exc}") from exc
    finally:
        conn.close()

    truncated = len(result_df) > max_rows
    preview_df = result_df.head(max_rows)
    rows = json.loads(
        preview_df.to_json(orient="records", force_ascii=False, default_handler=str)
    )
    return SQLExecuteResult(
        columns=[str(column) for column in result_df.columns],
        rows=rows,
        row_count=int(len(result_df)),
        truncated=truncated,
    )


def chart_generate(
    query_result: SQLExecuteResult,
    chart_hint: dict[str, Any] | None,
    enable_chart: bool = True,
) -> ChartGenerateResult | None:
    if not enable_chart:
        return None
    if not chart_hint or chart_hint.get("enabled") is False:
        return ChartGenerateResult(enabled=False, type="table", title="查询结果")

    x = chart_hint.get("x")
    y = chart_hint.get("y")
    chart_type = chart_hint.get("type") or "table"
    if x not in query_result.columns or (y and y not in query_result.columns):
        return ChartGenerateResult(enabled=False, type="table", title="查询结果")

    config = {
        "title": chart_hint.get("title") or "数据分析图表",
        "type": chart_type,
        "x": x,
        "y": y,
        "data": query_result.rows,
    }
    return ChartGenerateResult(
        enabled=True,
        type=chart_type,
        title=config["title"],
        x=x,
        y=y,
        config=config,
    )


async def markdown_report_generate(
    question: str,
    schema_info: TableSchemaInspectResult,
    sql_info: SQLGenerateResult,
    query_result: SQLExecuteResult,
    chart: ChartGenerateResult | None,
) -> str:
    result_preview = json.dumps(
        query_result.model_dump(),
        ensure_ascii=False,
        default=_json_default,
    )
    chart_text = json.dumps(chart.model_dump(), ensure_ascii=False) if chart else "未生成图表"
    system = (
        "你是数据分析师，请基于 SQL 查询结果生成中文 Markdown 分析报告。"
        "不要编造结果中不存在的数字。报告包含：数据概览、分析方法、关键发现、建议。"
    )
    user = (
        f"用户问题：{question}\n"
        f"数据行列：{schema_info.row_count} 行，{schema_info.column_count} 列\n"
        f"SQL：{sql_info.sql}\n"
        f"SQL 目的：{sql_info.reason}\n"
        f"查询结果：{result_preview}\n"
        f"图表：{chart_text}"
    )
    try:
        model = get_model(settings.DEFAULT_MODEL)
        response = await model.ainvoke([SystemMessage(content=system), HumanMessage(content=user)])
        content = str(response.content).strip()
        if content:
            return content
    except Exception:
        pass

    rows = query_result.rows[:5]
    return (
        "# 数据分析报告\n\n"
        f"## 分析问题\n\n{question}\n\n"
        "## 分析方法\n\n"
        f"使用 DuckDB 执行如下查询：\n\n```sql\n{sql_info.sql}\n```\n\n"
        "## 查询结果概览\n\n"
        f"- 返回列：{', '.join(query_result.columns)}\n"
        f"- 结果行数：{query_result.row_count}\n"
        f"- 是否截断展示：{'是' if query_result.truncated else '否'}\n\n"
        "## 结果样例\n\n"
        f"```json\n{json.dumps(rows, ensure_ascii=False, indent=2, default=_json_default)}\n```\n\n"
        "## 后续建议\n\n"
        "可以继续围绕异常值、趋势变化、分组对比和缺失值质量做进一步追问。"
    )


async def analyze_file(
    file_id: str,
    question: str,
    enable_chart: bool = True,
    max_rows: int = 100,
) -> DataAnalysisResponse:
    schema_info = table_schema_inspect(file_id)
    sql_info = await sql_generate(question, schema_info)
    query_result = sql_execute(file_id, sql_info.sql, max_rows=max_rows)
    chart = chart_generate(query_result, sql_info.chart, enable_chart=enable_chart)
    report = await markdown_report_generate(
        question=question,
        schema_info=schema_info,
        sql_info=sql_info,
        query_result=query_result,
        chart=chart,
    )
    return DataAnalysisResponse(
        file_id=file_id,
        question=question,
        schema_info=schema_info,
        sql_info=sql_info,
        query_result=query_result,
        chart=chart,
        report_markdown=report,
    )

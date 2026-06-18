from dataclasses import asdict
from typing import Annotated, Any

from langchain_core.tools import tool
from pydantic import Field

from app.ai.rag.chromaClient import hand_book_vector_store
from app.ai.tools.tool_result import (
    instrument_tool,
    normalize_name,
    tool_need_more_info,
    tool_not_found,
    tool_success,
)
from app.core.config import settings
from app.db.database import async_session_maker
from app.db.repository.department_repo import DepartmentRepository
from app.db.repository.employee_repo import EmployeeRepository


@tool
@instrument_tool("get_user_info")
async def get_user_info(
    user_name: Annotated[
        str,
        Field(
            description=(
                "要查询的员工姓名本身，例如「林小满」。"
                "只填姓名，不要包含『的』『手机号』『工号』『所在部门』等任何额外文字或标点。"
            )
        ),
    ],
) -> dict:
    """
       根据用户姓名获取用户基本信息。
       参数:
           user_name: 用户的姓名（仅姓名本身）
       返回:
           包含 status/data/message 的结构化结果
       """
    name = normalize_name(user_name)
    if not name:
        return tool_need_more_info("请提供要查询的员工姓名。")
    async with async_session_maker() as session:
        employee = await EmployeeRepository.get_employee_by_name(session, name=name)  # 调用仓储层异步方法，根据姓名查询员工数据，返回Employee数据类实例；
        if not employee:
            return tool_not_found(f"未找到姓名为「{name}」的员工。")
        return tool_success(asdict(employee))


@tool
@instrument_tool("get_user_department")
async def get_user_department(
    user_name: Annotated[
        str,
        Field(
            description=(
                "要查询所属部门的员工姓名本身，例如「林小满」。"
                "只填姓名，不要包含『的』『所在部门』『部门』等任何额外文字或标点。"
            )
        ),
    ],
) -> dict:
    """
        根据用户姓名查询所属部门。
        参数:
            user_name: 用户的姓名（仅姓名本身）
        返回:
            包含 status/data/message 的结构化结果
        """
    name = normalize_name(user_name)
    if not name:
        return tool_need_more_info("请提供要查询部门的员工姓名。")
    async with async_session_maker() as session:
        employee = await EmployeeRepository.get_employee_by_name(session, name=name)
        if not employee:
            return tool_not_found(f"未找到姓名为「{name}」的员工。")

        department = await DepartmentRepository.get_department(session, department_id=employee.department_id)
        if not department:
            return tool_not_found(f"员工「{name}」未关联到有效部门。")

        return tool_success(asdict(department))


def _handbook_fallback_search(query: str, k: int) -> list[Any]:
    """后处理不可用时回退到原始向量检索。"""
    return hand_book_vector_store.similarity_search(query, k=k)


@tool
@instrument_tool("search_handbook")
async def search_handbook(
    query: Annotated[
        str,
        Field(
            description=(
                "用于检索公司手册/知识库的查询关键词或问题描述，使用自然语言，"
                "应聚焦待检索的主题（如「报销流程」「年假天数」），不要附带无关的寒暄。"
            )
        ),
    ],
) -> dict:
    """
        根据关键词搜索公司手册内容。
        参数:
            query: 搜索关键词
        返回:
            包含 status/data/message 的结构化结果
        """
    """ Check the employee handbook and the internal rules and regulations of the company """
    normalized_query = normalize_name(query)
    if not normalized_query:
        return tool_need_more_info("请提供要在公司手册中检索的关键词或问题。")

    k = settings.RAG_HANDBOOK_TOOL_K
    docs: list[Any] = []
    if settings.RAG_HANDBOOK_TOOL_USE_POSTPROCESS:
        # 复用检索后处理（相似度过滤 + 去重 + 重排），失败时回退原始检索，保证可用性
        try:
            from app.ai.rag.rag_service import retrieve_relevant_documents

            docs = retrieve_relevant_documents(query=normalized_query, k=k)
        except Exception:
            docs = _handbook_fallback_search(normalized_query, k)
    else:
        docs = _handbook_fallback_search(normalized_query, k)

    if not docs:
        return tool_not_found("公司手册中未检索到相关内容。")

    content = "\n\n".join(doc.page_content for doc in docs)
    return tool_success(content, message=f"命中 {len(docs)} 个相关片段。")





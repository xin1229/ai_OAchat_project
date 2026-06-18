from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional
from app.db.models.employee import Employee
from sqlmodel import select


class EmployeeRepository:
    @classmethod
    async def create_employee(cls, session:AsyncSession, employee:Employee) -> Employee:
        session.add(employee)
        await session.commit()
        await session.refresh(employee)
        return employee

    @classmethod
    async def get_employee(cls, session:AsyncSession, employee_id:int) -> Optional[Employee]:
        result = await session.execute(
            select(Employee).where(Employee.id == employee_id)
        )
        return result.scalars().first()

    # LLM 常给姓名多带的尾缀，精确查不到时逐个剥离重试
    _NAME_SUFFIXES = ("的部门", "所在部门", "同学", "老师", "先生", "女士", "的")

    @classmethod
    async def _exact_by_name(cls, session: AsyncSession, name: str) -> Optional[Employee]:
        result = await session.execute(
            select(Employee).where(Employee.name == name)
        )
        return result.scalars().first()

    @classmethod
    async def get_employee_by_name(cls, session:AsyncSession, name:str) ->Optional[Employee]:
        if not name:
            return None

        # 1) 原样精确匹配
        employee = await cls._exact_by_name(session, name)
        if employee:
            return employee

        # 2) 去空白后精确匹配（容忍前后多余空格）
        stripped = name.strip()
        if stripped and stripped != name:
            employee = await cls._exact_by_name(session, stripped)
            if employee:
                return employee
        stripped = stripped or name

        # 3) 剥离常见尾缀后精确匹配（容忍「林小满的」「林小满所在部门」等）
        for suffix in cls._NAME_SUFFIXES:
            if stripped.endswith(suffix):
                trimmed = stripped[: -len(suffix)].strip()
                if trimmed:
                    employee = await cls._exact_by_name(session, trimmed)
                    if employee:
                        return employee
                    stripped = trimmed
                break

        # 4) 模糊匹配兜底（容忍只给部分姓名），唯一命中才返回，避免误匹配
        if stripped:
            result = await session.execute(
                select(Employee).where(Employee.name.like(f"%{stripped}%"))
            )
            matches = result.scalars().all()
            if len(matches) == 1:
                return matches[0]
        return None

    @classmethod
    async def get_all_employees(cls,session:AsyncSession) -> List[Employee]:
        result = await session.execute(select(Employee))
        return result.scalars().all()

    @classmethod
    async def update_employee(cls, session:AsyncSession,employee_id:int,employee_data:dict) -> Optional[Employee]:   # Optional[Employee] ≡ Employee | None
        employee = await cls.get_employee(session,employee_id)
        if employee:
            for key, value in employee_data.items():
                setattr(employee, key, value)
            await session.commit()
            await session.refresh(employee)
        return employee


    @classmethod
    async def delete_employee(cls, session:AsyncSession,employee_id:int) -> bool:
        employee = await cls.get_employee(session,employee_id)
        if employee:
            await session.delete(employee)
            await session.commit()
            return True
        return False
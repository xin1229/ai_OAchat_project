from typing import List

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import Session, select
from app.db.models.department import Department


class DepartmentRepository:
    # 创建部门
    @classmethod
    async def create_department(cls, session:AsyncSession, department: Department)-> Department:
        session.add(department)
        await session.commit()
        await session.refresh(department)
        return department

    # 查询单个部门
    @classmethod
    async def get_department(cls, session:AsyncSession, department_id:int) -> Department:
        result = await session.execute(
            select(Department).where(Department.id == department_id)
        )
        return result.scalars().first()

    # 查询所有部门
    @classmethod
    async def get_all_departments(cls, session:AsyncSession) -> List[Department]:
        result = await session.execute(select(Department))
        return result.scalars().all()  # .all()：提取所有结果为列表

    # 更新部门
    @classmethod
    async def update_department(cls, session:AsyncSession, department_id:int, department_data:dict)-> Department:
        department = await cls.get_department(session,department_id)
        if department:
            for key, value in department_data.items():
                setattr(department, key, value)    # 动态更新字段值
            await session.commit()
            await session.refresh(department)
        return department

    @classmethod
    async def delete_department(cls, session:AsyncSession, department_id:int)-> int:
        department = await cls.get_department(session,department_id)
        if department:
            await session.delete(department)
            await session.commit()
            return 1
        return 0



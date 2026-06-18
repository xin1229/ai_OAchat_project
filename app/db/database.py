"""
database connection
"""
from functools import wraps     # 装饰器必备，保留被装饰函数的原信息（函数名 / 注释等），避免装饰器污染原函数属性。
from typing import Annotated, AsyncGenerator

import asyncmy
from fastapi import Depends     # 用于自动注入数据库会话到接口函数，无需手动创建 / 关闭会话；
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy.ext.asyncio import  AsyncSession
from app.core.config import settings

from sqlmodel import SQLModel

engine = create_async_engine(
    settings.DATABASE_URL,
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
    pool_recycle=settings.DB_POOL_RECYCLE,
    pool_pre_ping=settings.DB_POOL_PRE_PING,
)

async_session_maker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def _ensure_mysql_database_exists() -> None:
    """Create the configured MySQL database before SQLModel creates tables."""
    url = make_url(settings.DATABASE_URL)
    if not url.drivername.startswith("mysql"):
        return

    database_name = url.database
    if not database_name:
        return

    conn = await asyncmy.connect(
        host=url.host or "127.0.0.1",
        port=url.port or 3306,
        user=url.username,
        password=url.password or "",
        charset=url.query.get("charset", "utf8mb4"),
        autocommit=True,
        connect_timeout=10,
    )
    try:
        async with conn.cursor() as cursor:
            await cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{database_name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
    finally:
        conn.close()


async def _create_known_tables_with_asyncmy() -> None:
    """Fallback for local environments missing SQLAlchemy's greenlet dependency."""
    url = make_url(settings.DATABASE_URL)
    if not url.drivername.startswith("mysql") or not url.database:
        raise RuntimeError("Raw table creation fallback only supports MySQL URLs.")

    conn = await asyncmy.connect(
        host=url.host or "127.0.0.1",
        port=url.port or 3306,
        user=url.username,
        password=url.password or "",
        database=url.database,
        charset=url.query.get("charset", "utf8mb4"),
        autocommit=True,
        connect_timeout=10,
    )
    try:
        async with conn.cursor() as cursor:
            await cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS department (
                    id INT NOT NULL AUTO_INCREMENT,
                    name VARCHAR(255) NOT NULL,
                    parent_id INT NOT NULL DEFAULT 0,
                    manager_id INT NOT NULL DEFAULT 0,
                    create_time DATETIME NULL DEFAULT CURRENT_TIMESTAMP,
                    edit_time DATETIME NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    PRIMARY KEY (id),
                    KEY ix_department_id (id),
                    KEY ix_department_name (name),
                    KEY ix_department_parent_id (parent_id),
                    KEY ix_department_manager_id (manager_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
            await cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS employee (
                    id INT NOT NULL AUTO_INCREMENT,
                    name VARCHAR(50) NOT NULL,
                    employee_no VARCHAR(50) NOT NULL,
                    gender VARCHAR(10) NOT NULL,
                    department_id INT NOT NULL DEFAULT 0,
                    position VARCHAR(50) NOT NULL,
                    phone VARCHAR(11) NOT NULL,
                    email VARCHAR(50) NOT NULL,
                    status INT NOT NULL DEFAULT 0,
                    entry_date VARCHAR(50) NOT NULL,
                    create_time DATETIME NULL DEFAULT CURRENT_TIMESTAMP,
                    edit_time DATETIME NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    PRIMARY KEY (id),
                    KEY ix_employee_id (id),
                    KEY ix_employee_name (name),
                    KEY ix_employee_employee_no (employee_no),
                    KEY ix_employee_department_id (department_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
    finally:
        conn.close()


# 基于 SQLModel 框架，异步创建数据库及所有定义好的表结构
async def create_db_and_tables():
    await _ensure_mysql_database_exists()
    try:
        async with engine.begin() as conn:          # 通过异步引擎创建一个带事务的数据库连接
            await conn.run_sync(SQLModel.metadata.create_all)
    except ValueError as exc:
        if "greenlet" not in str(exc):
            raise
        await _create_known_tables_with_asyncmy()
        # SQLModel 的create_all是同步方法，使用run_sync适配到异步上下文
        # run_sync() 是 SQLAlchemy 异步连接的专属方法，「在异步上下文里，安全执行同步的 SQL 操作」，完美适配同步建表方法
        # 执行逻辑：自动扫描项目中所有继承SQLModel的模型类，根据类的字段定义，在数据库中创建对应的表结构，表不存在则创建，已存在则跳过，不会重复创建。




# FastAPI 中数据库会话注入
# get_async_session 生成器函数，AsyncGenerator：标注返回类型为异步生成器
async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_maker.begin() as session:      # 通过会话工厂创建一个带自动事务的异步会话实例；
        # begin() 关键字：核心，开启自动事务模式，会话结束时会自动处理提交 / 回滚
        yield session    # 生成会话实例，把session注入到调用这个依赖的接口函数中，接口执行完成后，自动退出上下文，释放会话连接。



SessionDep = Annotated[AsyncSession, Depends(get_async_session)] # 封装依赖，简化接口函数的参数写法



# 事务装饰器
# 是对「依赖注入」方式的补充方案，和上面的SessionDep是平级的两种数据库操作方式
# 本质：把「会话创建、事务提交 / 回滚、异常处理」的逻辑封装成装饰器，被装饰的函数无需关心数据库会话的管理。
def db_session(f):
    @wraps(f)
    async def wrapper(*args, **kwargs):
        async with async_session_maker() as session:    # 没有begin，是手动事务模式
            try:
                result = f(session, *args, **kwargs)
                await session.commit()
                return result
            except:
                await session.rollback()
                raise
    return wrapper




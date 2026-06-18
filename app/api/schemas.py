from pydantic import BaseModel


class UserBase(BaseModel):
    username: str
    email: str

class UserCreate(UserBase):
    password: str

class User(UserBase):
    id: int
    class Config:
        orm_mode = True  #  Pydantic 适配 ORM 框架（SQLAlchemy/SQLModel）的关键配置
        # 允许 Pydantic 直接从 ORM 实例（如数据库查询返回的 User 模型对象）中读取属性，而非仅支持字典；
        # 没有该配置时，FastAPI 无法直接将 ORM 实例转为 User 模型（会报 “不是字典” 的错误）
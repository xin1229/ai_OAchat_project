from sqlmodel import SQLModel, Field
from datetime import datetime

# 「抽象基类」，不会被映射为数据库表，而是作为 “父类” 被其他业务模型继承
class DBBaseModel(SQLModel):
    create_time:datetime |None = Field(default=datetime.now,title='创建时间')
    edit_time:datetime | None = Field(default=datetime.now,title='更新时间')
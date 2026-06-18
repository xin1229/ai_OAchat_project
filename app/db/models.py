from sqlalchemy import Integer,String
from sqlalchemy.orm import Mapped,mapped_column

from app.db import Base

class User(Base):
    __tablename__ = 'user'
    id:Mapped[int] = mapped_column(Integer,primary_key=True, autoincrement=True)
    name:Mapped[str] = mapped_column(String(100),unique=True)
    email:Mapped[str] = mapped_column(String(100))
    password:Mapped[str] = mapped_column(String(200),unique=True)
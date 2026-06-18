from sqlmodel import Field
from dataclasses import dataclass

from app.db.models.base import DBBaseModel

@dataclass
class Department(DBBaseModel,table=True):
    __tablename__ = 'department'
    id : int = Field(primary_key=True,index=True,description='department id')
    name : str = Field(index=True,description='department name')
    parent_id: int = Field(index=True,description='parent department id')
    manager_id : int = Field(index=True,description='manager department id')
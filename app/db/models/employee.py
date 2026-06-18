from sqlmodel import Field,SQLModel
from dataclasses import dataclass
from app.db.models.base import DBBaseModel

@ dataclass
class Employee(DBBaseModel,table=True):
    __tablename__ = 'employee'
    id: int = Field(primary_key=True,index=True,description='employee id')
    name: str = Field(max_length=50,index=True,description='employee name')
    employee_no:str = Field(max_length=50,index=True,description='employee no')
    gender:str = Field(max_length=10,description='0-unknown 1-male 2-female')
    department_id: int = Field(default=0, description="department id")
    position: str = Field(max_length=50, description="position")
    phone: str = Field(max_length=11, description="phone")
    email: str = Field(max_length=50, description="email")
    status: int = Field(default=0, description="status: 1-trial 2-active 3-terminated")
    entry_date: str = Field(max_length=50, description="entry date")
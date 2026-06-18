from fastapi import APIRouter, status, HTTPException
from app.db.database import SessionDep

from app.db.models.employee import Employee
from app.db.repository.employee_repo import EmployeeRepository

employee_router = APIRouter(prefix="/employee",tags=["employee"])

@employee_router.post("/add",response_model=Employee, status_code=status.HTTP_201_CREATED)
async def add_employee(employee: Employee,session:SessionDep):
    try:
        await EmployeeRepository.create_employee(session,employee)
        return {'message':'employee created'}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,detail=str(e))


@employee_router.get("/get/{employee_id}",response_model=Employee)
async def get_employee(employee_id:int,session:SessionDep):
    result = await EmployeeRepository.get_employee(session,employee_id)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail='Employee not found')
    return result


@employee_router.get("/get/{employee_name}",response_model=Employee)
async def get_employee_by_name(employee_name:str,session:SessionDep):
    result = await EmployeeRepository.get_employee_by_name(session,employee_name)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail='Employee not found')
    return result


@employee_router.put("/get_all",response_model=Employee)
async def get_all_employee(session:SessionDep):
    return await EmployeeRepository.get_all_employees(session)


@employee_router.put("/update/{employee_id}",response_model=Employee)
async def update_employee(employee_id:int,employee_data:dict,employee: Employee,session:SessionDep):
    result = await EmployeeRepository.update_employee(session,employee_id,employee_data)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail='Employee not found')
    else:
        return result

@employee_router.delete("/{employee_id}",status_code=status.HTTP_204_NO_CONTENT)
async def delete_employee(employee_id:int,session:SessionDep):
    result = await EmployeeRepository.delete_employee(session,employee_id)
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail='Employee not found')
    return "employee deleted"





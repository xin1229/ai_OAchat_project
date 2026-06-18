"""Database models registered with SQLModel metadata."""

from app.db.models.department import Department
from app.db.models.employee import Employee

__all__ = ["Department", "Employee"]

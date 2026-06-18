from sqlalchemy.orm import Session

from app.api.schemas import UserCreate
from app.db import models


def create_user(db:Session, user:UserCreate):
    db_user = models.User(
        username=user.username,
        email=user.email,
        password=user.password+'_hashed'
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user
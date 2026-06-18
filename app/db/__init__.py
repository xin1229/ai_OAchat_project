from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base

SQLALCHEMY_DATABASE_URI = 'sqlite:///db.sqlite3'

engine = create_engine(SQLALCHEMY_DATABASE_URI,connect_args={"check_same_thread":False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
# autocommit=False：关闭自动提交，所有数据库操作需要手动调用 session.commit() 才能生效
# autoflush=False：关闭自动刷新，避免会话在未提交时自动向数据库发送 SQL 语句，提升操作灵活性；
# bind=engine：将会话工厂绑定到之前创建的 engine 引擎

Base = declarative_base()
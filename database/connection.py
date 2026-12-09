# database/connection.py
# Kết nối Microsoft SQL Server (SSMS) qua pyodbc & SQLAlchemy — hệ thống chỉ dùng SQL Server
import os
import urllib.parse
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

load_dotenv()

# Cấu hình từ .env
MSSQL_SERVER = os.getenv("MSSQL_SERVER", r"localhost\SQLEXPRESS")
MSSQL_DATABASE = os.getenv("MSSQL_DATABASE", "traffic_ai_db")
MSSQL_DRIVER = os.getenv("MSSQL_DRIVER", "ODBC Driver 17 for SQL Server")
MSSQL_TRUSTED = os.getenv("MSSQL_TRUSTED_CONNECTION", "yes").lower() == "yes"
MSSQL_USER = os.getenv("MSSQL_USER", "")
MSSQL_PASSWORD = os.getenv("MSSQL_PASSWORD", "")

# Windows Authentication (mặc định của SSMS trên máy cục bộ) hoặc tài khoản SQL Server (VD sa)
_auth = "Trusted_Connection=yes;" if MSSQL_TRUSTED else f"UID={MSSQL_USER};PWD={MSSQL_PASSWORD};"
_conn_str = (
    f"DRIVER={{{MSSQL_DRIVER}}};SERVER={MSSQL_SERVER};DATABASE={MSSQL_DATABASE};"
    f"{_auth}TrustServerCertificate=yes;"
)
engine = create_engine(
    f"mssql+pyodbc:///?odbc_connect={urllib.parse.quote_plus(_conn_str)}",
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=3600,
)

# Kiểm tra kết nối ngay khi khởi động: không kết nối được thì DỪNG kèm hướng dẫn (không lặng lẽ chạy CSDL khác)
try:
    with engine.connect() as conn:
        db_name = conn.execute(text("SELECT DB_NAME()")).scalar()
except Exception as e:
    raise RuntimeError(
        f"Không kết nối được SQL Server `{MSSQL_SERVER}`, CSDL `{MSSQL_DATABASE}`.\n"
        "  - Dịch vụ SQL Server đã chạy chưa? (services.msc -> SQL Server (SQLEXPRESS))\n"
        "  - Đã tạo CSDL bằng database/traffic_ai_schema.sql chưa?\n"
        f"  - Đã cài `{MSSQL_DRIVER}` chưa? Kiểm tra MSSQL_* trong file .env\n"
        f"Lỗi gốc: {e}"
    ) from e
print(f"✅ Đã kết nối SQL Server: `{db_name}` trên `{MSSQL_SERVER}`")

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
class Base(DeclarativeBase):
    """Lớp gốc của các model ORM (cú pháp SQLAlchemy 2.0: Mapped[...] + mapped_column)."""


def get_db():
    """Dependency cung cấp db session cho mỗi request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

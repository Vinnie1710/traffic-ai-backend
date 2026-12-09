# database/accounts.py
# Tài khoản: băm / kiểm tra mật khẩu, sinh mật khẩu tạm, cấu hình tài khoản quản trị đầu tiên và đăng ký.
import hashlib
import hmac
import os
import secrets
import string

from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models import User

# Tài khoản quản trị đầu tiên: chỉ tạo khi hệ thống CHƯA có quản trị viên nào (database/seed_data.py).
#   ADMIN_EMAIL / ADMIN_PASSWORD trong .env; không đặt ADMIN_PASSWORD -> sinh mật khẩu ngẫu nhiên, in 1 lần ra console.
ADMIN_EMAIL = (os.getenv("ADMIN_EMAIL") or "admin@gmail.com").strip().lower()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD") or ""
# Mật khẩu mặc định của các phiên bản cũ: còn dùng thì cảnh báo khi khởi động
LEGACY_DEFAULT_PASSWORD = "123456"

# Tài khoản tự đăng ký phải được quản trị viên kích hoạt mới đăng nhập được.
# AUTO_APPROVE_REGISTRATION=1: kích hoạt ngay (chỉ nên dùng khi chạy demo trên máy cá nhân).
AUTO_APPROVE_REGISTRATION = os.getenv("AUTO_APPROVE_REGISTRATION", "0").strip().lower() in ("1", "true", "yes")

# Mật khẩu tạm: bỏ các ký tự dễ nhầm (0/O, 1/l/I) để đọc cho người dùng không bị sai
_PASSWORD_ALPHABET = "".join(c for c in string.ascii_letters + string.digits if c not in "0O1lI")


# ── Mật khẩu (PBKDF2 có sẵn trong thư viện chuẩn, không cần cài thêm) ───────
def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256$200000${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)   # so sánh thời gian hằng
    except (ValueError, AttributeError):
        return False


def random_password(length: int) -> str:
    """Mật khẩu tạm ngẫu nhiên (an toàn mật mã), không có ký tự dễ nhầm."""
    return "".join(secrets.choice(_PASSWORD_ALPHABET) for _ in range(length))


# ── Quản trị viên ───────────────────────────────────────────────────────────
def active_admin_count(db: Session) -> int:
    return db.query(func.count(User.id)).filter(User.role == "admin", User.is_active == True).scalar() or 0  # noqa: E712

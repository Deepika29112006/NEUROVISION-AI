"""Safe local authentication module for NEUROVISION AI.

Uses Python's standard library SQLite database and salted PBKDF2-HMAC-SHA256
password hashing with constant-time comparison (``hmac.compare_digest``).

Important:
    This provides local prototype authentication for hackathon demonstrations
    only. It is NOT a production or HIPAA-compliant clinical identity system.
    No default/fake user accounts or patient records are created.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DATA_DIR = PROJECT_ROOT / "app_data"
DEFAULT_DB_PATH = APP_DATA_DIR / "neurovision.db"

PBKDF2_ITERATIONS = 200_000
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection and ensure the users table exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            password_salt TEXT NOT NULL,
            role_label TEXT NOT NULL DEFAULT 'Research User',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    if salt_hex is None:
        salt_bytes = secrets.token_bytes(16)
        salt_hex = salt_bytes.hex()
    else:
        salt_bytes = bytes.fromhex(salt_hex)

    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        PBKDF2_ITERATIONS,
    )
    return derived.hex(), salt_hex


def verify_password(password: str, stored_hash: str, stored_salt: str) -> bool:
    """Verify a password using constant-time digest comparison."""
    computed_hash, _ = hash_password(password, stored_salt)
    return hmac.compare_digest(computed_hash, stored_hash)


def register_user(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
    role_label: str = "Research User",
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate and register a new local user account."""
    clean_name = (full_name or "").strip()
    clean_email = (email or "").strip().lower()
    clean_role = (role_label or "Research User").strip()

    if len(clean_name) < 2:
        return False, "Please enter your full name (at least 2 characters).", None
    if not EMAIL_PATTERN.match(clean_email):
        return False, "Please enter a valid email address.", None
    if len(password or "") < 8:
        return False, "Password must be at least 8 characters long.", None
    if password != confirm_password:
        return False, "Passwords do not match.", None

    pw_hash, pw_salt = hash_password(password)
    created_at = datetime.now().isoformat(timespec="seconds")

    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO users (full_name, email, password_hash, password_salt, role_label, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_name, clean_email, pw_hash, pw_salt, clean_role, created_at),
        )
        conn.commit()
        user_id = int(cur.lastrowid)
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists. Please log in.", None
    finally:
        conn.close()

    return (
        True,
        "Account created successfully.",
        {
            "id": user_id,
            "full_name": clean_name,
            "email": clean_email,
            "role_label": clean_role,
            "created_at": created_at,
        },
    )


def authenticate_user(
    email: str,
    password: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Authenticate an existing local user by email and password."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        return False, "Please enter both email and password.", None

    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT id, full_name, email, password_hash, password_salt, role_label, created_at "
            "FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
    finally:
        conn.close()

    if row is None or not verify_password(password, row["password_hash"], row["password_salt"]):
        return False, "Invalid email or password.", None

    return (
        True,
        "Login successful.",
        {
            "id": int(row["id"]),
            "full_name": str(row["full_name"]),
            "email": str(row["email"]),
            "role_label": str(row["role_label"]),
            "created_at": str(row["created_at"]),
        },
    )

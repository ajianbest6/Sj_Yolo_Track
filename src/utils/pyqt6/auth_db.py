# cd src
# python -m utils.pyqt6.login

import sqlite3
from pathlib import Path
from contextlib import contextmanager
from utils import DB_PATH  # 假设 DB_PATH 是一个 Path 对象

class AuthDatabase:
    def __init__(self, db_path: Path = None) -> None:
        self.db_path: Path = db_path or (DB_PATH / "usere.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        except Exception:
            conn.rollback()
            raise
        else:
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.get_connection() as conn:
            conn.execute("PRAGMA foreign_keys = OFF")
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            ''')

    def register_user(self, username: str, password: str) -> bool:
        try:
            with self.get_connection() as conn:
                conn.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    (username.strip(), password)
                )
            return True
        except sqlite3.IntegrityError:
            return False  # 用户名已存在

    def authenticate_user(self, username: str, password: str) -> bool:
        username = username.strip()
        if not username or not password:
            return False

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT password FROM users WHERE username = ?",
                    (username,)
                )
                result = cursor.fetchone()

            if result:
                stored_password = result[0]
                return password == stored_password
            return False
        except Exception:
            return False

    def user_exists(self, username: str) -> bool:
        username = username.strip()
        if not username:
            return False

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT 1 FROM users WHERE username = ? LIMIT 1",
                    (username,)
                )
                return cursor.fetchone() is not None
        except Exception:
            return False

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()  # 可扩展为清理资源
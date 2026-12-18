"""Create a local single-user Streamlit secrets file for this prototype."""

from __future__ import annotations

import getpass
import hashlib
import os
import re
import secrets
from pathlib import Path


def main() -> None:
    username = input("Choose a username (letters, digits, _ or -): ").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,48}", username):
        raise SystemExit("Use 3–48 letters, digits, underscores, or hyphens for the username.")

    password = getpass.getpass("Choose a password (at least 12 characters): ")
    confirmation = getpass.getpass("Re-enter password: ")
    if len(password) < 12:
        raise SystemExit("Password must be at least 12 characters.")
    if password != confirmation:
        raise SystemExit("Passwords did not match.")

    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000).hex()
    project_dir = Path(__file__).resolve().parent
    secrets_dir = project_dir / ".streamlit"
    secrets_dir.mkdir(mode=0o700, exist_ok=True)
    secrets_file = secrets_dir / "secrets.toml"
    if secrets_file.exists():
        raise SystemExit(f"{secrets_file} already exists. It was left unchanged.")

    contents = (
        f"[users.{username}]\n"
        f'salt = "{salt.hex()}"\n'
        f'password_hash = "{password_hash}"\n'
    )
    secrets_file.write_text(contents, encoding="utf-8")
    os.chmod(secrets_file, 0o600)
    print(f"Local login created. Secrets saved to {secrets_file}")
    print("Restart Streamlit and sign in with the username and password you chose.")


if __name__ == "__main__":
    main()

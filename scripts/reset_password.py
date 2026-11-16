#!/usr/bin/env python3
"""
Secure Administrative Password Reset CLI for Enterprise RAG.
Allows owner to reset user/admin passwords securely without printing passwords in terminal logs.
"""
import argparse
import getpass
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.auth.store import UserStore
from app.config import get_data_dir


def main():
    parser = argparse.ArgumentParser(description="Secure Password Reset for Enterprise RAG")
    parser.add_argument(
        "--email",
        default="admin@enterprise.local",
        help="Email of the user account to reset (default: admin@enterprise.local)",
    )
    args = parser.parse_args()

    store_path = get_data_dir() / "users.json"
    if not store_path.exists():
        print(f"Error: User store not found at {store_path}", file=sys.stderr)
        sys.exit(1)

    store = UserStore(store_path)
    user = store.get_user_by_email(args.email)
    if not user:
        print(f"Error: No user found with email '{args.email}'", file=sys.stderr)
        sys.exit(1)

    print(f"Account target: {user.email} | Role: {user.role} | Tenant: {user.tenant_id}")
    new_password = getpass.getpass("Enter new strong password (min 8 characters): ")
    if len(new_password) < 8:
        print("Error: Password must be at least 8 characters.", file=sys.stderr)
        sys.exit(1)

    confirm = getpass.getpass("Confirm new password: ")
    if new_password != confirm:
        print("Error: Passwords do not match.", file=sys.stderr)
        sys.exit(1)

    store.update_user(user.id, password=new_password, is_active=True)
    print(f"SUCCESS: Password updated for {user.email}. Previous sessions invalidated.")


if __name__ == "__main__":
    main()

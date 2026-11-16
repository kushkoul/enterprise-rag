#!/usr/bin/env python3
"""
Administrative CLI script to bootstrap or reset the initial administrator account.
Usage:
    python scripts/bootstrap_admin.py --email admin@example.com --password YourSecurePassword123! [--tenant default]
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.auth.models import Role
from app.auth.store import UserStore, DEFAULT_TENANT_ID
from app.config import get_data_dir


def main():
    parser = argparse.ArgumentParser(description="Bootstrap Administrator Account for Enterprise RAG")
    parser.add_argument("--email", required=True, help="Administrator email address")
    parser.add_argument("--password", required=True, help="Administrator password (min 8 characters)")
    parser.add_argument("--tenant", default=DEFAULT_TENANT_ID, help="Tenant ID (defaults to 'default')")
    args = parser.parse_args()

    INSECURE_PASSWORDS = {"admin", "password", "admin123", "password123", "changeme", "12345678", "secret", "root", "toor"}
    if len(args.password) < 8 or args.password.lower() in INSECURE_PASSWORDS:
        print("Error: Password rejected. Administrator password must be at least 8 characters and not a well-known default.", file=sys.stderr)
        sys.exit(1)

    store_path = get_data_dir() / "users.json"
    store = UserStore(store_path)

    existing = store.get_user_by_email(args.email)
    if existing:
        print(f"User '{args.email}' already exists with role '{existing.role}' in tenant '{existing.tenant_id}'.")
        store.update_user(existing.id, role=Role.ADMIN.value, is_active=True, password=args.password)
        print("Updated user password and confirmed active ADMIN status.")
        return

    try:
        user = store.create_user(
            email=args.email,
            password=args.password,
            role=Role.ADMIN.value,
            tenant_id=args.tenant,
            is_active=True,
        )
        print(f"Successfully bootstrapped Administrator:")
        print(f"  ID: {user.id}")
        print(f"  Email: {user.email}")
        print(f"  Role: {user.role}")
        print(f"  Tenant: {user.tenant_id}")
    except Exception as exc:
        print(f"Error bootstrapping administrator: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

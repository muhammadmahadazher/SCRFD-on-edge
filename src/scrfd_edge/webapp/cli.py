"""Local CLI for bootstrapping the first admin, generating LAN HTTPS certs, and serving the web app."""

from __future__ import annotations

import argparse
import getpass
import ipaddress
from pathlib import Path
import socket
import subprocess
import sys
from typing import Sequence

from .app import create_app
from .auth import AuthManager
from .db import Database


def _detect_lan_ips() -> list[str]:
    ips: set[str] = {"127.0.0.1"}
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, timeout=3).strip()
        for tok in out.split():
            try:
                ip = ipaddress.ip_address(tok)
                if ip.version == 4 and not ip.is_loopback:
                    ips.add(str(ip))
            except ValueError:
                pass
    except Exception:
        pass
    return sorted(ips)


def generate_self_signed_cert(
    cert_path: Path,
    key_path: Path,
    *,
    extra_ips: Sequence[str] = (),
    days: int = 365,
) -> tuple[Path, Path]:
    cert_path = Path(cert_path).resolve()
    key_path = Path(key_path).resolve()
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    hostname = socket.gethostname()
    san_entries = [f"DNS:localhost", f"DNS:{hostname}", f"DNS:{hostname}.local"]
    all_ips = sorted(set(_detect_lan_ips()) | set(extra_ips))
    for ip_str in all_ips:
        san_entries.append(f"IP:{ip_str}")
    san_value = ",".join(san_entries)

    cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-sha256",
        "-days",
        str(int(days)),
        "-nodes",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-subj",
        f"/CN={hostname}/O=SCRFD-on-edge Local",
        "-addext",
        f"subjectAltName={san_value}",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    key_path.chmod(0o600)
    return cert_path, key_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scrfd-webapp",
        description="Local FastAPI + SQLite web app for staffed entry monitoring and voluntary attendance.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser("bootstrap-admin", help="Create (or reset) the local admin account.")
    p_boot.add_argument("--data-dir", type=Path, default=Path("data"))
    p_boot.add_argument("--username", required=True)
    p_boot.add_argument("--password-stdin", action="store_true", help="Read password from stdin instead of prompt.")
    p_boot.add_argument("--reset", action="store_true", help="Reset password if user already exists.")

    p_user = sub.add_parser("create-user", help="Create a local operator or admin user.")
    p_user.add_argument("--data-dir", type=Path, default=Path("data"))
    p_user.add_argument("--username", required=True)
    p_user.add_argument("--role", choices=("admin", "operator"), default="operator")
    p_user.add_argument("--password-stdin", action="store_true")

    p_cert = sub.add_parser("generate-cert", help="Generate a self-signed LAN HTTPS certificate.")
    p_cert.add_argument("--data-dir", type=Path, default=Path("data"))
    p_cert.add_argument("--ip", action="append", default=[], help="Additional LAN IP SANs.")
    p_cert.add_argument("--days", type=int, default=365)

    p_serve = sub.add_parser("serve", help="Run the FastAPI web app over HTTPS (default) or localhost HTTP.")
    p_serve.add_argument("--data-dir", type=Path, default=Path("data"))
    p_serve.add_argument("--models-dir", type=Path, default=Path("models"))
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8443)
    p_serve.add_argument("--cert", type=Path, default=None)
    p_serve.add_argument("--key", type=Path, default=None)
    p_serve.add_argument("--insecure-http-localhost", action="store_true", help="Allow HTTP on 127.0.0.1 only.")
    return parser


def _read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    pw1 = getpass.getpass("Password (min 8 chars): ")
    pw2 = getpass.getpass("Confirm password: ")
    if pw1 != pw2:
        raise ValueError("Passwords do not match.")
    return pw1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "bootstrap-admin":
        db = Database(args.data_dir / "app.db")
        try:
            pw = _read_password(args.password_stdin)
            user = AuthManager(db).bootstrap_admin(args.username, pw, allow_reset=args.reset)
            print(f"Bootstrapped admin user {user['username']!r} (id={user['id']}) in {db.db_path}")
        finally:
            db.close()
        return 0

    if args.command == "create-user":
        db = Database(args.data_dir / "app.db")
        try:
            pw = _read_password(args.password_stdin)
            user = AuthManager(db).create_user(args.username, pw, args.role)
            print(f"Created {user['role']} user {user['username']!r} (id={user['id']})")
        finally:
            db.close()
        return 0

    if args.command == "generate-cert":
        cert_dir = args.data_dir / "certs"
        c, k = generate_self_signed_cert(cert_dir / "server.crt", cert_dir / "server.key", extra_ips=args.ip, days=args.days)
        print(f"Generated self-signed LAN HTTPS cert:\n  cert: {c}\n  key:  {k}")
        return 0

    if args.command == "serve":
        import uvicorn

        if args.insecure_http_localhost:
            if args.host not in ("127.0.0.1", "localhost"):
                raise SystemExit("--insecure-http-localhost is restricted to 127.0.0.1/localhost. Use HTTPS for LAN.")
            app = create_app(data_dir=args.data_dir, models_dir=args.models_dir, cookie_secure=False)
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")
            return 0

        cert_path = args.cert or (args.data_dir / "certs" / "server.crt")
        key_path = args.key or (args.data_dir / "certs" / "server.key")
        if not cert_path.is_file() or not key_path.is_file():
            generate_self_signed_cert(cert_path, key_path)
            print(f"Auto-generated LAN HTTPS certificate at {cert_path}")

        app = create_app(data_dir=args.data_dir, models_dir=args.models_dir, cookie_secure=True)
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            ssl_certfile=str(cert_path),
            ssl_keyfile=str(key_path),
            log_level="info",
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI entrypoint for launching AutoSRT service on fnOS (Unix Socket Unified Gateway) or local dev."""

from __future__ import annotations

import argparse
import os
import socket
from pathlib import Path

import uvicorn

from .config import ConfigManager, RuntimePaths
from .web.app import configure_logging, create_app


def _run_unix_socket(app, uds_path: str, log_level: str) -> None:
    sock_file = Path(uds_path)
    sock_file.parent.mkdir(parents=True, exist_ok=True)
    if sock_file.exists():
        sock_file.unlink()

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(str(sock_file))
        os.chmod(str(sock_file), 0o666)
        sock.listen(128)
        config = uvicorn.Config(
            app,
            log_level=log_level.lower(),
            access_log=False,
            proxy_headers=True,
            forwarded_allow_ips="*",
        )
        server = uvicorn.Server(config)
        server.run(sockets=[sock])
    finally:
        try:
            sock.close()
        except Exception:
            pass
        if sock_file.exists():
            try:
                sock_file.unlink()
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoSRT — Local Video Subtitle Generator for fnOS")
    parser.add_argument("--uds", default=None, help="Unix domain socket path for fnOS Unified Gateway (e.g. app.sock)")
    parser.add_argument("--gateway-prefix", default=None, help="Unified Gateway URL prefix to strip (default /app/autosrt)")
    parser.add_argument("--host", default=None, help="TCP bind host for local development (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="TCP bind port for local development (default 18680)")
    parser.add_argument("--log-level", default="info", help="Logging level (debug/info/warning/error)")
    args = parser.parse_args()

    configure_logging(args.log_level)
    paths = RuntimePaths()
    cfg = ConfigManager(paths).get()

    gateway_prefix = args.gateway_prefix or os.environ.get("AUTOSRT_GATEWAY_PREFIX", "/app/autosrt")
    app = create_app(paths=paths, start_background=True, gateway_prefix=gateway_prefix)

    uds_path = args.uds or os.environ.get("AUTOSRT_UDS")
    if uds_path:
        _run_unix_socket(app, uds_path, args.log_level)
        return

    host = args.host or os.environ.get("AUTOSRT_HOST") or cfg.server.host
    port = args.port or int(os.environ.get("AUTOSRT_PORT") or cfg.server.port)
    uvicorn.run(app, host=host, port=port, log_level=args.log_level.lower(), access_log=False)


if __name__ == "__main__":
    main()

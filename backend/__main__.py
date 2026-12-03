"""
Start the web application.

    python -m backend                          # http://127.0.0.1:8000 (this Mac only)
    python -m backend --port 8080
    python -m backend --weights models/yolo11s_640/weights/best.pt

Opening the app from a phone on the same Wi-Fi needs --host 0.0.0.0 AND HTTPS, because
browsers only allow the camera and GPS on https:// pages (or on localhost). Create a
certificate once, e.g. with mkcert (https://github.com/FiloSottile/mkcert):
    mkcert -install && mkcert 192.168.1.20         # your Mac's Wi-Fi address
    python -m backend --host 0.0.0.0 --ssl-certfile 192.168.1.20.pem --ssl-keyfile 192.168.1.20-key.pem
"""
from __future__ import annotations

import argparse
import logging
import os


def main() -> None:
    ap = argparse.ArgumentParser(description="Road damage detection web app")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other devices on the network")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--weights", default=None, help="model to use (default: trained model, else stand-in)")
    ap.add_argument("--db", default=None, help="SQLite file (default data/app/road_damage.db)")
    ap.add_argument("--media", default=None, help="folder for uploads and results (default media/)")
    ap.add_argument("--ssl-certfile", default=None)
    ap.add_argument("--ssl-keyfile", default=None)
    args = ap.parse_args()

    if args.weights:
        os.environ["RDD_WEIGHTS"] = args.weights
    if args.db:
        os.environ["RDD_DB"] = args.db
    if args.media:
        os.environ["RDD_MEDIA"] = args.media
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")

    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", args.port)) == 0:
            raise SystemExit(f"Port {args.port} is already used by another program on this computer.\n"
                             f"Start the app on a different port, for example:  python -m backend --port 8010")

    import uvicorn
    scheme = "https" if args.ssl_certfile else "http"
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(f"\n  Road damage detection app → {scheme}://{shown}:{args.port}\n  Press Ctrl+C to stop.\n")
    uvicorn.run("backend.app:create_app", factory=True, host=args.host, port=args.port,
                ssl_certfile=args.ssl_certfile, ssl_keyfile=args.ssl_keyfile, log_level="warning")


if __name__ == "__main__":
    main()

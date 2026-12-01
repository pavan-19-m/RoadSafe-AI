"""RoadSafe AI v2 Master Launch Script."""

import argparse
import os
import sys
import threading
import time
import webbrowser
import uvicorn

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="RoadSafe AI Full-Stack Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--seed", action="store_true", help="Run dataset ingestion and model training bootstrap before serving")
    args = parser.parse_args()

    if args.seed:
        from backend.seed_and_train import main as seed_main
        seed_main()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(1.5), webbrowser.open(url)), daemon=True).start()

    uvicorn.run("backend.app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()

"""Run the server: python -m techstore_agent"""

import logging
import sys

import uvicorn

from .config import Settings
from .server import create_app


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        settings = Settings.from_env()
    except ValueError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    app = create_app(settings)
    # Plain ASCII output: it must survive a redirect to a file on any Windows code page.
    print(f"TechStore MX agent on http://{settings.host}:{settings.port}", flush=True)
    uvicorn.run(app, host=settings.host, port=settings.port, use_colors=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

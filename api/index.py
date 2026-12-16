import sys
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server import EnterpriseTwinHandler


class handler(EnterpriseTwinHandler):
    """Vercel serverless entrypoint restoring the rewritten request path."""

    def _restore_rewritten_path(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/index.py":
            params = parse_qs(parsed.query, keep_blank_values=True)
            rewritten = params.pop("__path", ["/"])[0]
            if not rewritten.startswith("/"):
                rewritten = "/" + rewritten
            query = urlencode(params, doseq=True)
            self.path = urlunparse(("", "", rewritten, "", query, ""))

    def do_GET(self) -> None:
        self._restore_rewritten_path()
        super().do_GET()

    def do_POST(self) -> None:
        self._restore_rewritten_path()
        super().do_POST()

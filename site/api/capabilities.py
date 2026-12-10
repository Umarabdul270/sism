from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..", "src"), os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from http.server import BaseHTTPRequestHandler

from _sism_api import capabilities, json_response


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        json_response(self, 200, {"ok": True})

    def do_GET(self):
        try:
            json_response(self, 200, capabilities())
        except Exception as exc:
            json_response(self, 500, {"ok": False, "error": "internal_error", "message": str(exc)})

    def log_message(self, format, *args):
        return

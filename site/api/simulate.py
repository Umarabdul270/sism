from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..", "src"), os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from http.server import BaseHTTPRequestHandler

from _sism_api import json_response, read_json_body, run_config


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        json_response(self, 200, {"ok": True})

    def do_POST(self):
        try:
            data = read_json_body(self)
            result = run_config(data)
            status = 200 if result.get("ok") else 400
            json_response(self, status, result)
        except Exception as exc:
            json_response(self, 400, {"ok": False, "error": "bad_request", "message": str(exc)})

    def log_message(self, format, *args):
        # Keep serverless logs quiet.
        return

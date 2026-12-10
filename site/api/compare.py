from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..", "src"), os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from http.server import BaseHTTPRequestHandler

from _sism_api import (
    MAX_COMPARE_REGIMES,
    json_response,
    parse_config,
    read_json_body,
    run_config,
)


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        json_response(self, 200, {"ok": True})

    def do_POST(self):
        try:
            data = read_json_body(self)
            regimes = data.get("regimes")
            base = {k: v for k, v in data.items() if k != "regimes"}

            # Validate base config first (and enforce size limits).
            parse_config(base)

            if regimes is None:
                regimes = ["full_hd", "zero_inertia", "kinematic_wave", "volume_balance"]
            if not isinstance(regimes, list) or not regimes:
                raise ValueError("'regimes' must be a non-empty list.")
            if len(regimes) > MAX_COMPARE_REGIMES:
                raise ValueError(
                    f"At most {MAX_COMPARE_REGIMES} regimes can be compared in one request."
                )

            results = []
            for regime in regimes:
                cfg = dict(base)
                cfg["regime"] = regime
                # Ensure name reflects regime for clarity.
                cfg["name"] = f"{base.get('name', 'scenario')}_{regime}"
                # Keep boundary/regime compatibility: let run_config report the error.
                results.append(run_config(cfg))

            json_response(self, 200, {"ok": True, "results": results})
        except Exception as exc:
            json_response(self, 400, {"ok": False, "error": "bad_request", "message": str(exc)})

    def log_message(self, format, *args):
        return

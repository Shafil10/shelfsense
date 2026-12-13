"""QR code for the phone app: reads the current Cloudflare quick-tunnel address (start_link.bat / start_demo.bat must be
running), adds /field/ and saves a big QR code to scan with the phone camera (iPhone: the normal Camera app).

    python scripts/make_link_qr.py            # waits up to 10 min for the link, saves jobs/phone_link_qr.png, opens it
    python scripts/make_link_qr.py --path /office/

The address changes every time the link is started, so make a new QR code after each start.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import segno

ROOT = Path(__file__).resolve().parents[1]


def tunnel_url():
    """cloudflared serves its quick-tunnel host name on its local metrics port (20241-20245)."""
    for port in range(20241, 20246):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/quicktunnel", timeout=2) as r:
                host = json.load(r).get("hostname")
                if host:
                    return "https://" + host
        except (OSError, ValueError):
            pass
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", default="/field/")
    ap.add_argument("--wait", type=int, default=600, help="seconds to wait for the link (default 600)")
    ap.add_argument("--out", default=str(ROOT / "jobs" / "phone_link_qr.png"))
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    end = time.time() + args.wait
    while not (base := tunnel_url()):
        if time.time() > end:
            sys.exit("No link found: double-click start_link.bat (or start_demo.bat) and try again.")
        time.sleep(3)
    url = base + args.path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    segno.make(url, error="m").save(args.out, scale=14, border=4)
    print(url)
    print("QR code:", args.out)
    if not args.no_open:
        os.startfile(args.out)


if __name__ == "__main__":
    main()

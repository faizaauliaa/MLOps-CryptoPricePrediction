"""
Helper kecil untuk membaca API Prometheus dari terminal.

    python3 scripts/prom_query.py targets
    python3 scripts/prom_query.py query 'sum by (replica) (rate(model_http_requests_total[1m]))'
"""

import json
import sys
import urllib.parse
import urllib.request

PROMETHEUS_URL = "http://localhost:9090"


def get(path, **params):
    url = f"{PROMETHEUS_URL}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)["data"]


def show_targets():
    targets = get("/api/v1/targets")["activeTargets"]
    print(f"{'JOB':<15}{'ENDPOINT':<40}{'STATUS':<8}LAST SCRAPE (UTC)")
    for t in sorted(targets, key=lambda t: (t["labels"]["job"], t["scrapeUrl"])):
        print(f"{t['labels']['job']:<15}{t['scrapeUrl']:<40}{t['health']:<8}{t['lastScrape'][:19]}")


def show_query(expr):
    result = get("/api/v1/query", query=expr)["result"]
    if not result:
        print("(tidak ada data)")
    for series in result:
        labels = ", ".join(f"{k}={v}" for k, v in series["metric"].items()) or "nilai"
        print(f"{labels:<60}{float(series['value'][1]):>14.4f}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "targets":
        show_targets()
    elif len(sys.argv) >= 3 and sys.argv[1] == "query":
        show_query(sys.argv[2])
    else:
        print(__doc__)

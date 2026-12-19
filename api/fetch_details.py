"""3.1 / 3.2 API access: read flows, deployments, runs and logs from the Prefect REST API.

Run from the project root, with the Prefect server running:
    python -m api.fetch_details
    python -m api.fetch_details --runs 10 --log-limit 20
    python -m api.fetch_details --run-id <flow-run-uuid>    # logs for a specific run

Endpoints used (checked against http://127.0.0.1:4200/docs, Prefect 3.4.x). All are POST:
    /flows/filter        /deployments/filter        /flow_runs/filter        /logs/filter

Output:
    * formatted tables on the console and in reports/api/formatted_output.txt
    * raw request + response JSON per endpoint in reports/api/raw_*.json
"""
import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "api"
DEFAULT_API_URL = "http://127.0.0.1:4200/api"
TIMEOUT_SECONDS = 15
MAX_LIMIT = 200  # the Prefect API rejects a larger `limit` with HTTP 422


def api_url() -> str:
    return os.environ.get("PREFECT_API_URL", DEFAULT_API_URL).rstrip("/")


def post(endpoint: str, payload: dict):
    """POST a filter payload and return (parsed_response, raw_record_for_saving)."""
    url = f"{api_url()}{endpoint}"
    response = requests.post(url, json=payload, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json()
    record = {"method": "POST", "url": url, "request": payload, "response": data}
    return data, record


def save_raw(name: str, record: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"raw_{name}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


# ---------- the four API calls ----------

def fetch_flows():
    return post("/flows/filter", {"sort": "NAME_ASC", "limit": 50})


def fetch_deployments():
    return post("/deployments/filter", {"sort": "NAME_ASC", "limit": 50})


def fetch_flow_runs(limit: int):
    """Most recent runs that have already been scheduled to start (excludes future ones)."""
    payload = {
        "flow_runs": {"expected_start_time": {"before_": datetime.now(timezone.utc).isoformat()}},
        "sort": "EXPECTED_START_TIME_DESC",
        "limit": limit,
    }
    return post("/flow_runs/filter", payload)


def fetch_logs(flow_run_id: str, limit: int):
    payload = {
        "logs": {"flow_run_id": {"any_": [flow_run_id]}},
        "sort": "TIMESTAMP_ASC",
        "limit": limit,
    }
    return post("/logs/filter", payload)


# ---------- formatting helpers ----------

LOG_LEVELS = {10: "DEBUG", 20: "INFO", 30: "WARNING", 40: "ERROR", 50: "CRITICAL"}


def fmt_time(value) -> str:
    if not value:
        return "-"
    return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S")


def fmt_duration(start, end) -> str:
    if not start or not end:
        return "-"
    delta = datetime.fromisoformat(end.replace("Z", "+00:00")) - datetime.fromisoformat(
        start.replace("Z", "+00:00")
    )
    return f"{delta.total_seconds():.1f}s"


def fmt_schedule(deployment: dict) -> str:
    """Prefect 3 returns a list of schedules; each has a cron, interval or rrule schedule."""
    parts = []
    for item in deployment.get("schedules") or []:
        schedule = item.get("schedule") or {}
        if "cron" in schedule:
            text = f"cron {schedule['cron']}"
        elif "interval" in schedule:
            text = f"every {schedule['interval']}s"
        elif "rrule" in schedule:
            text = f"rrule {schedule['rrule']}"
        else:
            text = "unknown"
        parts.append(text if item.get("active", True) else f"{text} (inactive)")
    return "; ".join(parts) or "none"


def table(title: str, headers: list[str], rows: list[list]) -> str:
    """Plain-text table (ASCII only, so it prints cleanly in any Windows console)."""
    cells = [[str(c) for c in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    out = [title, line, "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |", line]
    out += ["| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |" for r in cells]
    out.append(line)
    if not cells:
        out.insert(-1, "| " + "(no rows)".ljust(sum(widths) + 3 * (len(widths) - 1)) + " |")
    return "\n".join(out)


# ---------- main ----------

def limit_arg(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number")
    if not 1 <= number <= MAX_LIMIT:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_LIMIT}")
    return number


def uuid_arg(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a valid flow run id (expected a UUID)")


def main() -> int:
    # Log messages can hold characters the Windows console code page cannot print; never crash on them.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Fetch flow, deployment, run and log details from Prefect.")
    parser.add_argument("--runs", type=limit_arg, default=10,
                        help=f"how many recent flow runs to list, 1-{MAX_LIMIT} (default 10)")
    parser.add_argument("--run-id", type=uuid_arg, help="flow run id to fetch logs for (default: the most recent run)")
    parser.add_argument("--log-limit", type=limit_arg, default=15,
                        help=f"max log lines to show, 1-{MAX_LIMIT} (default 15)")
    args = parser.parse_args()

    try:
        flows, flows_raw = fetch_flows()
        deployments, deployments_raw = fetch_deployments()
        runs, runs_raw = fetch_flow_runs(args.runs)
        run_id = args.run_id or (runs[0]["id"] if runs else None)
        logs, logs_raw = fetch_logs(run_id, args.log_limit) if run_id else ([], None)
    except requests.ConnectionError:
        print(f"Cannot reach the Prefect API at {api_url()}. Is `prefect server start` running?", file=sys.stderr)
        return 1
    except requests.HTTPError as err:
        print(f"Prefect API returned an error: {err}\n{err.response.text[:500]}", file=sys.stderr)
        return 1
    except requests.RequestException as err:  # timeouts and any other network failure
        print(f"Request to the Prefect API failed: {err}", file=sys.stderr)
        return 1

    for name, record in (("flows", flows_raw), ("deployments", deployments_raw),
                         ("flow_runs", runs_raw), ("logs", logs_raw)):
        if record is not None:
            save_raw(name, record)

    flow_names = {f["id"]: f["name"] for f in flows}
    deployment_names = {d["id"]: d["name"] for d in deployments}

    sections = [
        f"Prefect API: {api_url()}    fetched {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (local time)",
        table("FLOWS  (POST /flows/filter)",
              ["name", "id", "created"],
              [[f["name"], f["id"], fmt_time(f["created"])] for f in flows]),
        table("DEPLOYMENTS  (POST /deployments/filter)",
              ["name", "flow", "schedule", "paused", "status"],
              [[d["name"], flow_names.get(d["flow_id"], d["flow_id"]), fmt_schedule(d),
                d.get("paused"), d.get("status")] for d in deployments]),
        table(f"LAST {args.runs} FLOW RUNS  (POST /flow_runs/filter)",
              ["run name", "flow", "deployment", "state", "started", "ended", "duration"],
              [[r["name"], flow_names.get(r["flow_id"], r["flow_id"]),
                deployment_names.get(r.get("deployment_id"), "-"), r.get("state_name"),
                fmt_time(r.get("start_time")), fmt_time(r.get("end_time")),
                fmt_duration(r.get("start_time"), r.get("end_time"))] for r in runs]),
    ]
    if run_id:
        run_label = next((r["name"] for r in runs if r["id"] == run_id), run_id)
        sections.append(table(
            f"LOGS FOR RUN '{run_label}'  (POST /logs/filter, first {args.log_limit})",
            ["time", "level", "message"],
            [[fmt_time(entry["timestamp"]), LOG_LEVELS.get(entry["level"], entry["level"]),
              " ".join(entry["message"].split())[:90]] for entry in logs]))
    else:
        sections.append("LOGS: no flow runs found yet, so there are no logs to fetch.")

    output = "\n\n".join(sections)
    print(output)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "formatted_output.txt").write_text(output + "\n", encoding="utf-8")
    print(f"\nSaved raw JSON and formatted output under {OUT_DIR.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

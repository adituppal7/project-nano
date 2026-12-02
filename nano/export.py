"""Pull the bike-day export from production through the Supabase Management API.

    $env:SUPABASE_ACCESS_TOKEN = "sbp_..."     # personal access token, never committed
    $env:SUPABASE_PROJECT_REF  = "<project ref>"
    python -m nano.export                       # -> data/raw/bike_days_<date>.json

Read-only by construction: the SQL file must be one SELECT (or WITH ... SELECT)
statement, and anything that could write is refused before a request is made.
The output holds no names, emails or phone numbers (see the SQL header), and
data/ is git-ignored.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQL = ROOT / "sql" / "export_bike_days.sql"
API = "https://api.supabase.com/v1/projects/{ref}/database/query"
_WRITE_WORDS = re.compile(
    r"\b(insert|update|delete|merge|upsert|alter|drop|create|truncate|grant|revoke|copy|"
    r"call|do|vacuum|reindex|cluster|refresh|comment|begin|commit|rollback|set|reset|"
    r"lock|notify|listen|security|execute|prepare)\b", re.I)


def assert_read_only(sql: str) -> None:
    """Refuse anything but a single SELECT. Comments and string literals are ignored."""
    body = re.sub(r"--[^\n]*", " ", sql)
    body = re.sub(r"/\*.*?\*/", " ", body, flags=re.S)
    body = re.sub(r"'(?:[^']|'')*'", "''", body)
    stripped = body.strip().rstrip(";").strip()
    if ";" in stripped:
        raise ValueError("more than one statement")
    if not re.match(r"(?is)^(with|select)\b", stripped):
        raise ValueError("not a SELECT")
    hit = _WRITE_WORDS.search(stripped)
    if hit:
        raise ValueError(f"refusing: '{hit.group(0)}' in the query")


def run_query(sql: str, token: str, ref: str) -> list[dict]:
    assert_read_only(sql)
    req = urllib.request.Request(
        API.format(ref=ref),
        data=json.dumps({"query": sql}, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json; charset=utf-8",
                 "User-Agent": "project-nano-export"},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}") from None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sql", default=str(DEFAULT_SQL))
    ap.add_argument("-o", "--out", help="default: data/raw/bike_days_<today>.json")
    a = ap.parse_args(argv)

    token = os.environ.get("SUPABASE_ACCESS_TOKEN")
    ref = os.environ.get("SUPABASE_PROJECT_REF")
    if not token or not ref:
        ap.error("set SUPABASE_ACCESS_TOKEN and SUPABASE_PROJECT_REF in the environment")

    rows = run_query(Path(a.sql).read_text(encoding="utf-8"), token, ref)
    if not isinstance(rows, list):
        raise SystemExit(f"unexpected response: {str(rows)[:500]}")
    out = Path(a.out or ROOT / "data" / "raw" / f"bike_days_{date.today().isoformat()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    days = sorted({str(r["day"])[:10] for r in rows})
    bikes = {r["fleet_code"] for r in rows}
    on_rent = sum(1 for r in rows if r.get("on_rent"))
    print(f"{len(rows)} rows ({on_rent} on rent), {len(bikes)} bikes, "
          f"{days[0] if days else '-'} .. {days[-1] if days else '-'} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

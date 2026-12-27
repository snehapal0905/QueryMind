"""Data that is not one plain table: databases and workbooks with several tables, and web links."""
from __future__ import annotations

import ipaddress
import re
import socket
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import httpx
import pandas as pd

from app.config import settings

DATABASES = {".db", ".sqlite", ".sqlite3"}
WORKBOOKS = {".xlsx", ".xls"}
MAX_ROWS = 2_000_000
_TYPES = {"text/csv": ".csv", "application/json": ".json", "text/tab-separated-values": ".tsv", "application/pdf": ".pdf",
          "text/html": ".html", "text/markdown": ".md", "text/plain": ".txt",
          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx"}


class SourceError(ValueError):
    pass


def table_names(path: Path) -> list[str]:
    """Tables in a database or sheets in a workbook; empty for single-table files."""
    ext = path.suffix.lower()
    if ext in WORKBOOKS:
        with pd.ExcelFile(path) as book:
            return [str(s) for s in book.sheet_names]
    if ext in DATABASES:
        try:
            with closing(_sqlite(path)) as con:
                return [r[0] for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        except sqlite3.DatabaseError as exc:
            raise SourceError(f"'{path.name}' is not a readable SQLite database: {exc}") from exc
    return []


def read_table(path: Path, name: str) -> pd.DataFrame:
    if path.suffix.lower() in WORKBOOKS:
        return pd.read_excel(path, sheet_name=name)
    with closing(_sqlite(path)) as con:
        quoted = '"' + name.replace('"', '""') + '"'
        df = pd.read_sql_query(f"SELECT * FROM {quoted} LIMIT {MAX_ROWS + 1}", con)
    if len(df) > MAX_ROWS:
        raise SourceError(f"Table '{name}' has more than {MAX_ROWS:,} rows.")
    for c in df.columns:  # binary values cannot be analysed
        if df[c].map(lambda v: isinstance(v, bytes)).any():
            df = df.drop(columns=c)
    return df


def _sqlite(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)


# ------------------------------------------------------------------ web links

def _public_addresses(host: str, port: int) -> list[str]:
    """The addresses to try. Every address of the host must be public, so a link cannot reach
    this computer, the home or office network, or a cloud machine's metadata service."""
    try:
        found = {info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    except (socket.gaierror, UnicodeError) as exc:
        raise SourceError(f"Could not find the server '{host}'.") from exc
    for a in found:
        ip = ipaddress.ip_address(a.split("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast:
            raise SourceError(f"'{host}' is on a private network, so it cannot be downloaded from.")
    return sorted(found, key=lambda a: (":" in a, a))[:4]  # IPv4 first


def download(url: str, folder: Path) -> Path:
    """Fetch one public http(s) file into `folder`. Redirects are checked like the first address."""
    limit = settings.max_upload_mb * 1024 * 1024
    with httpx.Client(timeout=httpx.Timeout(60, connect=5), trust_env=False, follow_redirects=False) as client:
        for _ in range(6):
            parts = urlsplit(url)
            if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
                raise SourceError("Only plain http and https links work.")
            try:
                port = parts.port or (443 if parts.scheme == "https" else 80)
            except ValueError as exc:
                raise SourceError("The link has an invalid port.") from exc
            # Connect to the address that was checked, so a second DNS answer cannot change the target.
            try:
                r = _connect(client, url, parts, _public_addresses(parts.hostname, port))
                try:
                    if r.is_redirect:
                        url = urljoin(url, r.headers["location"])
                        continue
                    if r.status_code != 200:
                        raise SourceError(f"The server answered HTTP {r.status_code}.")
                    path = folder / _file_name(parts.path, r.headers)
                    size = 0
                    with path.open("wb") as f:
                        for chunk in r.iter_bytes():
                            size += len(chunk)
                            if size > limit:
                                raise SourceError(f"The file is larger than {settings.max_upload_mb} MB.")
                            f.write(chunk)
                    return path
                finally:
                    r.close()
            except httpx.HTTPError as exc:
                raise SourceError(f"Download failed: {type(exc).__name__}: {exc}") from exc
    raise SourceError("Too many redirects.")


def _connect(client: httpx.Client, url: str, parts, addresses: list[str]) -> httpx.Response:
    """Try each address in turn: one of several being unreachable is common."""
    for i, address in enumerate(addresses):
        request = client.build_request("GET", httpx.URL(url).copy_with(host=address, fragment=None),
                                       headers={"Host": parts.netloc, "User-Agent": "Mozilla/5.0 (data import)"},
                                       extensions={"sni_hostname": parts.hostname})
        try:
            return client.send(request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if i == len(addresses) - 1:
                raise
    raise SourceError("The server has no usable address.")


def _file_name(url_path: str, headers) -> str:
    named = re.search(r'filename="?([^";]+)', headers.get("content-disposition", ""))
    name = named.group(1) if named else unquote(url_path).rstrip("/")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", re.split(r"[/\\]", name)[-1]).strip("._")[-100:] or "download"
    if not re.search(r"\.[A-Za-z][A-Za-z0-9]{1,7}$", name):
        name += _TYPES.get(headers.get("content-type", "").split(";")[0].strip().lower(), ".txt")
    return name


def temporary_folder():
    return tempfile.TemporaryDirectory(prefix="querymind_")

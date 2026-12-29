"""
Data Explorer: a Streamlit app for the JSONPlaceholder user directory.

Run it with this command:
    python -m streamlit run data_explorer.py
The editor's Run button (python data_explorer.py) works too.

ASSIGNMENT REQUIREMENTS (search this file for "REQUIREMENT")
    1. Fetch users with requests.get()              -> get_json(), fetch_users()
    2. Cache the fetch with @st.cache_data          -> fetch_users()
    3. Three metrics in a st.columns() row          -> show_metrics()
    4. Interactive dataframe + sidebar name filter  -> show_users_table(), show_sidebar()
    5. Bar chart of the number of users per city    -> show_city_chart()

15 EXTRA FEATURES (search this file for "FEATURE")
     1. Automatic retry with exponential backoff
     2. Offline mode that falls back to the last saved copy
     3. Parallel requests that join three more API endpoints to the users
     4. Data quality audit
     5. Typo-tolerant search suggestions
     6. Combined filters with one-click reset
     7. Shareable links (filters are stored in the URL)
     8. Click a table row to open that user's profile
     9. Interactive world map
    10. Great-circle distance engine (haversine formula and spherical paths)
    11. Outlier detection with z-scores
    12. Chart builder with a least-squares trend line
    13. SQL console running in a read-only sandbox
    14. Export to CSV, JSON, Excel and vCard
    15. Cache and performance monitor with a live speed test
"""

from __future__ import annotations

import difflib
import importlib.util
import io
import json
import logging
import re
import sqlite3
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk  # type: ignore[import-untyped]
import requests
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.web import cli as streamlit_cli

# Started with "python data_explorer.py" or an editor's Run button? Hand over to
# Streamlit first, so the app opens in the browser instead of printing warnings.
if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
    sys.exit(streamlit_cli.main())

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

API_ROOT = "https://jsonplaceholder.typicode.com"
ACTIVITY_ENDPOINTS = ("todos", "posts", "comments")
SNAPSHOT_DIR = Path(tempfile.gettempdir()) / "data_explorer_snapshots"

REQUEST_TIMEOUT_SECONDS = 10
MAX_ATTEMPTS = 3
FIRST_RETRY_DELAY_SECONDS = 0.4

SQL_TIME_LIMIT_SECONDS = 2.0
SQL_ROW_LIMIT = 1_000

EARTH_RADIUS_KM = 6_371.0088

# Colour-blind-safe pair, checked against light and dark backgrounds.
BLUE = "#257de0"
ORANGE = "#f47230"
BLUE_RGB = [37, 125, 224]
ORANGE_RGB = [244, 114, 48]

# Measures that come from the extra endpoints: column name -> label on screen.
MEASURES = {
    "completion_pct": "Tasks completed (%)",
    "post_words": "Words per post",
    "comment_words": "Words per comment received",
}

GROUPINGS = {
    "hemisphere": "Hemisphere",
    "email_ending": "Email ending",
    "website_ending": "Website ending",
    "city": "City",
    "company": "Company",
}

FILTER_DEFAULTS: dict[str, Any] = {
    "name_query": "",
    "cities": [],
    "companies": [],
    "hemisphere": "All",
    "completion": (0, 100),
}


class DataUnavailable(Exception):
    """The API could not be reached and there is no saved copy to use instead."""


def is_not_disconnect_noise(record: logging.LogRecord) -> bool:
    """On Windows, Python can log a ConnectionResetError traceback when somebody
    closes a browser tab. It is harmless, so keep that one message out of the
    terminal. Every other message still appears."""
    error = record.exc_info[1] if record.exc_info else None
    return not (
        isinstance(error, ConnectionResetError)
        and "_call_connection_lost" in record.getMessage()
    )


# ---------------------------------------------------------------------------
# FEATURE 15 (part 1): the monitor records every real network request
# ---------------------------------------------------------------------------


class Monitor:
    """Counts script runs and real network requests, to prove caching works."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.script_runs = 0
        self.request_count = 0
        self.bytes_downloaded = 0
        self.recent: deque[dict[str, Any]] = deque(maxlen=25)

    def count_run(self) -> None:
        with self._lock:
            self.script_runs += 1

    def count_request(
        self, endpoint: str, seconds: float, size: int, attempt: int
    ) -> None:
        with self._lock:
            self.request_count += 1
            self.bytes_downloaded += size
            self.recent.appendleft(
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Endpoint": f"/{endpoint}",
                    "Milliseconds": round(seconds * 1000),
                    "Size (KB)": round(size / 1024, 1),
                    "Attempt": attempt,
                }
            )


@st.cache_resource
def get_monitor() -> Monitor:
    # This runs once per server, so it is also the place for one-time setup.
    logging.getLogger("asyncio").addFilter(is_not_disconnect_noise)
    return Monitor()


# ---------------------------------------------------------------------------
# Fetching data
# ---------------------------------------------------------------------------


def get_json(endpoint: str, monitor: Monitor) -> list[dict[str, Any]]:
    """Download one endpoint as a list of records.

    REQUIREMENT 1: the data is fetched with requests.get().
    FEATURE 1: temporary failures are retried, waiting twice as long each time.
    """
    last_error: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        try:
            response = requests.get(
                f"{API_ROOT}/{endpoint}", timeout=REQUEST_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            records = response.json()
            if not isinstance(records, list) or not records:
                raise ValueError("the API returned no records")
            monitor.count_request(
                endpoint, time.perf_counter() - started, len(response.content), attempt
            )
            return records
        except (requests.RequestException, ValueError) as error:
            last_error = error
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                break  # e.g. 404 Not Found: trying again would not help
            if attempt < MAX_ATTEMPTS:
                time.sleep(FIRST_RETRY_DELAY_SECONDS * 2 ** (attempt - 1))

    raise DataUnavailable(f"Could not load /{endpoint}.") from last_error


# REQUIREMENT 2: @st.cache_data keeps the result, so re-runs do not re-fetch.
@st.cache_data(ttl="1h", show_spinner="Fetching users...")
def fetch_users() -> list[dict[str, Any]]:
    users = get_json("users", get_monitor())
    save_snapshot("users", users)
    return users


@st.cache_data(ttl="1h", show_spinner="Fetching tasks, posts and comments...")
def fetch_activity() -> dict[str, list[dict[str, Any]]]:
    """FEATURE 3: download three endpoints at the same time using threads."""
    monitor = get_monitor()
    with ThreadPoolExecutor(max_workers=len(ACTIVITY_ENDPOINTS)) as pool:
        jobs = {
            name: pool.submit(get_json, name, monitor) for name in ACTIVITY_ENDPOINTS
        }
        activity = {name: job.result() for name, job in jobs.items()}
    save_snapshot("activity", activity)
    return activity


# FEATURE 2: offline mode. Every successful download is saved to disk. If the
# API is down later, the saved copy is used and the app says so on screen.


def save_snapshot(name: str, data: Any) -> None:
    try:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        content = {"saved_at": datetime.now().isoformat(), "data": data}
        (SNAPSHOT_DIR / f"{name}.json").write_text(
            json.dumps(content), encoding="utf-8"
        )
    except OSError:
        pass  # A read-only disk only means there is no offline copy.


def read_snapshot(name: str) -> tuple[Any, str] | None:
    try:
        content = json.loads(
            (SNAPSHOT_DIR / f"{name}.json").read_text(encoding="utf-8")
        )
        saved_at = datetime.fromisoformat(content["saved_at"])
        return content["data"], saved_at.strftime("%d %b %Y at %H:%M")
    except (OSError, ValueError, KeyError, TypeError):
        return None


# The short cache on these two functions stops the app from retrying a dead
# connection on every click. While the API works, they read the 1-hour cache.


@st.cache_data(ttl=30, show_spinner=False)
def load_users() -> tuple[list[dict[str, Any]], str | None]:
    """Return the users, plus the date of the saved copy if the API is down."""
    try:
        return fetch_users(), None
    except DataUnavailable:
        snapshot = read_snapshot("users")
        if snapshot is None:
            raise
        return snapshot


@st.cache_data(ttl=30, show_spinner=False)
def load_activity() -> tuple[dict[str, list[dict[str, Any]]], str | None]:
    """Same as load_users(), but returns {} when there is nothing to show."""
    try:
        return fetch_activity(), None
    except DataUnavailable:
        return read_snapshot("activity") or ({}, None)


# ---------------------------------------------------------------------------
# Turning JSON into tables
# ---------------------------------------------------------------------------


def dig(record: Any, *keys: str, default: Any = "Unknown") -> Any:
    """Read a nested value. dig(user, "address", "city") is a safe version of
    user["address"]["city"]: a missing key gives the default, not a KeyError."""
    for key in keys:
        if not isinstance(record, dict) or record.get(key) in (None, ""):
            return default
        record = record[key]
    return record


def domain_ending(text: str) -> str:
    """'Sincere@april.biz' -> '.biz'"""
    return "." + text.rsplit(".", 1)[-1].lower() if "." in text else "Unknown"


def build_users_frame(users: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten the nested JSON into one row per user."""
    rows = []
    for user in users:
        rows.append(
            {
                "id": dig(user, "id", default=0),
                "name": dig(user, "name"),
                "username": dig(user, "username"),
                "city": dig(user, "address", "city"),
                "company": dig(user, "company", "name"),
                "email": dig(user, "email"),
                "phone": dig(user, "phone"),
                "website": dig(user, "website"),
                "street": dig(user, "address", "street"),
                "suite": dig(user, "address", "suite"),
                "zipcode": dig(user, "address", "zipcode"),
                "lat": dig(user, "address", "geo", "lat", default=None),
                "lng": dig(user, "address", "geo", "lng", default=None),
                "slogan": dig(user, "company", "catchPhrase"),
            }
        )

    frame = pd.DataFrame(rows)
    frame["lat"] = pd.to_numeric(frame["lat"], errors="coerce")
    frame["lng"] = pd.to_numeric(frame["lng"], errors="coerce")
    frame["hemisphere"] = [
        "Unknown" if pd.isna(lat) else "Northern" if lat >= 0 else "Southern"
        for lat in frame["lat"]
    ]
    frame["email_ending"] = frame["email"].map(domain_ending)
    frame["website_ending"] = frame["website"].map(domain_ending)
    return frame


def build_activity_frames(
    activity: dict[str, list[dict[str, Any]]],
) -> dict[str, pd.DataFrame]:
    """Return tidy todos, posts and comments tables, or {} if unavailable."""
    if not activity:
        return {}
    todos = pd.DataFrame(
        activity["todos"], columns=["id", "userId", "title", "completed"]
    )
    posts = pd.DataFrame(activity["posts"], columns=["id", "userId", "title", "body"])
    comments = pd.DataFrame(
        activity["comments"], columns=["id", "postId", "email", "body"]
    )
    return {
        "todos": todos.rename(columns={"userId": "user_id"}),
        "posts": posts.rename(columns={"userId": "user_id"}),
        "comments": comments.rename(columns={"postId": "post_id"}),
    }


def count_words(text: Any) -> int:
    return len(str(text).split())


def add_activity(users: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join per-user task, post and comment statistics onto the users."""
    if not tables:
        return users

    completed = tables["todos"].groupby("user_id")["completed"]
    tasks = completed.agg(tasks_total="size", tasks_done="sum")
    tasks["completion_pct"] = tasks["tasks_done"] / tasks["tasks_total"] * 100

    posts = tables["posts"].assign(words=tables["posts"]["body"].map(count_words))
    post_words = posts.groupby("user_id")["words"].mean().rename("post_words")

    comments = tables["comments"].assign(
        words=tables["comments"]["body"].map(count_words)
    )
    comments = comments.merge(
        posts[["id", "user_id"]], left_on="post_id", right_on="id"
    )
    comment_words = comments.groupby("user_id")["words"].mean().rename("comment_words")

    summary = tasks.join([post_words, comment_words]).astype(float).round(1)
    return users.merge(summary, how="left", left_on="id", right_index=True)


# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------


def suggest_names(query: str, names: list[str]) -> list[str]:
    """FEATURE 5: find names that look like a misspelled search."""
    query = query.strip().lower()
    scores = {}
    for name in names:
        candidates = [name.lower(), *name.lower().split()]
        scores[name] = max(
            difflib.SequenceMatcher(None, query, c).ratio() for c in candidates
        )
    ranked = sorted(names, key=lambda name: scores[name], reverse=True)
    return [name for name in ranked if scores[name] >= 0.6][:3]


def haversine_km(lat1: float, lng1: float, lat2: Any, lng2: Any) -> Any:
    """FEATURE 10: distance in km between points on a sphere."""
    lat1, lng1, lat2, lng2 = (np.radians(value) for value in (lat1, lng1, lat2, lng2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def great_circle_path(
    lat1: float, lng1: float, lat2: float, lng2: float, steps: int = 80
) -> list[list[list[float]]]:
    """FEATURE 10: the shortest route over the globe as lines of [lng, lat].

    Uses spherical interpolation. A route that crosses the date line is split
    in two, otherwise it would be drawn straight across the whole map.
    """

    def to_vector(lat: float, lng: float) -> np.ndarray:
        lat, lng = np.radians(lat), np.radians(lng)
        return np.array(
            [np.cos(lat) * np.cos(lng), np.cos(lat) * np.sin(lng), np.sin(lat)]
        )

    start, end = to_vector(lat1, lng1), to_vector(lat2, lng2)
    angle = np.arccos(np.clip(start @ end, -1, 1))
    if np.sin(angle) < 1e-9:
        return []  # Same point (or exactly opposite, where no single route exists)

    fractions = np.linspace(0, 1, steps)[:, None]
    points = (
        np.sin((1 - fractions) * angle) * start + np.sin(fractions * angle) * end
    ) / np.sin(angle)
    lats = np.degrees(np.arcsin(np.clip(points[:, 2], -1, 1)))
    lngs = np.degrees(np.arctan2(points[:, 1], points[:, 0]))

    crossings = np.where(np.abs(np.diff(lngs)) > 180)[0] + 1
    route = np.column_stack([lngs, lats])
    return [part.tolist() for part in np.split(route, crossings) if len(part) > 1]


def z_scores(values: pd.Series) -> pd.Series:
    """FEATURE 11: how many standard deviations each value is from the mean."""
    spread = values.std(ddof=0)
    if pd.isna(spread) or spread < 1e-12:
        return pd.Series(0.0, index=values.index)
    return (values - values.mean()) / spread


def audit_quality(users: pd.DataFrame) -> pd.DataFrame:
    """FEATURE 4: check the raw data for common problems."""

    def matches(column: str, pattern: str) -> pd.Series:
        found = [re.search(pattern, str(value)) is not None for value in users[column]]
        return pd.Series(found, index=users.index)

    text_columns = ["name", "username", "city", "company", "email", "phone", "website"]
    missing = pd.Series(False, index=users.index)
    for column in text_columns:
        missing |= users[column] == "Unknown"
    location_ok = users["lat"].between(-90, 90) & users["lng"].between(-180, 180)
    title_or_suffix = r"^(?:Mr|Mrs|Ms|Dr)\b|\b(?:Jr|Sr|I{2,3}|IV|V)\.?$"

    checks = [
        ("No missing values", missing),
        ("User IDs are unique", users["id"].duplicated(keep=False)),
        (
            "Email addresses are unique",
            users["email"].str.lower().duplicated(keep=False),
        ),
        (
            "Email addresses are well formed",
            ~matches("email", r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$"),
        ),
        ("ZIP codes have 5 or 9 digits", ~matches("zipcode", r"^\d{5}(-\d{4})?$")),
        ("Coordinates are on the globe", ~location_ok),
        ("Names have no title or suffix", matches("name", title_or_suffix)),
    ]
    return pd.DataFrame(
        [
            {
                "Check": label,
                "Result": "Review" if problem.any() else "Pass",
                "Rows affected": int(problem.sum()),
                "Which users": ", ".join(users.loc[problem, "name"]) or "None",
            }
            for label, problem in checks
        ]
    )


# ---------------------------------------------------------------------------
# FEATURE 13: SQL console
# ---------------------------------------------------------------------------

SQL_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}

SQL_EXAMPLES = {
    "Users per city": (
        "SELECT city, COUNT(*) AS users\nFROM users\nGROUP BY city\nORDER BY users DESC, city;"
    ),
    "Open tasks per user (join)": (
        "SELECT u.name, COUNT(*) AS open_tasks\n"
        "FROM users AS u\n"
        "JOIN todos AS t ON t.user_id = u.id\n"
        "WHERE t.completed = 0\n"
        "GROUP BY u.id\n"
        "ORDER BY open_tasks DESC;"
    ),
    "Completion ranking (window function)": (
        "SELECT RANK() OVER (ORDER BY completion_pct DESC) AS place,\n"
        "       name, completion_pct\n"
        "FROM users\n"
        "ORDER BY place, name;"
    ),
    "Longest posts": (
        "SELECT u.name, p.title, LENGTH(p.body) AS characters\n"
        "FROM posts AS p\n"
        "JOIN users AS u ON u.id = p.user_id\n"
        "ORDER BY characters DESC\n"
        "LIMIT 10;"
    ),
}


def run_sql(query: str, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, bool]:
    """Run one read-only query on a temporary in-memory copy of the tables.

    An authorizer rejects everything except reading, and a progress handler
    stops queries that run too long. Returns the rows and whether they were cut.
    """
    connection = sqlite3.connect(":memory:")
    try:
        for name, table in tables.items():
            table.to_sql(name, connection, index=False)

        if hasattr(connection, "setlimit"):  # Python 3.11 and newer
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        connection.set_authorizer(
            lambda action, *_: (
                sqlite3.SQLITE_OK
                if action in SQL_ALLOWED_ACTIONS
                else sqlite3.SQLITE_DENY
            )
        )
        deadline = time.monotonic() + SQL_TIME_LIMIT_SECONDS
        connection.set_progress_handler(
            lambda: int(time.monotonic() > deadline), 10_000
        )

        cursor = connection.execute(query)
        if cursor.description is None:
            raise ValueError("Write a SELECT query to see results.")

        # Two columns may share a name (SELECT * with a join), so number them.
        columns: list[str] = []
        for column, *_ in cursor.description:
            name, number = column, 2
            while name in columns:
                name, number = f"{column}_{number}", number + 1
            columns.append(name)

        # Binary values cannot be shown in a table, so write them as hex text.
        rows = [
            [
                f"x'{value.hex()}'" if isinstance(value, bytes) else value
                for value in row
            ]
            for row in cursor.fetchmany(SQL_ROW_LIMIT + 1)
        ]
        result = pd.DataFrame(rows[:SQL_ROW_LIMIT], columns=columns)
        return result, len(rows) > SQL_ROW_LIMIT
    finally:
        connection.close()


def explain_sql_error(error: Exception) -> str:
    message = str(error)
    if "interrupted" in message:
        return f"The query was stopped after {SQL_TIME_LIMIT_SECONDS:g} seconds. Add a LIMIT."
    if "not authorized" in message or "prohibited" in message:
        return "This console is read-only. Only SELECT queries are allowed."
    return message[:1].upper() + message[1:]


# ---------------------------------------------------------------------------
# FEATURE 14: exports
# ---------------------------------------------------------------------------

EXCEL_AVAILABLE = importlib.util.find_spec("openpyxl") is not None


def count_by_city(users: pd.DataFrame) -> pd.DataFrame:
    return (
        users.groupby("city")
        .size()
        .reset_index(name="users")
        .sort_values(["users", "city"], ascending=[False, True], ignore_index=True)
    )


@st.cache_data(show_spinner=False)
def to_excel(users: pd.DataFrame) -> bytes:
    """Build a workbook with a users sheet and a users-per-city sheet."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, table in {
            "Users": users,
            "Users per city": count_by_city(users),
        }.items():
            table.to_excel(writer, sheet_name=sheet_name, index=False)
            sheet = writer.sheets[sheet_name]
            sheet.freeze_panes = "A2"
            for cells in sheet.columns:
                width = max(len(str(cell.value or "")) for cell in cells)
                sheet.column_dimensions[cells[0].column_letter].width = min(
                    width + 2, 45
                )
    return buffer.getvalue()


def to_vcard(users: pd.DataFrame) -> str:
    """Build contact cards that phones and email apps can import."""

    def clean(value: Any) -> str:
        return re.sub(r"([\\,;])", r"\\\1", str(value)).replace("\n", " ")

    lines = []
    for user in users.to_dict("records"):
        address = ";".join(clean(user[part]) for part in ("suite", "street", "city"))
        lines += [
            "BEGIN:VCARD",
            "VERSION:3.0",
            f"N:{clean(user['name'])};;;;",
            f"FN:{clean(user['name'])}",
            f"ORG:{clean(user['company'])}",
            f"EMAIL:{clean(user['email'])}",
            f"TEL:{clean(user['phone'])}",
            f"ADR:;{address};;{clean(user['zipcode'])};",
            "END:VCARD",
        ]
    return "\r\n".join(lines) + "\r\n"


# ---------------------------------------------------------------------------
# FEATURES 5, 6 and 7: search, filters and shareable links
# ---------------------------------------------------------------------------


def plain(text: Any) -> str:
    """Escape Markdown symbols so that text appears exactly as written."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$:<>~])", r"\\\1", str(text))


def reset_filters() -> None:
    for key, value in FILTER_DEFAULTS.items():
        st.session_state[key] = value


def search_for(name: str) -> None:
    st.session_state["name_query"] = name


def read_filters_from_url() -> None:
    """FEATURE 7: on the first run, restore the filters stored in the link."""
    if "name_query" in st.session_state:
        return
    reset_filters()

    params = st.query_params
    st.session_state["name_query"] = params.get("name", "")
    st.session_state["cities"] = params.get_all("city")
    st.session_state["companies"] = params.get_all("company")
    if params.get("hemisphere") in ("Northern", "Southern"):
        st.session_state["hemisphere"] = params["hemisphere"]
    try:
        low, high = (int(part) for part in params.get("tasks", "0-100").split("-"))
        if 0 <= low <= high <= 100:
            st.session_state["completion"] = (low, high)
    except ValueError:
        pass  # Someone edited the link by hand: keep the default.


def write_filters_to_url() -> None:
    """FEATURE 7: keep the address bar in step with the filters."""
    state = st.session_state
    params: dict[str, Any] = {}
    if state["name_query"].strip():
        params["name"] = state["name_query"].strip()
    if state["cities"]:
        params["city"] = list(state["cities"])
    if state["companies"]:
        params["company"] = list(state["companies"])
    if state["hemisphere"] != "All":
        params["hemisphere"] = state["hemisphere"]
    if tuple(state["completion"]) != (0, 100):
        params["tasks"] = "{}-{}".format(*state["completion"])

    wanted = {
        key: value if isinstance(value, list) else [value]
        for key, value in params.items()
    }
    current = {key: st.query_params.get_all(key) for key in st.query_params}
    if wanted != current:
        st.query_params.from_dict(params)


def show_sidebar(users: pd.DataFrame) -> pd.DataFrame:
    """Draw the filters and return only the users that match all of them."""
    has_activity = "completion_pct" in users
    city_options = sorted(users["city"].unique())
    company_options = sorted(users["company"].unique())

    # Drop any choice (from an old link, say) that is not in the data.
    for key, options in (("cities", city_options), ("companies", company_options)):
        st.session_state[key] = [
            value for value in st.session_state[key] if value in options
        ]

    with st.sidebar:
        st.header("Filters")

        # REQUIREMENT 4 (part 1): the sidebar name filter.
        query = st.text_input(
            "Filter by name",
            key="name_query",
            placeholder="For example: Leanne",
            help="Shows users whose name contains this text. Upper and lower case are the same.",
        ).strip()

        # FEATURE 6: filters that work together.
        cities = st.multiselect(
            "City", city_options, key="cities", placeholder="All cities"
        )
        companies = st.multiselect(
            "Company", company_options, key="companies", placeholder="All companies"
        )
        hemisphere = st.radio(
            "Hemisphere",
            ["All", "Northern", "Southern"],
            key="hemisphere",
            horizontal=True,
        )
        st.slider(
            "Tasks completed (%)",
            0,
            100,
            step=5,
            key="completion",
            disabled=not has_activity,
        )
        low, high = st.session_state["completion"]

        matches = users["name"].str.contains(query, case=False, regex=False, na=False)
        keep = matches.astype(bool)
        if cities:
            keep &= users["city"].isin(cities)
        if companies:
            keep &= users["company"].isin(companies)
        if hemisphere != "All":
            keep &= users["hemisphere"] == hemisphere
        if has_activity and (low, high) != (0, 100):
            keep &= users["completion_pct"].between(low, high)

        # FEATURE 5: offer corrections when the name matches nobody.
        if query and not matches.any():
            suggestions = suggest_names(query, users["name"].tolist())
            if suggestions:
                st.caption("No exact match. Did you mean:")
                for name in suggestions:
                    st.button(
                        plain(name),
                        key=f"suggest_{name}",
                        on_click=search_for,
                        args=(name,),
                    )
            else:
                st.caption("No name looks like that.")

        st.button(
            "Reset filters", on_click=reset_filters, icon=":material/restart_alt:"
        )
        st.caption(
            "The page address updates as you filter. Copy it to share this exact view."
        )

        st.divider()
        if st.button("Fetch fresh data", icon=":material/refresh:"):
            st.cache_data.clear()
            st.rerun()

    write_filters_to_url()
    return users.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Screen: overview
# ---------------------------------------------------------------------------


def show_metrics(users: pd.DataFrame, filtered: pd.DataFrame) -> None:
    """REQUIREMENT 3: three metrics in a st.columns() row."""
    left, middle, right = st.columns(3)
    left.metric("Total users", len(users), border=True)
    middle.metric("Unique cities", users["city"].nunique(), border=True)
    right.metric("Unique companies", users["company"].nunique(), border=True)

    if len(filtered) < len(users):
        st.caption(
            f"Filters are on: showing {len(filtered)} of {len(users)} users below."
        )


def show_users_table(filtered: pd.DataFrame) -> dict[str, Any] | None:
    """REQUIREMENT 4 (part 2): the interactive dataframe of (filtered) users.

    FEATURE 8: returns the user whose row is selected, or None.
    """
    st.subheader("Users")
    columns = ["name", "city", "company", "completion_pct", "email", "phone", "website"]

    # The key changes with the rows, so a selection never points at the wrong user.
    table_key = "users_table_" + "_".join(str(user_id) for user_id in filtered["id"])
    event = st.dataframe(
        filtered[[column for column in columns if column in filtered]],
        key=table_key,
        hide_index=True,
        height=35 * (min(len(filtered), 10) + 1) + 3,  # Up to 10 rows, then it scrolls
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "name": "Name",
            "city": "City",
            "company": "Company",
            "completion_pct": st.column_config.ProgressColumn(
                "Tasks done", min_value=0, max_value=100, format="%d%%"
            ),
            "email": "Email",
            "phone": "Phone",
            "website": "Website",
        },
    )
    st.caption("Tick the box at the left of a row to open that user's profile below.")

    selected = event.selection.rows
    if selected and selected[0] < len(filtered):
        row = filtered.iloc[selected[0]]
        return {str(column): value for column, value in row.items()}
    return None


def show_city_chart(filtered: pd.DataFrame) -> None:
    """REQUIREMENT 5: bar chart showing the number of users per city."""
    st.subheader("Users per city")
    counts = count_by_city(filtered)
    highest = int(counts["users"].max())

    chart = (
        alt.Chart(counts)
        .mark_bar(color=BLUE, size=16, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "users:Q",
                title="Number of users",
                axis=alt.Axis(format="d", tickMinStep=1, tickCount=min(highest, 8)),
                scale=alt.Scale(domain=[0, highest]),
            ),
            y=alt.Y("city:N", title=None, sort=None, axis=alt.Axis(labelLimit=160)),
            tooltip=[
                alt.Tooltip("city:N", title="City"),
                alt.Tooltip("users:Q", title="Users"),
            ],
        )
        .properties(height=max(120, 32 * len(counts) + 60))
    )
    st.altair_chart(chart)

    if counts["users"].nunique() == 1 and len(counts) > 1:
        noun = "user" if highest == 1 else "users"
        st.caption(
            f"Every city here has exactly {highest} {noun}, so the bars are equal."
        )


def show_profile(user: dict[str, Any], tables: dict[str, pd.DataFrame]) -> None:
    """FEATURE 8: details for the selected user."""
    with st.container(border=True):
        st.subheader(plain(user["name"]))
        details, tasks_column, posts_column = st.columns(3, gap="large")

        with details:
            st.markdown("**Contact**")
            st.text(
                f"{user['email']}\n{user['phone']}\n"
                f"{user['suite']}, {user['street']}\n{user['city']} {user['zipcode']}"
            )
            st.markdown("**Company**")
            st.text(f"{user['company']}\n{user['slogan']}")
            st.download_button(
                "Save contact card",
                to_vcard(pd.DataFrame([user])),
                file_name=f"{user['username']}.vcf",
                mime="text/vcard",
                icon=":material/person_add:",
            )

        if not tables:
            tasks_column.info("Tasks and posts are not available right now.")
            return

        todos = tables["todos"][tables["todos"]["user_id"] == user["id"]]
        posts = tables["posts"][tables["posts"]["user_id"] == user["id"]]
        done = int(todos["completed"].sum())

        with tasks_column:
            st.markdown(f"**Tasks: {done} of {len(todos)} completed**")
            st.progress(done / len(todos) if len(todos) else 0.0)
            st.dataframe(
                todos.sort_values("completed")[["completed", "title"]],
                hide_index=True,
                height=215,
                column_config={"completed": "Done", "title": "Task"},
            )

        with posts_column:
            st.markdown(f"**Posts: {len(posts)}**")
            for post in posts.head(4).to_dict("records"):
                with st.expander(plain(post["title"].capitalize())):
                    st.text(post["body"])


# ---------------------------------------------------------------------------
# Screen: map and distances
# ---------------------------------------------------------------------------


def show_map(filtered: pd.DataFrame) -> None:
    """FEATURE 9: world map. FEATURE 10: distances and shortest routes."""
    located = filtered.dropna(subset=["lat", "lng"]).reset_index(drop=True)
    if located.empty:
        st.info("None of these users has coordinates.")
        return

    st.subheader("Where users are")
    origin_name = st.selectbox("Measure distances from", located["name"].tolist())
    origin = located[located["name"] == origin_name].iloc[0]
    others = located[located["id"] != origin["id"]].copy()
    others["km"] = haversine_km(
        origin["lat"], origin["lng"], others["lat"], others["lng"]
    )
    others = others.sort_values("km")

    routes = [
        {
            "path": path,
            "label": f"{origin['name']} to {other['name']}: {other['km']:,.0f} km",
        }
        for other in others.head(3).to_dict("records")
        for path in great_circle_path(
            origin["lat"], origin["lng"], other["lat"], other["lng"]
        )
    ]
    points = [
        {
            "position": [float(user["lng"]), float(user["lat"])],
            "color": ORANGE_RGB if user["id"] == origin["id"] else BLUE_RGB,
            "label": f"{user['name']}, {user['city']}",
        }
        for user in located.to_dict("records")
    ]

    deck_options: dict[str, Any] = {
        "map_style": None,  # Follows Streamlit's light or dark theme
        "tooltip": {"text": "{label}"},
    }
    st.pydeck_chart(
        pdk.Deck(
            initial_view_state=pdk.ViewState(latitude=-30, longitude=0, zoom=0.85),
            layers=[
                pdk.Layer(
                    "PathLayer",
                    data=routes,
                    get_path="path",
                    get_color=[*ORANGE_RGB, 200],
                    width_min_pixels=2,
                    pickable=True,
                ),
                pdk.Layer(
                    "ScatterplotLayer",
                    data=points,
                    get_position="position",
                    get_fill_color="color",
                    get_line_color=[255, 255, 255],
                    stroked=True,
                    line_width_min_pixels=2,
                    radius_min_pixels=8,
                    radius_max_pixels=8,
                    pickable=True,
                ),
            ],
            **deck_options,
        ),
        height=460,
    )
    st.caption(
        f"Orange marks {plain(origin['name'])} and the shortest routes to the nearest users. "
        "JSONPlaceholder invents its coordinates, so many of them are in the ocean."
    )

    st.subheader("Distances")
    if others.empty:
        st.info("Show at least two users to compare distances.")
    else:
        st.dataframe(
            others[["name", "city", "km"]],
            hide_index=True,
            column_config={
                "name": "Name",
                "city": "City",
                "km": st.column_config.NumberColumn("Distance (km)", format="%,.0f"),
            },
        )


# ---------------------------------------------------------------------------
# Screen: analysis
# ---------------------------------------------------------------------------


@st.fragment
def show_outliers(filtered: pd.DataFrame) -> None:
    """FEATURE 11: flag users that are unusually far from the average."""
    st.subheader("Outlier detection")
    choice, limit_column = st.columns(2, gap="large")
    measure = choice.selectbox(
        "Measure",
        list(MEASURES),
        index=1,
        format_func=MEASURES.__getitem__,
        key="outlier_measure",
    )
    limit = limit_column.slider(
        "Flag values beyond this many standard deviations",
        1.0,
        3.0,
        1.5,
        0.1,
        key="outlier_limit",
    )

    data = filtered[["name", measure]].dropna().copy()
    if len(data) < 3:
        st.info("Show at least three users to look for outliers.")
        return

    data["z"] = z_scores(data[measure]).round(2)
    data["status"] = np.where(data["z"].abs() > limit, "Outlier", "Typical")
    average = float(data[measure].mean())

    bars = (
        alt.Chart(data)
        .mark_bar(size=16, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                f"{measure}:Q", title=MEASURES[measure], axis=alt.Axis(tickCount=6)
            ),
            y=alt.Y("name:N", title=None, sort="-x", axis=alt.Axis(labelLimit=200)),
            color=alt.Color(
                "status:N",
                title=None,
                scale=alt.Scale(domain=["Typical", "Outlier"], range=[BLUE, ORANGE]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("name:N", title="Name"),
                alt.Tooltip(f"{measure}:Q", title=MEASURES[measure], format=".1f"),
                alt.Tooltip("z:Q", title="Z-score", format="+.2f"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )
    average_line = (
        alt.Chart(pd.DataFrame({"average": [average]}))
        .mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color="gray")
        .encode(
            x="average:Q",
            tooltip=[alt.Tooltip("average:Q", title="Average", format=".1f")],
        )
    )
    st.altair_chart((bars + average_line).properties(height=32 * len(data) + 90))

    outliers = data[data["status"] == "Outlier"].sort_values(
        "z", key=abs, ascending=False
    )
    if outliers.empty:
        st.caption(
            f"Average {average:.1f} (dashed line). Nobody is beyond {limit:.1f}."
        )
    else:
        found = "; ".join(
            f"{plain(name)} ({z:+.2f})"
            for name, z in zip(outliers["name"], outliers["z"])
        )
        st.caption(
            f"Average {average:.1f} (dashed line). Outliers with z-scores: {found}"
        )


@st.fragment
def show_chart_builder(filtered: pd.DataFrame) -> None:
    """FEATURE 12: build a chart by choosing what to compare."""
    st.subheader("Chart builder")
    mode = st.radio(
        "Chart type",
        ["Compare groups", "Relate two measures"],
        horizontal=True,
        key="builder_mode",
    )
    left, right = st.columns(2, gap="large")

    if mode == "Compare groups":
        group = left.selectbox(
            "Group by",
            list(GROUPINGS),
            format_func=GROUPINGS.__getitem__,
            key="builder_group",
        )
        value_labels = {"users": "Number of users"} | {
            column: f"Average {label[0].lower()}{label[1:]}"
            for column, label in MEASURES.items()
        }
        value = right.selectbox(
            "Show",
            list(value_labels),
            format_func=value_labels.__getitem__,
            key="builder_value",
        )
        if value == "users":
            data = filtered.groupby(group).size().reset_index(name="users")
        else:
            data = filtered.groupby(group)[value].mean().round(1).reset_index()

        chart = (
            alt.Chart(data)
            .mark_bar(color=BLUE, size=16, cornerRadiusEnd=4)
            .encode(
                x=alt.X(
                    f"{value}:Q",
                    title=value_labels[value],
                    axis=alt.Axis(tickMinStep=1),
                ),
                y=alt.Y(
                    f"{group}:N", title=None, sort="-x", axis=alt.Axis(labelLimit=200)
                ),
                tooltip=[
                    alt.Tooltip(f"{group}:N", title=GROUPINGS[group]),
                    alt.Tooltip(f"{value}:Q", title=value_labels[value]),
                ],
            )
            .properties(height=max(110, 32 * len(data) + 60))
        )
        st.altair_chart(chart)
        return

    x = left.selectbox(
        "Horizontal", list(MEASURES), format_func=MEASURES.__getitem__, key="builder_x"
    )
    y_options = [column for column in MEASURES if column != x]
    y = right.selectbox(
        "Vertical", y_options, format_func=MEASURES.__getitem__, key="builder_y"
    )
    data = filtered[["name", x, y]].dropna()

    tooltip = [
        alt.Tooltip("name:N", title="Name"),
        alt.Tooltip(f"{x}:Q", title=MEASURES[x], format=".1f"),
        alt.Tooltip(f"{y}:Q", title=MEASURES[y], format=".1f"),
    ]
    chart = (
        alt.Chart(data)
        .mark_circle(size=130, color=BLUE, opacity=1)
        .encode(
            x=alt.X(
                f"{x}:Q", title=MEASURES[x], scale=alt.Scale(zero=False, padding=20)
            ),
            y=alt.Y(
                f"{y}:Q", title=MEASURES[y], scale=alt.Scale(zero=False, padding=20)
            ),
            tooltip=tooltip,
        )
    )

    message = "Show at least three users with different values to fit a trend line."
    if len(data) >= 3 and data[x].nunique() > 1 and data[y].nunique() > 1:
        slope, intercept = np.polyfit(data[x], data[y], deg=1)
        r = float(np.corrcoef(data[x], data[y])[0, 1])
        ends = np.array([data[x].min(), data[x].max()])
        trend = pd.DataFrame({x: ends, y: slope * ends + intercept})
        chart = (
            alt.Chart(trend)
            .mark_line(color=ORANGE, strokeWidth=2)
            .encode(x=f"{x}:Q", y=f"{y}:Q")
            + chart
        )
        if abs(r) < 0.2:
            finding = "so there is almost no linear relationship"
        else:
            strength = (
                "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            )
            finding = f"a {strength} {'positive' if r > 0 else 'negative'} relationship"
        message = (
            f"Pearson r = {r:+.2f}, {finding}. The orange line is the least-squares fit. "
            f"With only {len(data)} users, treat it as a hint, not proof."
        )
    st.altair_chart(chart.properties(height=360))
    st.caption(message)


# ---------------------------------------------------------------------------
# Screens: SQL, export and quality, performance, feature guide
# ---------------------------------------------------------------------------


def use_sql_example() -> None:
    st.session_state["sql_query"] = SQL_EXAMPLES[st.session_state["sql_example"]]


@st.fragment
def show_sql(users: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> None:
    """FEATURE 13: query the data with SQL."""
    st.subheader("SQL console")
    all_tables = {"users": users, **tables}
    examples = list(SQL_EXAMPLES) if tables else ["Users per city"]

    st.session_state.setdefault("sql_query", SQL_EXAMPLES["Users per city"])
    st.selectbox(
        "Start from an example", examples, key="sql_example", on_change=use_sql_example
    )
    query = st.text_area(
        "Query",
        key="sql_query",
        height=170,
        help="SQLite syntax. Press Ctrl+Enter to run.",
    )
    st.button("Run query", type="primary", icon=":material/play_arrow:")

    try:
        result, was_cut = run_sql(query, all_tables)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as error:
        st.error(plain(explain_sql_error(error)))
    else:
        st.dataframe(result, hide_index=True)
        rows = "row" if len(result) == 1 else "rows"
        st.caption(f"{'First ' if was_cut else ''}{len(result):,} {rows}")

    with st.expander("Tables and columns"):
        for name, table in all_tables.items():
            st.markdown(f"**{name}** ({len(table)} rows)")
            st.code(", ".join(table.columns), language=None, wrap_lines=True)
    st.caption("Queries use all of the data and ignore the sidebar filters.")


def show_export(filtered: pd.DataFrame) -> None:
    """FEATURE 14: download the filtered users."""
    st.subheader("Export")
    rows = "user" if len(filtered) == 1 else "users"
    st.caption(
        f"Each file contains the {len(filtered)} {rows} that match the current filters."
    )

    csv, as_json, excel, vcard = st.columns(4)
    csv.download_button(
        "CSV",
        filtered.to_csv(index=False).encode(
            "utf-8-sig"
        ),  # Accents open correctly in Excel
        "users.csv",
        "text/csv",
        icon=":material/csv:",
    )
    as_json.download_button(
        "JSON",
        filtered.to_json(orient="records", indent=2, force_ascii=False),
        "users.json",
        "application/json",
        icon=":material/data_object:",
    )
    if EXCEL_AVAILABLE:
        excel.download_button(
            "Excel",
            to_excel(filtered),
            "users.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/table_view:",
        )
    else:
        excel.button(
            "Excel", disabled=True, help="To turn this on: pip install openpyxl"
        )
    vcard.download_button(
        "vCard",
        to_vcard(filtered),
        "users.vcf",
        "text/vcard",
        icon=":material/contacts:",
    )


def show_quality(users: pd.DataFrame) -> None:
    """FEATURE 4: show the result of the data quality audit."""
    st.subheader("Data quality")
    audit = audit_quality(users)
    passed = int((audit["Result"] == "Pass").sum())
    st.caption(f"{passed} of {len(audit)} checks passed on all {len(users)} users.")
    st.dataframe(audit, hide_index=True)


def show_performance(monitor: Monitor) -> None:
    """FEATURE 15: prove that caching works."""
    st.subheader("Is the cache working?")
    requests_per_run = 1 + len(ACTIVITY_ENDPOINTS)
    avoided = max(0, monitor.script_runs * requests_per_run - monitor.request_count)

    runs, made, saved, data = st.columns(4)
    runs.metric("Script runs", f"{monitor.script_runs:,}", border=True)
    made.metric("Network requests made", f"{monitor.request_count:,}", border=True)
    saved.metric("Network requests avoided", f"{avoided:,}", border=True)
    data.metric(
        "Data downloaded", f"{monitor.bytes_downloaded / 1024:,.0f} KB", border=True
    )
    st.caption(
        f"Counted since the server started. Without a cache, every script run would make "
        f"{requests_per_run} requests. Use any filter: script runs go up, requests made do not."
    )

    if st.button("Run speed test", icon=":material/speed:"):
        try:
            started = time.perf_counter()
            get_json("users", monitor)
            network_ms = (time.perf_counter() - started) * 1000
            fetch_users()  # Make sure the cache is warm before timing it
            started = time.perf_counter()
            fetch_users()
            cache_ms = (time.perf_counter() - started) * 1000
        except DataUnavailable:
            st.warning("The speed test needs an internet connection.")
        else:
            st.success(
                f"From the network: {network_ms:.0f} ms. From the cache: {cache_ms:.2f} ms. "
                f"The cache was about {network_ms / max(cache_ms, 0.001):,.0f} times faster."
            )

    if monitor.recent:
        st.markdown("**Latest network requests**")
        st.dataframe(pd.DataFrame(list(monitor.recent)), hide_index=True)


FEATURE_GUIDE = [
    (
        "Automatic retry",
        "Everywhere",
        "Failed requests are tried 3 times, waiting longer each time",
    ),
    (
        "Offline mode",
        "Everywhere",
        "If the API is down, the last saved copy is shown with a notice",
    ),
    (
        "Parallel requests",
        "Everywhere",
        "Tasks, posts and comments load at once and join the users",
    ),
    (
        "Data quality audit",
        "Export and quality",
        "Seven checks for missing, duplicate or odd values",
    ),
    (
        "Typo-tolerant search",
        "Sidebar",
        "Search for 'Leane' and it suggests Leanne Graham",
    ),
    (
        "Combined filters",
        "Sidebar",
        "City, company, hemisphere and tasks completed work together",
    ),
    (
        "Shareable links",
        "Address bar",
        "Filters are saved in the URL, so a link restores the view",
    ),
    (
        "Click-through profiles",
        "Overview",
        "Select a table row to see contact details, tasks and posts",
    ),
    ("World map", "Map", "Pan, zoom and hover over every user's location"),
    (
        "Distance engine",
        "Map",
        "Haversine distances and great-circle routes between users",
    ),
    (
        "Outlier detection",
        "Analysis",
        "Z-scores flag unusual users, with an adjustable limit",
    ),
    (
        "Chart builder",
        "Analysis",
        "Group by any field, or relate two measures with a trend line",
    ),
    (
        "SQL console",
        "SQL",
        "Joins and window functions in a read-only, time-limited sandbox",
    ),
    (
        "Exports",
        "Export and quality",
        "CSV, JSON, two-sheet Excel workbook and vCard contacts",
    ),
    (
        "Cache monitor",
        "Performance",
        "Counts real requests and times the cache against the network",
    ),
]


def show_feature_guide() -> None:
    st.subheader("The 15 extra features")
    guide = pd.DataFrame(
        FEATURE_GUIDE, columns=["Feature", "Where to find it", "What it does"]
    )
    guide.insert(0, "No.", range(1, len(guide) + 1))
    st.dataframe(
        guide,
        hide_index=True,
        height=35 * (len(guide) + 1) + 3,
        column_config={"No.": st.column_config.NumberColumn(width="small")},
    )


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Data Explorer", page_icon=":material/explore:", layout="wide"
    )
    monitor = get_monitor()
    monitor.count_run()

    st.title("Data Explorer")
    st.caption(
        "The JSONPlaceholder user directory, with each user's tasks, posts and location."
    )

    try:
        raw_users, users_saved_at = load_users()
    except DataUnavailable:
        st.error(
            "The user data could not be loaded. Check your internet connection and try again."
        )
        st.button("Try again", type="primary")
        return

    raw_activity, activity_saved_at = load_activity()
    tables = build_activity_frames(raw_activity)
    users = add_activity(build_users_frame(raw_users), tables)

    saved_at = users_saved_at or activity_saved_at
    if saved_at:
        st.warning(f"The API is not responding. Showing the copy saved on {saved_at}.")
    if not tables:
        st.warning(
            "Tasks, posts and comments could not be loaded, so some features are off."
        )

    read_filters_from_url()
    filtered = show_sidebar(users)
    show_metrics(users, filtered)

    overview, map_tab, analysis, sql, export, performance, guide = st.tabs(
        [
            "Overview",
            "Map",
            "Analysis",
            "SQL",
            "Export and quality",
            "Performance",
            "Feature guide",
        ]
    )
    nobody = "No users match these filters. Change them or choose Reset filters in the sidebar."

    with overview:
        if filtered.empty:
            st.info(nobody)
        else:
            table_column, chart_column = st.columns([2, 1], gap="medium")
            with table_column:
                selected_user = show_users_table(filtered)
            with chart_column:
                show_city_chart(filtered)
            if selected_user:
                show_profile(selected_user, tables)

    with map_tab:
        if filtered.empty:
            st.info(nobody)
        else:
            show_map(filtered)

    with analysis:
        if filtered.empty:
            st.info(nobody)
        elif not tables:
            st.info(
                "Analysis needs the tasks, posts and comments, which are not available now."
            )
        else:
            show_outliers(filtered)
            st.divider()
            show_chart_builder(filtered)

    with sql:
        show_sql(users, tables)

    with export:
        if filtered.empty:
            st.info(nobody)
        else:
            show_export(filtered)
        st.divider()
        show_quality(users)

    with performance:
        show_performance(monitor)

    with guide:
        show_feature_guide()


if __name__ == "__main__":
    main()

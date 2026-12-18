"""A small seeded DuckDB sandbox with synthetic orders and customers, locked down before any model SQL touches it."""

from __future__ import annotations

import random
from datetime import date, timedelta

import duckdb

from .schema import REGIONS, SANDBOX_DDL, SEGMENTS, STATUSES

START, END = date(2024, 1, 1), date(2025, 12, 31)


def build_sandbox(seed: int = 7, customers: int = 300, orders: int = 3000, lock: bool = True) -> duckdb.DuckDBPyConnection:
    rng = random.Random(seed)
    con = duckdb.connect(":memory:")
    con.execute(SANDBOX_DDL)
    span = (END - START).days
    con.executemany(
        "INSERT INTO V_CUSTOMERS VALUES (?, ?, ?, ?)",
        [(i, START + timedelta(days=rng.randint(0, span)), rng.choice(SEGMENTS), rng.choice(REGIONS)) for i in range(1, customers + 1)],
    )
    con.executemany(
        "INSERT INTO V_ORDERS VALUES (?, ?, ?, ?, ?, ?)",
        [
            (i, rng.randint(1, customers), START + timedelta(days=rng.randint(0, span)),
             rng.choices(STATUSES, weights=[2, 3, 6, 1])[0], round(rng.uniform(10, 2000), 2), rng.choice(REGIONS))
            for i in range(1, orders + 1)
        ],
    )
    if lock:  # after this, model-written SQL cannot read or write files or change settings
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
    return con

"""The data model the model is trained on. It mirrors the curated views in the snowflake-sql-agent project."""

REGIONS = ["NA", "EMEA", "APAC"]
STATUSES = ["PLACED", "SHIPPED", "DELIVERED", "CANCELLED"]
SEGMENTS = ["SMB", "MID_MARKET", "ENTERPRISE"]
YEARS = [2024, 2025]

SCHEMA_TEXT = """V_ORDERS(order_id INTEGER, customer_id INTEGER, order_date DATE, status VARCHAR, amount_usd DECIMAL(12,2), region VARCHAR)
  status is one of PLACED, SHIPPED, DELIVERED, CANCELLED; region is one of NA, EMEA, APAC
V_CUSTOMERS(customer_id INTEGER, signup_date DATE, segment VARCHAR, region VARCHAR)
  segment is one of SMB, MID_MARKET, ENTERPRISE"""

SANDBOX_DDL = """
CREATE TABLE V_ORDERS (order_id INTEGER, customer_id INTEGER, order_date DATE, status VARCHAR,
                       amount_usd DECIMAL(12,2), region VARCHAR);
CREATE TABLE V_CUSTOMERS (customer_id INTEGER, signup_date DATE, segment VARCHAR, region VARCHAR);
"""

UNANSWERABLE_SQL = "SELECT 'UNANSWERABLE' AS reason"

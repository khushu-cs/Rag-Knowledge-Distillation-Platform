"""Step 2 - Silver layer.

Takes the bronze Parquet (4M rows, every product) and builds one clean table of
bank complaints: credit cards plus checking and savings accounts.

What changes between bronze and silver:
  * column names become snake_case
  * dates become real dates, IDs become integers
  * the CFPB's privacy masks in the narrative are made readable
      XX/XX/XXXX  -> [date]       XXXX -> [redacted]     {$40.00} -> $40.00
  * new columns: month, days_to_company, dollar amount mentioned,
    narrative length, credit-bureau flag
  * exact duplicate narratives (same story filed twice) are flagged, not dropped

Every rule is checked afterwards; results go to reports/data_quality.csv.
"""
import duckdb
import pandas as pd

from config import BANK_PRODUCTS, BRONZE_DIR, COLUMN_MAP, CREDIT_BUREAUS, REPORTS_DIR, SILVER_DIR

US_STATES = (
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
    "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR GU VI AS MP UM AA AE AP FM MH PW"
).split()


def sql_list(values):
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def build(con):
    renames = ",\n        ".join(f'"{src}" AS {dst}' for src, dst in COLUMN_MAP.items())
    con.execute(f"""
        CREATE OR REPLACE VIEW bronze AS
        SELECT {renames}, _source_file, _row_hash
        FROM read_parquet('{BRONZE_DIR}/*.parquet')
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE silver AS
        WITH base AS (
            SELECT
                CAST(complaint_id AS BIGINT)                AS complaint_id,
                CAST(date_received AS DATE)                 AS date_received,
                CAST(date_sent_to_company AS DATE)          AS date_sent_to_company,
                product, sub_product, issue, sub_issue,
                trim(company)                               AS company,
                upper(trim(state))                          AS state,
                zip_code, tags, submitted_via, company_response,
                company_public_response,
                timely_response = 'Yes'                     AS timely,
                narrative                                   AS narrative_raw,
                _source_file
            FROM bronze
            WHERE product IN ({sql_list(BANK_PRODUCTS)})
        ),
        cleaned AS (
            SELECT *,
                regexp_replace(
                  regexp_replace(
                    regexp_replace(
                      regexp_replace(narrative_raw, 'XX/XX/(XXXX|\\d{{4}})', '[date]', 'g'),
                    'X{{2,}}', '[redacted]', 'g'),
                  '\\{{\\$([0-9,.]+)\\}}', '$\\1', 'g'),
                '\\s+', ' ', 'g')                            AS narrative
            FROM base
        )
        SELECT
            complaint_id, date_received, date_sent_to_company,
            date_trunc('month', date_received)::DATE       AS month,
            date_sent_to_company - date_received           AS days_to_company,
            product, sub_product, issue, sub_issue, company,
            company IN ({sql_list(CREDIT_BUREAUS)})        AS is_credit_bureau,
            state, zip_code, tags,
            coalesce(tags LIKE '%Servicemember%', false)   AS is_servicemember,
            coalesce(tags LIKE '%Older American%', false)  AS is_older_american,
            submitted_via, company_response, company_public_response, timely,
            company_response = 'Closed with monetary relief' AS monetary_relief,
            narrative IS NOT NULL                          AS has_narrative,
            narrative,
            length(narrative)                              AS narrative_chars,
            len(regexp_extract_all(narrative_raw, 'X{{2,}}')) AS redactions,
            list_max(list_transform(
                regexp_extract_all(narrative_raw, '\\{{\\$([0-9,.]+)\\}}', 1),
                lambda x: TRY_CAST(replace(x, ',', '') AS DOUBLE)))  AS max_amount_mentioned,
            count(*) OVER (PARTITION BY narrative) > 1
                AND narrative IS NOT NULL                  AS duplicate_narrative,
            _source_file
        FROM cleaned
        ORDER BY complaint_id
    """)


def quality_checks(con):
    one = lambda q: con.execute(q).fetchone()[0]
    bronze_rows = one("SELECT count(*) FROM bronze")
    silver_rows = one("SELECT count(*) FROM silver")
    bank_bronze = one(f"SELECT count(*) FROM bronze WHERE product IN ({sql_list(BANK_PRODUCTS)})")

    checks = [
        # (check, layer, rule, bad rows, action)
        ("Every bank row reached silver", "silver", f"silver rows = bank rows in bronze ({bank_bronze:,})",
         abs(silver_rows - bank_bronze), "stop the pipeline"),
        ("Complaint ID is unique", "bronze", "no ID appears twice across the 4 files",
         one("SELECT count(*) - count(DISTINCT complaint_id) FROM bronze"), "stop the pipeline"),
        ("Complaint ID is a whole number", "silver", "ID casts to an integer",
         one("SELECT count(*) FROM silver WHERE complaint_id IS NULL"), "stop the pipeline"),
        ("Date received is a valid date", "silver", "date parses",
         one("SELECT count(*) FROM silver WHERE date_received IS NULL"), "stop the pipeline"),
        ("Dates fall inside the files' window", "silver", "1 Jul 2025 to 28 Feb 2026",
         one("SELECT count(*) FROM silver WHERE date_received NOT BETWEEN DATE '2025-07-01' AND DATE '2026-02-28'"),
         "stop the pipeline"),
        ("Sent to company on or after received", "silver", "days_to_company >= 0",
         one("SELECT count(*) FROM silver WHERE days_to_company < 0"), "flag"),
        ("Issue is filled in", "silver", "issue is not empty",
         one("SELECT count(*) FROM silver WHERE issue IS NULL"), "flag"),
        ("Company is filled in", "silver", "company is not empty",
         one("SELECT count(*) FROM silver WHERE company IS NULL"), "flag"),
        ("State is a US state or territory", "silver", "two-letter postal code",
         one(f"SELECT count(*) FROM silver WHERE state IS NOT NULL AND state NOT IN ({sql_list(US_STATES)})"),
         "keep, shown as Unknown"),
        ("State is missing", "silver", "state is empty",
         one("SELECT count(*) FROM silver WHERE state IS NULL"), "keep, shown as Unknown"),
        ("Timely response is Yes or No", "bronze", "only two allowed values",
         one(f"SELECT count(*) FROM bronze WHERE product IN ({sql_list(BANK_PRODUCTS)}) "
             "AND timely_response NOT IN ('Yes','No')"), "flag"),
        ("Narrative is very short", "silver", "under 50 characters",
         one("SELECT count(*) FROM silver WHERE has_narrative AND narrative_chars < 50"),
         "kept, left out of the search index"),
        ("Same narrative filed more than once", "silver", "identical text on different IDs",
         one("SELECT count(*) FROM silver WHERE duplicate_narrative"),
         "kept for counts, indexed once"),
        ("Credit bureau filed under Credit card", "silver", "Equifax, Experian, TransUnion",
         one("SELECT count(*) FROM silver WHERE is_credit_bureau"),
         "tagged; left out of bank scorecards"),
        ("Narrative missing", "silver", "consumer did not share a story",
         one("SELECT count(*) FROM silver WHERE NOT has_narrative"),
         "kept for counts; not searchable"),
    ]
    df = pd.DataFrame(checks, columns=["check", "layer", "rule", "rows_affected", "action"])
    df["share_of_silver"] = (df["rows_affected"] / silver_rows).round(4)
    stop = df["action"].eq("stop the pipeline")
    df["status"] = "pass"
    df.loc[~stop & df["rows_affected"].gt(0), "status"] = "warn"
    df.loc[stop & df["rows_affected"].gt(0), "status"] = "FAIL"
    return df, bronze_rows, silver_rows


def main():
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    build(con)
    dq, bronze_rows, silver_rows = quality_checks(con)
    dq.to_csv(REPORTS_DIR / "data_quality.csv", index=False)
    print(dq[["check", "rows_affected", "status"]].to_string(index=False))
    if (dq["status"] == "FAIL").any():
        raise SystemExit("Data quality check failed; silver not written.")

    con.execute(f"COPY silver TO '{SILVER_DIR / 'complaints.parquet'}' (FORMAT parquet, COMPRESSION zstd)")
    print(f"silver  {silver_rows:,} bank complaints (from {bronze_rows:,} bronze rows)")


if __name__ == "__main__":
    main()

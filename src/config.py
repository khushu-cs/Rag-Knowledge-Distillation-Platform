"""Paths and settings shared by every step of the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"          # the CFPB zip files, untouched
BRONZE_DIR = ROOT / "data" / "bronze"    # every raw row as Parquet, one file per zip
SILVER_DIR = ROOT / "data" / "silver"    # bank complaints: typed, cleaned, checked
GOLD_DIR = ROOT / "data" / "gold"        # analysis tables built with SQL
INDEX_DIR = ROOT / "data" / "index"      # search index for the RAG step (committed)
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
IMAGES_DIR = ROOT / "images"
SQL_DIR = ROOT / "sql"

# The archive holds every consumer-finance product. This project keeps the two
# products a retail bank owns end to end.
BANK_PRODUCTS = ("Credit card", "Checking or savings account")

# CFPB column names -> snake_case names used everywhere after bronze
COLUMN_MAP = {
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company public response": "company_public_response",
    "Company": "company",
    "State": "state",
    "ZIP code": "zip_code",
    "Tags": "tags",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent_to_company",
    "Company response to consumer": "company_response",
    "Timely response?": "timely_response",
    "Complaint ID": "complaint_id",
}

# Credit bureaus show up under "Credit card" when a consumer disputes a card
# on their credit report. They are not card issuers, so we tag them.
CREDIT_BUREAUS = (
    "EQUIFAX, INC.",
    "Experian Information Solutions Inc.",
    "TRANSUNION INTERMEDIATE HOLDINGS, INC.",
)

RANDOM_SEED = 42

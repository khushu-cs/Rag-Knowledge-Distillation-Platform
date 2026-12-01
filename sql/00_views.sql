-- Shared view over the silver table. Every gold query reads from here.
CREATE OR REPLACE VIEW complaints AS
SELECT * FROM read_parquet('data/silver/complaints.parquet');

-- Bank-only view: drops the credit bureaus that CFPB files under "Credit card".
CREATE OR REPLACE VIEW bank_complaints AS
SELECT * FROM complaints WHERE NOT is_credit_bureau;

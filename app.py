"""
Northbridge Bank - Credit Risk Natural-Language Query Engine (Streamlit app)

Converted from the notebook "Project 3 - Credit Risk Query Engine".

Pipeline (unchanged from the notebook):
    1. Intent classification      -> verified template vs. freshly generated SQL
    2. Query construction         -> load template from library OR generate SQL with the LLM
    3. Validation gate (5 checks) -> read-only shape, schema conformance, EXPLAIN dry run,
                                     LLM relevance check, template integrity
    4. Retry once (generated track only) with the validation error fed back to the LLM
    5. Escalate to a human analyst if validation still fails
    6. Execute on a READ-ONLY SQLite connection + reasonableness checks
    7. Generate a business-ready narrative; confidence = relevance-check confidence

Run locally:
    streamlit run app.py
"""

import json
import os
import re
import sqlite3
import tempfile
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
import sqlparse
import streamlit as st
from langchain_openai import ChatOpenAI


# =============================================================================
# Page configuration
# =============================================================================
st.set_page_config(
    page_title="Credit Risk Query Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_DB_PATH = "credit_risk_portfolio.db"
DEFAULT_TEST_CSV = "test_queries.csv"
AUDIT_LOG_FILE = "audit_log.jsonl"
GENERATION_MODEL = "gpt-4o-mini"   # llm in the notebook
EVALUATOR_MODEL = "gpt-4o"         # evaluator_llm in the notebook
TABLES = ["sector_master", "loan_master", "borrower_rating", "provisioning"]


# =============================================================================
# Credentials (st.secrets -> environment variables -> config.json)
# =============================================================================
def _read_secret(name):
    """Return a value from Streamlit secrets if a secrets file exists, else None."""
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def load_credentials():
    """
    Loads OPENAI_API_KEY and OPENAI_API_BASE in this order of priority:
      1. .streamlit/secrets.toml (or Streamlit Cloud secrets)
      2. environment variables
      3. config.json (same file the notebook used)
    The values are then stored in environment variables, exactly as in the notebook.
    """
    api_key = _read_secret("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    api_base = (
        _read_secret("OPENAI_API_BASE")
        or os.environ.get("OPENAI_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
    )

    if (not api_key or not api_base) and os.path.exists("config.json"):
        with open("config.json", "r") as file:                     # Open the config file in read mode
            config = json.load(file)                                # Load the JSON content as a dictionary
            api_key = api_key or config.get("OPENAI_API_KEY")       # Extract the API key from the config
            api_base = api_base or config.get("OPENAI_API_BASE")    # Extract the OpenAI base URL from the config

    # Store API credentials in environment variables
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    if api_base:
        os.environ["OPENAI_BASE_URL"] = api_base
    return api_key, api_base


OPENAI_API_KEY, OPENAI_API_BASE = load_credentials()


# =============================================================================
# LLM set-up (cached so the clients are created once per server process)
# =============================================================================
@st.cache_resource(show_spinner=False)
def get_llms(api_key, api_base):
    kwargs = {"api_key": api_key}
    if api_base:
        kwargs["base_url"] = api_base
    _llm = ChatOpenAI(model=GENERATION_MODEL, temperature=0, **kwargs)
    _evaluator_llm = ChatOpenAI(model=EVALUATOR_MODEL, temperature=0, **kwargs)
    return _llm, _evaluator_llm


if OPENAI_API_KEY:
    llm, evaluator_llm = get_llms(OPENAI_API_KEY, OPENAI_API_BASE)
else:
    llm, evaluator_llm = None, None


# =============================================================================
# Database (read-only connection, one per user session)
# =============================================================================
def resolve_db_path():
    """DB path from secrets/env, or an uploaded copy stored for this session."""
    if st.session_state.get("uploaded_db_path"):
        return st.session_state["uploaded_db_path"]
    return _read_secret("DB_PATH") or os.environ.get("DB_PATH") or DEFAULT_DB_PATH


def get_connection(db_path):
    """
    Read-only SQLite connection (URI mode with ?mode=ro, as in the notebook).
    check_same_thread=False because Streamlit may rerun the script on another thread.
    """
    key = f"conn::{db_path}"
    if key not in st.session_state:
        st.session_state[key] = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, check_same_thread=False
        )
    return st.session_state[key]


# =============================================================================
# Database schema provided to the LLM (unchanged from the notebook)
# =============================================================================
database_schema = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""


# =============================================================================
# Verified Query Template Library (unchanged from the notebook)
# =============================================================================

# VQ1: Sector-wise Outstanding and NPA Breakdown
sql_1 = """SELECT
  sm.sector_name,
  SUM(lm.total_outstanding) / 1000000.0 AS total_outstanding_million,
  SUM(CASE WHEN lm.asset_classification IN ('Substandard', 'Doubtful', 'Loss')
           THEN lm.total_outstanding ELSE 0 END) / 1000000.0 AS npa_exposure_million
FROM loan_master AS lm
JOIN sector_master AS sm ON lm.sector_code = sm.sector_code
GROUP BY sm.sector_name
ORDER BY total_outstanding_million DESC;"""

# VQ2: Portfolio Outstanding by Loan Category
sql_2 = """SELECT
  loan_category,
  SUM(total_outstanding) / 1000000.0 AS total_outstanding_million,
  COUNT(loan_account_number) AS loan_count
FROM loan_master
GROUP BY loan_category
ORDER BY total_outstanding_million DESC;
"""

# VQ3: IFRS 9 Stage-wise ECL Summary
sql_3 = """SELECT
  ifrs9_stage,
  COUNT(DISTINCT loan_account_number) AS loan_count,
  SUM(ead_amount) / 1000000.0 AS total_ead_million,
  SUM(ecl_amount) / 1000000.0 AS total_ecl_million
FROM
  provisioning
WHERE
  reporting_date = '2025-09-30'
GROUP BY
  ifrs9_stage
ORDER BY
  ifrs9_stage;"""

# VQ4: Provision Coverage Ratio by Sector
sql_4 = """SELECT
  sm.sector_name,
  AVG(p.provision_coverage_ratio) AS average_provision_coverage_ratio
FROM
  provisioning AS p
JOIN
  loan_master AS lm ON p.loan_account_number = lm.loan_account_number
JOIN
  sector_master AS sm ON lm.sector_code = sm.sector_code
WHERE
  p.reporting_date = '2025-09-30'
GROUP BY
  sm.sector_name
ORDER BY
  average_provision_coverage_ratio DESC;"""

# VQ5: Top 10 Loan Exposures
sql_5 = """SELECT
  lm.borrower_name,
  sm.sector_name,
  ROUND(lm.total_outstanding / 1000000.0, 2) AS total_outstanding_million,
  lm.asset_classification
FROM
  loan_master AS lm
JOIN
  sector_master AS sm ON lm.sector_code = sm.sector_code
ORDER BY
  lm.total_outstanding DESC
LIMIT 10;"""

# VQ6: Top 5 Business Group Exposures
sql_6 = """SELECT
  group_name,
  COUNT(loan_account_number) AS loan_count,
  SUM(total_outstanding) / 1000000.0 AS total_outstanding_million
FROM
  loan_master
WHERE
  group_name IS NOT NULL
GROUP BY
  group_name
ORDER BY
  total_outstanding_million DESC
LIMIT 5;"""

# VQ7: All Overdue Loan Accounts
sql_7 = """SELECT
  lm.loan_account_number,
  lm.borrower_name,
  sm.sector_name,
  lm.total_outstanding / 1000000.0 AS total_outstanding_million,
  lm.days_past_due,
  lm.asset_classification
FROM
  loan_master AS lm
JOIN
  sector_master AS sm ON lm.sector_code = sm.sector_code
WHERE
  lm.days_past_due > 0
ORDER BY
  lm.days_past_due DESC;"""

# VQ8: DPD Bucket Distribution
sql_8 = """SELECT
  CASE
    WHEN days_past_due = 0 THEN '0 (Current)'
    WHEN days_past_due BETWEEN 1 AND 30 THEN '1-30'
    WHEN days_past_due BETWEEN 31 AND 60 THEN '31-60'
    WHEN days_past_due BETWEEN 61 AND 90 THEN '61-90'
    ELSE '90+'
  END AS dpd_bucket,
  COUNT(loan_account_number) AS loan_count,
  SUM(total_outstanding) / 1000000.0 AS total_outstanding_million
FROM
  loan_master
GROUP BY
  dpd_bucket
ORDER BY
  CASE
    WHEN dpd_bucket = '0 (Current)' THEN 0
    WHEN dpd_bucket = '1-30' THEN 1
    WHEN dpd_bucket = '31-60' THEN 2
    WHEN dpd_bucket = '61-90' THEN 3
    ELSE 4
  END;"""

# VQ9: Latest Rating Downgrades
sql_9 = """SELECT
  borrower_id,
  previous_rating,
  internal_rating,
  pd_estimate
FROM
  borrower_rating
WHERE
  rating_date = '2025-09-30' AND rating_direction = 'Downgraded'
ORDER BY
  pd_estimate DESC;"""

# VQ10: ECL Trend Across Reporting Quarters
sql_10 = """SELECT
  reporting_date,
  SUM(ecl_amount) / 1000000.0 AS total_ecl_million
FROM
  provisioning
GROUP BY
  reporting_date
ORDER BY
  reporting_date;"""

verified_query_library = {
    'VQ1': {
        'description': 'Sector-wise total outstanding and NPA amount breakdown across all sectors',
        'sql': sql_1
    },
    'VQ2': {
        'description': 'Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)',
        'sql': sql_2
    },
    'VQ3': {
        'description': 'IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter',
        'sql': sql_3
    },
    'VQ4': {
        'description': 'Average provision coverage ratio by sector for the latest reporting quarter',
        'sql': sql_4
    },
    'VQ5': {
        'description': 'Top 10 largest loan exposures by outstanding amount at the borrower level',
        'sql': sql_5
    },
    'VQ6': {
        'description': 'Top 5 largest exposures aggregated at the business group level',
        'sql': sql_6
    },
    'VQ7': {
        'description': 'All overdue loan accounts with their days past due and asset classification',
        'sql': sql_7
    },
    'VQ8': {
        'description': 'Distribution of loans across days-past-due buckets showing aging profile of the portfolio',
        'sql': sql_8
    },
    'VQ9': {
        'description': 'Borrowers whose internal rating was downgraded in the latest rating cycle',
        'sql': sql_9
    },
    'VQ10': {
        'description': 'Expected credit loss trend across all reporting quarters showing provisioning movement over time',
        'sql': sql_10
    }
}


# =============================================================================
# Tool 1: Intent Classification
# =============================================================================
def classify_intent(user_question, query_library):
    '''
    Classifies the user question and decides which route to take.

    Parameters:
    - user_question (str): The natural language question from the user.
    - query_library (dict): The verified query template library.

    Returns:
    - dict: Contains 'route' (verified or generated),
                     'query_id' (template ID or None),
                     'match_reason' (short explanation of the decision).
    '''

    library_descriptions = '\n'.join(
        [f"{qid}: {entry['description']}" for qid, entry in query_library.items()]
    )

    classification_prompt = f"""
You are an expert in SQL. Your role is to classify users intent based on the user's natural language question into one of two routes: 'verified' or 'generated'.

The questions come from a credit risk database (loans, borrowers, business groups, sectors, NPAs, overdue accounts, exposure). Terms such as NPA, DPD and exposure are standard credit-risk terms.

Routes:
- 'verified': The question can be answered by exactly one of the pre-defined queries in the library below, using the same metric, the same level of detail (individual loans, borrowers, business groups, sectors or loan categories) and the same scope. Filters such as a specific sector, a top-N or a date are applied later, so a template that is broader than the question on filters alone is still a match.
- 'generated': The question is novel. Choose this if no single verified query fits, if the question needs a different metric, level of detail or combination of tables than any template provides, or if it needs more than one template combined. A new read-only SELECT query will be written for it.

Rules:
1. Match on meaning, not on keywords. Compare the question to each description.
2. Do not match a question about one level of detail to a template built for another.
3. Never force a match. If you are unsure or the match is only partial, choose 'generated'.
4. If the route is 'generated', 'query_id' must be null. If the route is 'verified', 'query_id' must be one of the IDs listed below.

Think step-by-step: (1) identify the metric, the level of detail and the scope in the user question, (2) read every verified query description, (3) decide whether one of them clearly matches on all three, (4) output the decision in the JSON format below.

User Question:
{user_question}

Available Verified Queries (query_id: description):
{library_descriptions}

### OUTPUT

Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()
    # Extract JSON from potential markdown blocks
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}


# =============================================================================
# Tool 2: Query Generation
# =============================================================================
def generate_query(user_question, schema_context):
    '''
    Generates a candidate SQL query for a novel question using the database schema.

    Parameters:
    - user_question (str): The natural language question.
    - schema_context (str): Full database schema description.

    Returns:
    - str: Candidate SQL query as a string.
    '''

    generation_prompt = f"""
You are an expert in SQL and financial risk analysis. Your task is to write a SQLite SQL query based on a user's question and the provided database schema.

Here are the rules you must follow:
1. The query must be read-only; only use SELECT statements. Do not use any DDL or DML statements.
2. Only use table and column names that exist in the provided schema. Do not invent new ones.
3. Return only the SQL query as a raw string, without any additional text or markdown formatting.
4. Ensure the SQL query directly answers the user's question.
5. When dealing with dates, assume the latest available date for filtering, which is '2025-09-30' for both `reporting_date` in the `provisioning` table and `rating_date` in the `borrower_rating` table, unless the user specifies a different date.
6. For asset classification, 'NPA' refers to `asset_classification IN ('Substandard', 'Doubtful', 'Loss')`.
7. Convert monetary amounts (e.g., total_outstanding, sanctioned_amount, ecl_amount, ead_amount) to millions by dividing by 1000000.0 and rounding to two decimal places, unless otherwise specified by the user.
8. Pay close attention to aggregations and groupings based on the user's request.
9. If the user asks for a 'trend' or 'movement over time', ensure the query includes `reporting_date` or `rating_date` in the SELECT clause and groups by it, ordering chronologically.
10. Return exactly ONE statement. Do not put a semicolon anywhere (not even at the end), do not add SQL comments, and never write a second statement or any text after the query.

Database Schema:
{schema_context}

User Question:
{user_question}

SQL Query:
"""

    sql = llm.invoke(generation_prompt).content.strip()
    # Strip markdown fences if present
    sql = re.sub(r'^```sql\s*|\s*```$', '', sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    sql = re.sub(r'^```\s*|\s*```$', '', sql, flags=re.MULTILINE).strip()
    return sql


# =============================================================================
# Tool 3: Query Validation (five checks)
# =============================================================================
def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):
    '''
    Validates a candidate SQL query through five checks before execution.

    Parameters:
    - user_question (str): The original user question.
    - candidate_sql (str): The SQL query to validate.
    - db_connection: SQLite connection object.
    - query_library (dict): Verified query library (for integrity check).
    - query_id (str, optional): Template ID if from verified track.

    Returns:
    - dict: Contains 'passed' (bool), 'failed_check' (str or None), 'details' (str),
            and 'relevance_confidence' (float, 0-1).
    '''

    result = {
        'passed': False,
        'failed_check': None,
        'details': '',
        'relevance_confidence': None
    }

    # Check 1: Read-only shape check
    sql_upper = candidate_sql.upper().strip()
    forbidden_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'TRUNCATE', 'REPLACE', 'ATTACH']
    if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Query must start with SELECT or WITH'
        return result
    for kw in forbidden_keywords:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            result['failed_check'] = 'read_only_shape'
            result['details'] = f'Forbidden keyword detected: {kw}'
            return result
    if ';' in candidate_sql.rstrip(';').rstrip():
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Multiple statements are not allowed'
        return result

    # Check 2: Schema conformance check
    cur = db_connection.cursor()
    real_tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    real_columns = set()
    for t in real_tables:
        for col_info in cur.execute(f"PRAGMA table_info({t})").fetchall():
            real_columns.add(col_info[1].lower())
    parsed = sqlparse.parse(candidate_sql)[0]
    tokens = [str(t).strip().lower() for t in parsed.flatten() if t.ttype is None or 'Name' in str(t.ttype)]
    referenced_identifiers = re.findall(r'\b[a-z_][a-z0-9_]*\b', candidate_sql.lower())
    sql_keywords = {'select','from','where','and','or','group','by','order','having','limit','join','on','as','case',
                    'when','then','else','end','sum','count','avg','min','max','round','desc','asc','left','right',
                    'inner','outer','distinct','null','is','not','in','like','with','union','all','between','coalesce'}
    unknown = [tok for tok in referenced_identifiers
               if tok not in sql_keywords and tok not in real_columns and tok not in real_tables
               and not tok.isdigit() and tok not in ('s', 'l', 'p', 'r', 'e6')]
    # As in the notebook, unknown identifiers (aliases, string literals, functions) are
    # recorded for transparency; hard schema errors are caught by the EXPLAIN dry run below.
    result['unknown_identifiers'] = sorted(set(unknown))

    # Check 3: Parse-and-plan dry run using EXPLAIN
    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()
    except sqlite3.Error as e:
        result['failed_check'] = 'parse_plan_dry_run'
        result['details'] = f'SQL failed to parse or plan: {str(e)}'
        return result

    # Check 4: LLM relevance check
    is_verified_track = query_id is not None and query_id in query_library
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all sectors/categories/stages rather than filtering to "
        "just what the user asked). A separate response-generation step will filter and "
        "highlight the relevant rows afterward. Do NOT fail this query for lacking a "
        "WHERE clause that narrows to the user's specific sector/category/stage — judge "
        "only whether the underlying metric, tables, and aggregation logic match the "
        "question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped/filtered to answer it directly."
    )

    relevance_prompt = f"""
You are an expert in SQL and financial risk analysis. Your role is to
judge whether a SQL query is semantically relevant to the user's
natural language question, that is, whether its result would correctly
answer that question.

Rules you must follow:
1. Judge relevance only. Do not check syntax, SQL keywords or schema
conformance, because other checks already do that. Do not run the
query.
2. Check each of these against the question:
  - Metric: the query calculates what was asked (for example
outstanding, exposure, ECL, NPA amount, days past due, rating).
  - Tables and columns: it uses the tables and columns that hold that metric.
  - Level of detail: it works at the level the user asked for
(individual loans, borrowers, business groups, sectors or loan
categories). A query at a different level is not relevant.
  - Aggregation: the aggregation and grouping match the question. An
overall, total or portfolio-level question may be answered by a single
aggregated row, and this is correct. Do not fail it for returning one
row.
  - NPA logic: NPA means `asset_classification IN ('Substandard',
'Doubtful', 'Loss')`.
  - Dates: unless the user gives a different date, the latest date,
'2025-09-30', is correct for `reporting_date` and `rating_date`. A
trend question must group by date and order it chronologically.
  - Filters: it applies the filters the user mentioned and does not
add filters the user did not ask for.
3. Do not fail the query for style, such as aliases, column order,
rounding, or converting amounts to millions.
4. Answer "yes" only if the result would directly answer the question.
Answer "no" if the metric, level of detail, aggregation or filter is
wrong, or if an important part of the question is missing.
5. Confidence: use 0.9 to 1.0 for a clear match, 0.6 to 0.8 for a
probable match with a small doubt, and below 0.6 when the match is
doubtful or wrong. A "no" verdict must have a confidence of 0.5 or
lower.

Query context:
{track_context}

User Question:
{user_question}

Candidate SQL:
{candidate_sql}

### OUTPUT
Return ONLY a JSON dictionary:
{{
 "verdict": "yes" or "no",
 "confidence": 0.0 to 1.0,
 "reason": "one short sentence"
}}

"""
    relevance_response = evaluator_llm.invoke(relevance_prompt).content.strip()
    json_match = re.search(r'\{.*\}', relevance_response, re.DOTALL)
    relevance_json = None
    if json_match:
        try:
            relevance_json = json.loads(json_match.group())
        except json.JSONDecodeError:
            relevance_json = None
    if relevance_json is not None:
        result['relevance_confidence'] = relevance_json.get('confidence', 0.0)
        result['relevance_reason'] = relevance_json.get('reason')
        if relevance_json.get('verdict') == 'no' or relevance_json.get('confidence', 0.0) < 0.6:
            result['failed_check'] = 'llm_relevance'
            result['details'] = f"Relevance check failed: {relevance_json.get('reason', 'unknown')}"
            return result

    # Check 5: Verified template integrity check (verified track only)
    if query_id and query_id in query_library:
        expected_sql = query_library[query_id]['sql']
        try:
            def _cols(sql):
                # strip comments and trailing ';', then wrap (never append) so SQLite sees one statement
                body = sqlparse.format(sql, strip_comments=True).strip().rstrip(';').strip()
                cur.execute(f"SELECT * FROM ({body}) LIMIT 0")
                return [d[0] for d in cur.description]
            expected_cols = _cols(expected_sql)
            actual_cols = _cols(candidate_sql)
            if len(expected_cols) != len(actual_cols):
                result['failed_check'] = 'template_integrity'
                result['details'] = f'Expected {len(expected_cols)} columns, got {len(actual_cols)}'
                return result
        except sqlite3.Error as e:
            result['failed_check'] = 'template_integrity'
            result['details'] = f'Template integrity check failed: {str(e)}'
            return result

    result['passed'] = True
    result['details'] = 'All validation checks passed'
    return result


# =============================================================================
# Tool 4: Retry Generation
# =============================================================================
def retry_generation(user_question, failed_sql, error_message, schema_context):
    '''
    Regenerates SQL after a validation failure, feeding the error back to the LLM.

    Parameters:
    - user_question (str): The original user question.
    - failed_sql (str): The SQL that failed validation.
    - error_message (str): The specific failure reason.
    - schema_context (str): Database schema description.

    Returns:
    - str: Revised SQL as a string.
    '''

    retry_prompt = f"""
You are an expert in SQL and financial risk analysis. Your previous attempt to generate a SQL query failed validation. Your task is to revise the SQL query based on the original user question, the failed SQL, and the specific error message from the validation.

Here are the rules you must follow:
1. The query must be read-only; only use SELECT statements. Do not use any DDL or DML statements.
2. Only use table and column names that exist in the provided schema. Do not invent new ones.
3. Return only the SQL query as a raw string, without any additional text or markdown formatting.
4. Ensure the revised SQL query directly answers the user's question and addresses the identified error.
5. When dealing with dates, assume the latest available date for filtering, which is '2025-09-30' for both `reporting_date` in the `provisioning` table and `rating_date` in the `borrower_rating` table, unless the user specifies a different date.
6. For asset classification, 'NPA' refers to `asset_classification IN ('Substandard', 'Doubtful', 'Loss')`.
7. Convert monetary amounts (e.g., total_outstanding, sanctioned_amount, ecl_amount, ead_amount) to millions by dividing by 1000000.0 and rounding to two decimal places, unless otherwise specified by the user.
8. Pay close attention to aggregations and groupings based on the user's request.
9. If the user asks for a 'trend' or 'movement over time', ensure the query includes `reporting_date` or `rating_date` in the SELECT clause and groups by it, ordering chronologically.
10. Return exactly ONE statement. Do not put a semicolon anywhere (not even at the end), do not add SQL comments, and never write a second statement or any text after the query.

User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

Revised SQL Query:
"""

    revised_sql = llm.invoke(retry_prompt).content.strip()
    revised_sql = re.sub(r'^```sql\s*|\s*```$', '', revised_sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    revised_sql = re.sub(r'^```\s*|\s*```$', '', revised_sql, flags=re.MULTILINE).strip()
    return revised_sql


# =============================================================================
# Tool 5: Query Execution (deterministic, no LLM)
# =============================================================================
def execute_query(validated_sql, db_connection):
    '''
    Executes a gate-passed SQL query and returns the result as a DataFrame.

    Parameters:
    - validated_sql (str): SQL query that has passed all validation checks.
    - db_connection: Read-only SQLite connection object.

    Returns:
    - dict: Contains 'dataframe' (pandas DataFrame), 'reasonable' (bool),
            and 'warnings' (list of warning strings).
    '''

    result = {
        'dataframe': None,
        'reasonable': True,
        'warnings': []
    }

    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    # Reasonableness checks
    if df.empty:
        result['warnings'].append('Query returned an empty result')

    for col in df.select_dtypes(include='number').columns:
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    if len(result['warnings']) > 2:
        result['reasonable'] = False

    return result


# =============================================================================
# Tool 6: Response Generation
# =============================================================================
def generate_response(user_question, dataframe, route, query_id=None):
    '''
    Generates a focused natural language response from the query result.

    Parameters:
    - user_question (str): The original user question.
    - dataframe (pd.DataFrame): The full query result.
    - route (str): 'verified' or 'generated'.
    - query_id (str, optional): Template ID if from verified track.

    Returns:
    - str: Natural language response focused on what the user asked.
    '''

    response_prompt = f"""
You are an expert credit risk analyst. Your job is to draft a concise, professional, and business-ready narrative summary based on a user's question and the retrieved data.

Rules:
1. Answer the user's question directly, clearly highlighting the requested key metrics and exact numbers.
2. Do not show or discuss technical aspects, python, SQL code, or database schema names directly in the text unless asked.
3. Present data clearly (using bullet points or markdown tables where appropriate).

User Question:
{user_question}

Retrieved Data:
{dataframe.to_string()}

"""

    narrative = llm.invoke(response_prompt).content.strip()
    return narrative


# =============================================================================
# Pipeline orchestration
# =============================================================================
def run_pipeline(user_question, db_connection, query_library, schema_context, verbose=True, emit=None):
    '''
    Runs the complete query engine pipeline for a single user question.

    Parameters:
    - user_question (str): The natural language question.
    - db_connection: SQLite connection object.
    - query_library (dict): Verified query template library.
    - schema_context (str): Database schema description.
    - verbose (bool): If True, records/streams intermediate pipeline stages.
    - emit (callable, optional): Streamlit callback (e.g. st.status().write) that
      receives each trace line live. Trace lines are also stored in log['trace'].

    Returns:
    - dict: Complete pipeline output including narrative, SQL, data, and log.
    '''

    log = {
        'user_question': user_question,
        'route': None,
        'query_id': None,
        'match_reason': None,
        'candidate_sql': None,
        'gate_result': None,
        'retry_used': False,
        'escalated': False,
        'executed_sql': None,
        'row_count': None,
        'confidence': None,
        'narrative': None,
        # Audit-trail additions for the app
        'audit_id': str(uuid.uuid4()),
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'models': {'generation': GENERATION_MODEL, 'evaluator': EVALUATOR_MODEL},
        'initial_sql': None,
        'initial_gate_result': None,
        'execution_warnings': [],
        'result_reasonable': None,
        'duration_seconds': None,
        'trace': [],
    }
    started = time.time()

    def _print(msg):
        if verbose:
            log['trace'].append(msg)
            if emit is not None:
                emit(msg)

    # Step 1: Intent classification
    classification = classify_intent(user_question, query_library)
    log['route'] = classification.get('route', 'generated')
    log['query_id'] = classification.get('query_id')
    log['match_reason'] = classification.get('match_reason')

    _print(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
    _print(f"    Reason: {log['match_reason']}")

    # Step 2: Query construction
    if log['route'] == 'verified' and log['query_id'] in query_library:
        candidate_sql = query_library[log['query_id']]['sql']
    else:
        candidate_sql = generate_query(user_question, schema_context)
    log['candidate_sql'] = candidate_sql
    log['initial_sql'] = candidate_sql

    _print(f"[2] Query Construction: {'loaded from library' if log['route']=='verified' else 'generated fresh SQL'}")

    # Step 3: Validation gate
    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log['query_id'])
    log['gate_result'] = gate
    log['initial_gate_result'] = gate

    _print(f"[3] Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
    if not gate['passed']:
        _print(f"    Failed check: {gate.get('failed_check')}")
        _print(f"    Details: {gate.get('details')}")

    # Step 4: Retry once on generated track if validation fails
    if not gate['passed'] and log['route'] == 'generated':
        _print(f"    Retrying: {gate['details']}")
        candidate_sql = retry_generation(user_question, candidate_sql, gate['details'], schema_context)
        log['candidate_sql'] = candidate_sql
        log['retry_used'] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log['gate_result'] = gate

        _print(f"    Retry Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
        if not gate['passed']:
            _print(f"    Retry failed check: {gate.get('failed_check')}")
            _print(f"    Retry details: {gate.get('details')}")

    # Step 5: Escalate if still failing
    if not gate['passed']:
        log['escalated'] = True
        log['narrative'] = f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        log['confidence'] = 'ESCALATED'
        _print(f"[!] Escalated to human: {gate['details']}")
        log['duration_seconds'] = round(time.time() - started, 2)
        return {'log': log, 'dataframe': None, **log}

    # Step 6: Execute
    log['executed_sql'] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result['dataframe']
    log['row_count'] = len(df)
    log['execution_warnings'] = exec_result['warnings']
    log['result_reasonable'] = exec_result['reasonable']

    _print(f"[4] Execute: {len(df)} rows returned")
    if exec_result['warnings']:
        _print(f"    Warnings: {exec_result['warnings']}")

    # Step 7: Response generation
    narrative = generate_response(user_question, df, log['route'], log['query_id'])
    log['narrative'] = narrative

    # Confidence: carried directly from the validation gate's relevance check (0-1)
    log['confidence'] = gate.get('relevance_confidence')

    _print(f"[6] Response Generation: confidence={log['confidence']}")
    log['duration_seconds'] = round(time.time() - started, 2)

    return {'log': log, 'dataframe': df, **log}


# =============================================================================
# Audit trail helpers
# =============================================================================
def write_audit_record(log):
    """Append the pipeline log to a local JSONL audit file (best effort)."""
    try:
        with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(log, default=str) + "\n")
    except OSError:
        pass  # read-only file systems: the in-session audit trail is still kept


def record_result(result, source="Ask"):
    """Keep the result in the session audit trail and in the audit file."""
    result['log']['source'] = source
    st.session_state.setdefault("history", []).append(result)
    write_audit_record(result['log'])


# =============================================================================
# UI helpers
# =============================================================================
def format_sql(sql):
    if not sql:
        return ""
    return sqlparse.format(sql, reindent=True, keyword_case="upper")


def confidence_label(conf):
    if conf == 'ESCALATED':
        return "ESCALATED"
    try:
        c = float(conf)
    except (TypeError, ValueError):
        return "N/A"
    band = "High" if c >= 0.9 else ("Medium" if c >= 0.6 else "Low")
    return f"{c:.2f} ({band})"


def auto_chart(df, key):
    """Simple chart when the result has a label column and numeric measures."""
    if df is None or df.empty or len(df) > 50 or df.shape[1] < 2:
        return False
    numeric_cols = list(df.select_dtypes(include="number").columns)
    if not numeric_cols:
        return False
    date_cols = [c for c in df.columns if c in ("reporting_date", "rating_date")]
    if date_cols:
        plot_df = df.groupby(date_cols[0])[[c for c in numeric_cols if c not in date_cols]].sum()
        if plot_df.empty or plot_df.shape[1] == 0:
            return False
        st.line_chart(plot_df)
        return True
    label_cols = [c for c in df.columns if c not in numeric_cols]
    if not label_cols:
        return False
    label = label_cols[0]
    if df[label].duplicated().any():
        return False
    measure = st.selectbox(
        "Measure", numeric_cols, key=f"{key}_measure"
    ) if len(numeric_cols) > 1 else numeric_cols[0]
    st.bar_chart(df.set_index(label)[[measure]])
    return True


def render_result(result, key_prefix):
    """Displays the answer, SQL, raw data, confidence score and audit details."""
    log = result['log']
    df = result.get('dataframe')

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Route", (log['route'] or "-").capitalize())
    c2.metric("Query ID", log['query_id'] or "—")
    c3.metric("Confidence", confidence_label(log['confidence']))
    c4.metric("Rows", "—" if log['row_count'] is None else log['row_count'])
    c5.metric("Retry used", "Yes" if log['retry_used'] else "No")

    if log['match_reason']:
        st.caption(f"Routing reason: {log['match_reason']}")

    if log['escalated']:
        gate = log.get('gate_result') or {}
        st.error(log['narrative'])
        st.warning(
            f"**Failed check:** `{gate.get('failed_check')}`  \n"
            f"**Details:** {gate.get('details')}  \n"
            "This request has been routed to the Credit Risk Analytics team for manual review."
        )
        with st.expander("Last candidate SQL (not executed)", expanded=True):
            st.code(format_sql(log['candidate_sql']), language="sql")
        with st.expander("Validation gate & audit record"):
            st.json(log, expanded=False)
        return

    tabs = st.tabs(["📝 Answer", "📊 Data", "📈 Chart", "🧮 SQL", "✅ Validation & Audit"])

    with tabs[0]:
        st.markdown(log['narrative'] or "_No narrative generated._")
        for w in log.get('execution_warnings') or []:
            st.warning(f"Reasonableness check: {w}")

    with tabs[1]:
        if df is not None:
            st.dataframe(df, width="stretch", hide_index=True)
            st.download_button(
                "Download result (CSV)",
                df.to_csv(index=False).encode("utf-8"),
                file_name=f"result_{log['audit_id'][:8]}.csv",
                mime="text/csv",
                key=f"{key_prefix}_csv",
            )

    with tabs[2]:
        if not auto_chart(df, key_prefix):
            st.info("No automatic chart for this result shape. See the Data tab.")

    with tabs[3]:
        st.markdown("**Executed SQL**")
        st.code(format_sql(log['executed_sql']), language="sql")
        if log['retry_used'] and log.get('initial_sql') and log['initial_sql'] != log['executed_sql']:
            st.markdown("**First attempt (failed validation)**")
            st.code(format_sql(log['initial_sql']), language="sql")
            init_gate = log.get('initial_gate_result') or {}
            st.caption(f"Failed check: `{init_gate.get('failed_check')}` — {init_gate.get('details')}")

    with tabs[4]:
        gate = log.get('gate_result') or {}
        checks = [
            ("1. Read-only shape", "read_only_shape"),
            ("2. Schema conformance", None),
            ("3. Parse & plan (EXPLAIN)", "parse_plan_dry_run"),
            ("4. LLM relevance", "llm_relevance"),
            ("5. Template integrity", "template_integrity"),
        ]
        rows = []
        for name, code in checks:
            if code == "template_integrity" and log['route'] != 'verified':
                status = "N/A (generated track)"
            elif gate.get('passed'):
                status = "Passed"
            else:
                status = "Failed" if gate.get('failed_check') == code else "—"
            rows.append({"Check": name, "Status": status})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if gate.get('relevance_reason'):
            st.caption(f"Relevance reviewer: {gate['relevance_reason']}")
        if gate.get('unknown_identifiers'):
            st.caption(
                "Identifiers not found as table/column names (aliases, literals or functions): "
                + ", ".join(gate['unknown_identifiers'])
            )
        if log.get('trace'):
            st.markdown("**Pipeline trace**")
            st.code("\n".join(log['trace']), language="text")
        st.markdown("**Audit record**")
        st.json(log, expanded=False)
        st.download_button(
            "Download audit record (JSON)",
            json.dumps(log, indent=2, default=str).encode("utf-8"),
            file_name=f"audit_{log['audit_id'][:8]}.json",
            mime="application/json",
            key=f"{key_prefix}_audit",
        )


def load_ground_truth():
    path = _read_secret("TEST_QUERIES_PATH") or os.environ.get("TEST_QUERIES_PATH") or DEFAULT_TEST_CSV
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def evaluate(ground_truth, test_results):
    """Evaluation against ground truth (same logic as the notebook)."""
    evaluation_rows = []
    for i, (_, gt) in enumerate(ground_truth.iterrows()):
        tr = test_results[i]
        evaluation_rows.append({
            'Test Case': gt['Test Case'],
            'Expected Route': gt['Expected Route'],
            'Actual Route': tr['route'],
            'Route Match': tr['route'] == gt['Expected Route'],
            'Expected Query ID': gt['Expected Query ID'],
            'Actual Query ID': tr['query_id'],
            'Query ID Match': (
                pd.isna(gt['Expected Query ID']) and pd.isna(tr['query_id'])
            ) or tr['query_id'] == gt['Expected Query ID'],
            'Confidence': tr['confidence'],
            'Rows Returned': tr['row_count']
        })

    evaluation_df = pd.DataFrame(evaluation_rows)
    path_accuracy = evaluation_df['Route Match'].mean() * 100
    verified = evaluation_df['Expected Route'].str.strip().str.lower() == 'verified'
    query_accuracy = evaluation_df.loc[verified, 'Query ID Match'].mean() * 100
    average_confidence = pd.to_numeric(evaluation_df['Confidence'], errors="coerce").mean()
    return evaluation_df, path_accuracy, query_accuracy, average_confidence


# =============================================================================
# Session state
# =============================================================================
st.session_state.setdefault("history", [])
st.session_state.setdefault("question", "")
st.session_state.setdefault("test_results", None)


# =============================================================================
# Sidebar: configuration & status
# =============================================================================
with st.sidebar:
    st.header("⚙️ Configuration")

    db_path = resolve_db_path()
    db_ok = os.path.exists(db_path)
    if not db_ok:
        st.error(f"Database not found: `{db_path}`")
        uploaded = st.file_uploader("Upload credit_risk_portfolio.db", type=["db", "sqlite", "sqlite3"])
        if uploaded is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
            tmp.write(uploaded.getbuffer())
            tmp.close()
            st.session_state["uploaded_db_path"] = tmp.name
            st.rerun()
    else:
        st.success(f"Database: `{os.path.basename(db_path)}` (read-only)")

    if OPENAI_API_KEY:
        st.success("OpenAI credentials loaded")
    else:
        st.error("OPENAI_API_KEY not found (secrets, env or config.json)")
    if OPENAI_API_BASE:
        st.caption(f"API base: `{OPENAI_API_BASE}`")
    st.caption(f"Generation model: `{GENERATION_MODEL}`  \nEvaluator model: `{EVALUATOR_MODEL}`")
    st.caption(f"Verified query library: {len(verified_query_library)} templates")

    st.divider()
    st.subheader("💡 Sample questions")
    ground_truth = load_ground_truth()
    samples = (
        list(ground_truth['User Query']) if ground_truth is not None
        else [
            "Show me all overdue accounts",
            "What is the sector-wise outstanding and NPA exposure?",
            "Show the IFRS 9 stage-wise ECL summary for the latest quarter",
            "Which borrowers were downgraded in the latest rating cycle?",
            "Show me the average interest rate by sector",
        ]
    )
    for i, q in enumerate(samples):
        if st.button(q, key=f"sample_{i}", width="stretch"):
            st.session_state["question"] = q

    st.divider()
    if st.button("🗑️ Clear session history", width="stretch"):
        st.session_state["history"] = []
        st.session_state["test_results"] = None
        st.rerun()

conn = get_connection(db_path) if db_ok else None
ready = conn is not None and llm is not None


# =============================================================================
# Main layout
# =============================================================================
st.title("🏦 Credit Risk Query Engine")
st.caption(
    "Northbridge Bank · Commercial lending portfolio · Ask routine portfolio questions in plain English. "
    "Every answer shows the SQL used, the raw data, a confidence score and a full audit record. "
    "Read-only PoC: no database writes; complex or ambiguous requests are escalated to an analyst."
)

tab_ask, tab_lib, tab_tests, tab_data, tab_audit = st.tabs(
    ["💬 Ask a question", "📚 Verified query library", "🧪 Test cases & evaluation",
     "🗄️ Data & schema", "🧾 Audit trail"]
)

# ---------------------------------------------------------------------------
# Ask a question
# ---------------------------------------------------------------------------
with tab_ask:
    with st.form("ask_form"):
        question = st.text_area(
            "Your question",
            key="question",
            height=90,
            placeholder="e.g. How much of our book is in real estate, and how much of it is NPA?",
        )
        submitted = st.form_submit_button("Run query", type="primary", disabled=not ready)

    if not ready:
        st.info("Add the database and OpenAI credentials (see sidebar) to start asking questions.")

    if submitted and question.strip():
        with st.status("Running query engine pipeline…", expanded=True) as status:
            try:
                result = run_pipeline(
                    question.strip(), conn, verified_query_library, database_schema,
                    verbose=True, emit=status.write,
                )
                record_result(result, source="Ask")
                status.update(
                    label="Escalated to human analyst" if result['escalated'] else "Answer ready",
                    state="error" if result['escalated'] else "complete",
                    expanded=False,
                )
            except Exception as e:
                status.update(label="Pipeline error", state="error")
                st.exception(e)
    elif submitted:
        st.warning("Please enter a question.")

    asked = [r for r in st.session_state["history"] if r['log'].get('source') == "Ask"]
    if asked:
        latest = asked[-1]
        st.subheader(f"Q: {latest['log']['user_question']}")
        render_result(latest, key_prefix=f"latest_{latest['log']['audit_id']}")

        if len(asked) > 1:
            st.divider()
            st.subheader("Earlier questions this session")
            for r in reversed(asked[:-1]):
                with st.expander(f"{r['log']['timestamp_utc']} — {r['log']['user_question']}"):
                    render_result(r, key_prefix=f"hist_{r['log']['audit_id']}")

# ---------------------------------------------------------------------------
# Verified query library
# ---------------------------------------------------------------------------
with tab_lib:
    st.markdown(
        "Pre-approved, version-controlled SQL templates for recurring questions. Matched by intent, "
        "run without modification; the narrative then focuses on what the user actually asked."
    )
    st.dataframe(
        pd.DataFrame(
            [{"Query ID": k, "Description": v['description']} for k, v in verified_query_library.items()]
        ),
        hide_index=True, width="stretch",
    )
    for qid, entry in verified_query_library.items():
        with st.expander(f"{qid}: {entry['description']}"):
            st.code(entry['sql'], language="sql")
            if conn is not None and st.button(f"Preview {qid} result", key=f"preview_{qid}"):
                preview = execute_query(entry['sql'], conn)
                st.dataframe(preview['dataframe'], hide_index=True, width="stretch")
                for w in preview['warnings']:
                    st.warning(w)

# ---------------------------------------------------------------------------
# Test cases & evaluation
# ---------------------------------------------------------------------------
with tab_tests:
    if ground_truth is None:
        st.info(f"Add `{DEFAULT_TEST_CSV}` next to app.py to enable test-case evaluation.")
    else:
        st.dataframe(ground_truth, hide_index=True, width="stretch")
        if st.button("Run all test cases", type="primary", disabled=not ready):
            results = []
            progress = st.progress(0.0, text="Running test cases…")
            for i, q in enumerate(ground_truth['User Query']):
                tc = ground_truth['Test Case'].iloc[i]
                progress.progress(i / len(ground_truth), text=f"Running {tc}…")
                try:
                    r = run_pipeline(q, conn, verified_query_library, database_schema, verbose=True)
                except Exception as e:
                    st.error(f"{tc} failed with an error: {e}")
                    r = {'log': {'user_question': q, 'route': None, 'query_id': None,
                                 'confidence': None, 'row_count': None},
                         'dataframe': None, 'route': None, 'query_id': None,
                         'confidence': None, 'row_count': None, 'error': str(e)}
                else:
                    record_result(r, source=f"Test {tc}")
                results.append(r)
            progress.progress(1.0, text="Done")
            st.session_state["test_results"] = results

        test_results = st.session_state.get("test_results")
        if test_results and len(test_results) == len(ground_truth):
            for i, tr in enumerate(test_results):
                gt = ground_truth.iloc[i]
                with st.expander(f"{gt['Test Case']}: {gt['User Query']}"):
                    st.caption(f"Expected: route={gt['Expected Route']}, query={gt['Expected Query ID']} · "
                               f"Expected answer: {gt.get('Expected Answer', '')}")
                    if tr.get('error'):
                        st.error(tr['error'])
                    else:
                        render_result(tr, key_prefix=f"test_{i}")

            st.subheader("Evaluation against ground truth")
            evaluation_df, path_accuracy, query_accuracy, average_confidence = evaluate(ground_truth, test_results)
            m1, m2, m3 = st.columns(3)
            m1.metric("Selected Path Accuracy", f"{path_accuracy:.1f}%")
            m2.metric("Selected Query Accuracy", f"{query_accuracy:.1f}%")
            m3.metric("Average Confidence Score", f"{average_confidence:.2f}")
            st.dataframe(evaluation_df.astype({"Confidence": str}), hide_index=True, width="stretch")
            st.download_button(
                "Download evaluation (CSV)",
                evaluation_df.to_csv(index=False).encode("utf-8"),
                file_name="evaluation.csv", mime="text/csv",
            )

# ---------------------------------------------------------------------------
# Data & schema
# ---------------------------------------------------------------------------
with tab_data:
    if conn is None:
        st.info("Connect the database to preview tables.")
    else:
        for table in TABLES:
            st.markdown(f"**{table}** (first 5 rows)")
            try:
                st.dataframe(pd.read_sql_query(f"SELECT * FROM {table} LIMIT 5", conn),
                             hide_index=True, width="stretch")
            except Exception as e:
                st.error(f"Could not read {table}: {e}")
    with st.expander("Schema description provided to the LLM"):
        st.code(database_schema, language="text")

# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------
with tab_audit:
    history = st.session_state["history"]
    if not history:
        st.info("No queries run yet in this session.")
    else:
        audit_df = pd.DataFrame([{
            "Timestamp (UTC)": r['log']['timestamp_utc'],
            "Source": r['log'].get('source'),
            "Question": r['log']['user_question'],
            "Route": r['log']['route'],
            "Query ID": r['log']['query_id'],
            "Retry": r['log']['retry_used'],
            "Escalated": r['log']['escalated'],
            "Confidence": str(r['log']['confidence']),
            "Rows": r['log']['row_count'],
            "Duration (s)": r['log']['duration_seconds'],
            "Audit ID": r['log']['audit_id'],
        } for r in history])
        st.dataframe(audit_df, hide_index=True, width="stretch")
        st.download_button(
            "Download full audit trail (JSON)",
            json.dumps([r['log'] for r in history], indent=2, default=str).encode("utf-8"),
            file_name="audit_trail.json", mime="application/json",
        )
        st.caption(f"Each record is also appended to `{AUDIT_LOG_FILE}` on the server when the file system allows it.")

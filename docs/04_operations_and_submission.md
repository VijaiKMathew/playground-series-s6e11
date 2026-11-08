# Operations, Pre-Flight Verification & Submissions

## 1. Operational Protocols & Rules

To ensure stability, confidentiality, and competition rule compliance, all pipeline executions must adhere to strict verification standards.

### Key Rules:
1. **Never commit raw dataset files or predictions to Git tracking.**
2. **Never expose API tokens or private keys in source control.**
3. **Always run local pre-flight checks before executing any Kaggle submission.**

---

## 2. Pre-Flight Verification Suite

Located in `tools/checks/`, these automated verification scripts act as quality gates before model promotions and submissions.

### 2.1 Submission File Check (`tools/checks/check_submission.py`)
Verifies that generated prediction files meet Kaggle's exact row count and schema requirements:
```bash
.venv/bin/python tools/checks/check_submission.py --file submission.csv
```
**Verification Checks:**
- Target file exists and is non-empty.
- Exactly matching column names: `id` and `is_fraud`.
- Expected row count matches test size: **299,984 rows** (plus 1 header row).
- No NaN, null, or infinite values in probabilities.
- Probabilities lie strictly within $[0.0, 1.0]$.
- IDs match test IDs in exact monotonic order.

---

### 2.2 Champion Model Verification (`tools/checks/check_champion.py`)
Validates `CHAMPION.json` against current artifacts:
```bash
.venv/bin/python tools/checks/check_champion.py
```
**Verification Checks:**
- Ensures `CHAMPION.json` contains required keys: `label`, `metric`, `cv_score`, `public_score`, and file hashes.
- Calculates SHA-256 checksums of associated submission files and compares them against the recorded hash to prevent silent regressions.

---

### 2.3 Secret Scanner (`tools/checks/check_secrets.py`)
Audits repository files to prevent inadvertent leakage of credentials:
```bash
.venv/bin/python tools/checks/check_secrets.py
```
**Scans for:**
- Kaggle API tokens (`kaggle.json`, keys).
- Hugging Face, OpenAI, Anthropic, or Google API credentials.
- Cloud service keys or private certificates.

---

## 3. Kaggle MCP Protocol & Submission Workflow

Interactions with Kaggle are executed through the **Kaggle MCP Server** (`kaggle`):

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer / Agent
    participant Checks as Local Pre-flight Checks
    participant KMCP as Kaggle MCP Server
    participant GCS as Kaggle Blob Storage
    participant LB as Kaggle Leaderboard

    Dev->>Checks: check_submission.py & check_secrets.py
    Checks-->>Dev: All Passed (0 errors)
    Dev->>KMCP: start_competition_submission_upload(competition, filename, size)
    KMCP-->>Dev: Return create_url and blobFileToken
    Dev->>GCS: tools/kaggle/upload_blob.py (Stream payload to create_url)
    GCS-->>Dev: 200 OK (Upload Complete)
    Dev->>KMCP: submit_to_competition(blobFileToken, message)
    KMCP-->>Dev: Submission registered (submission_ref)
    Dev->>KMCP: search_competition_submissions()
    KMCP-->>LB: Query processing status & public score
    LB-->>Dev: Score: 0.94261 (Status: Complete)
```

---

## 4. Model Versioning & Champion Promotion Lifecycle

When an experimental model beats the incumbent champion:

1. **Record Experiment & CV**: Ensure 5-fold Stratified CV score exceeds the current champion CV in `CHAMPION.json`.
2. **Run All Checks**: Execute the check suite (`check_submission`, `check_secrets`).
3. **Submit to Kaggle**: Submit via MCP and retrieve public leaderboard score.
4. **Update `CHAMPION.json`**:
   - Update `label`, `cv_score`, `public_score`, `submission_ref`, and file SHA-256 hash.
5. **Log to Reports**:
   - Write a summary report in `reports/goals/` detailing model changes, feature importances, and validation deltas.

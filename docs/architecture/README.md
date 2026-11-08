# Competitive Machine Learning Architecture: System Blueprint

**Document Version:** 1.0.0  
**Target Competition:** Kaggle Playground Series Season 6 Episode 11 (`playground-series-s6e11`)  
**Core Metric:** ROC AUC  
**Target Variable:** `is_fraud` (Binary Classification / Probability Scoring)  
**System Status:** Production Champion Active (`sota_wide_lm_stack_v12`, CV: `0.95252`, Public LB: `0.95298`)  

---

## 1. Architectural Philosophy & Non-Functional Requirements

This architecture defines the engineering blueprint for production-grade competitive data science pipelines on Kaggle. It resolves the classic failure modes of competitive tabular ML: data leakage, validation-to-leaderboard divergence, fragile feature transformations, uncalibrated ensembles, and unverified submissions.

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                                ARCHITECTURAL PILLARS                                    │
├─────────────────────┬──────────────────────┬────────────────────┬───────────────────────┤
│ 1. Zero Leakage     │ 2. Metric-Aligned    │ 3. Multi-Paradigm  │ 4. Guarded Operations │
│ Strict nested CV    │ Rank-preserving      │ GBDTs + Neural +   │ Automated pre-flight  │
│ isolation; inner-   │ ensembling, scale-   │ EBMs + Target-First│ checks, cryptographic │
│ fold Bayesian TE.   │ invariant scoring.   │ Language Models.   │ champion ledger.      │
└─────────────────────┴──────────────────────┴────────────────────┴───────────────────────┘
```

### Key Engineering Constraints

| Specification | Target | Implementation Rule |
| :--- | :--- | :--- |
| **Leakage Tolerance** | Absolute Zero | Feature statistics (means, priors, target encodings, scalers) computed strictly inside training folds. |
| **Validation Trust** | $\Delta(\text{CV}, \text{LB}) \le 0.0015$ | 5-Fold Stratified K-Fold with fixed seed (`random_state=42`). Never submit without local OOF evaluation. |
| **Storage & I/O** | $<2.5\text{s}$ Full Load | Immutable Apache Parquet with Snappy compression; type-stable schema casting. |
| **Ensemble Diversity** | Min. 3 distinct paradigms | Tree-based boosting (LightGBM, XGBoost, CatBoost) + Linear/Additive GLMs + Digit tokenizers / LLMs. |
| **Submission Integrity** | 100% Deterministic | Pre-flight validation gate (`tools/checks/check_submission.py`) before every Kaggle upload. |

---

## 2. High-Level Design (HLD)

The High-Level Design organizes the solution into 6 decoupled stages: **Ingestion**, **Validation Engine**, **Feature Transformer**, **Multi-Paradigm Zoo**, **Meta-Ensembling**, and **Guarded Dispatch**.

### 2.1 System Context Diagram

```mermaid
flowchart TB
    subgraph KAGGLE_BOUNDARY["External: Kaggle Infrastructure"]
        RAW_SRC[("Kaggle Data API<br/>train.csv (699.9k)<br/>test.csv (300.0k)")]
        KAGGLE_LB["Public/Private Leaderboard<br/>ROC AUC Evaluation"]
        KAGGLE_BLOB["Kaggle Upload Endpoint<br/>Blob Storage"]
    end

    subgraph SYSTEM_CORE["Competitive ML Pipeline (Local System)"]
        subgraph INGESTION["1. Ingestion & Storage"]
            PARQUET_STORE[("Parquet Data Lake<br/>data/processed/train.parquet<br/>data/processed/test.parquet")]
            CONFIG["Competition Specs<br/>configs/competition.json"]
        end

        subgraph SPLIT_ENGINE["2. Validation Split Engine"]
            SKF["Stratified 5-Fold Splitter<br/>random_state=42<br/>Fixed Class Ratio: 1.67%"]
        end

        subgraph FEATURE_STORE["3. Feature Engineering Layer"]
            DOMAIN_FEAT["Domain Interactions<br/>Velocity, Balance, Geospatial"]
            DIGIT_KEYS["Exact Digit Decomposer<br/>Cents, Decimals, Leading Digits"]
            OOF_TE["Nested Bayesian Target Encoder<br/>Inner 5-Fold Smoothing (s=20.0)"]
        end

        subgraph MODEL_ZOO["4. Multi-Paradigm Model Zoo"]
            direction LR
            LGBM["LightGBM<br/>Residual Booster"]
            XGB["XGBoost<br/>Depth-wise DART"]
            CATB["CatBoost<br/>Ordered Categorical"]
            GLM["Newton-Cholesky<br/>Additive GLM"]
            LLM_TAB["GPT-2 Tabular<br/>Target-First LM"]
            EBM["Explainable Boosting<br/>(GAMs + Splines)"]
        end

        subgraph ENSEMBLE["5. Stacking & Meta-Optimizer"]
            OOF_MATRIX[("Out-Of-Fold Prediction Matrix<br/>N=699,960 x M Models")]
            RANK_NORM["Monotonic Rank Scaling<br/>r = rank(x) / N"]
            NELDER_MEAD["Meta-Weight Optimizer<br/>Nelder-Mead / Ridge Meta-Learner"]
        end

        subgraph DISPATCH["6. Guarded Operations & Champion Ledger"]
            CHAMP_JSON["Champion Registry<br/>CHAMPION.json (SHA256)"]
            PREFLIGHT["Quality Gates<br/>check_submission.py<br/>check_champion.py"]
            MCP_RUNNER["Kaggle MCP Runner<br/>upload_blob.py"]
        end
    end

    RAW_SRC --> INGESTION
    CONFIG --> SPLIT_ENGINE
    INGESTION --> SPLIT_ENGINE
    SPLIT_ENGINE --> FEATURE_STORE
    FEATURE_STORE --> MODEL_ZOO
    MODEL_ZOO --> ENSEMBLE
    ENSEMBLE --> DISPATCH
    DISPATCH -->|Streamed Blob| KAGGLE_BLOB
    KAGGLE_BLOB --> KAGGLE_LB
    KAGGLE_LB -.->|Score Feedback| CHAMP_JSON

    classDef external fill:#1e293b,stroke:#475569,stroke-width:2px,color:#94a3b8;
    classDef storage fill:#0f766e,stroke:#14b8a6,stroke-width:2px,color:#f0fdfa;
    classDef engine fill:#1d4ed8,stroke:#3b82f6,stroke-width:2px,color:#eff6ff;
    classDef model fill:#6b21a8,stroke:#a855f7,stroke-width:2px,color:#faf5ff;
    classDef gate fill:#b45309,stroke:#f59e0b,stroke-width:2px,color:#fffbeb;

    class RAW_SRC,KAGGLE_LB,KAGGLE_BLOB external;
    class PARQUET_STORE,OOF_MATRIX storage;
    class SKF,FEATURE_STORE engine;
    class LGBM,XGB,CATB,GLM,LLM_TAB,EBM model;
    class PREFLIGHT,CHAMP_JSON,MCP_RUNNER gate;
```

---

## 3. Low-Level Design (LLD)

The Low-Level Design details module boundaries, object interactions, class hierarchies, and execution contracts.

### 3.1 Class & Module Interface Diagram

```mermaid
classDiagram
    class RepoManager {
        +repo_root() Path
        +train_parquet_path() Path
        +test_parquet_path() Path
        +artifacts_path() Path
    }

    class ValidationScheme {
        +n_splits: int = 5
        +target_col: str = "is_fraud"
        +seed: int = 42
        +split(df: DataFrame) Generator~tuple[ndarray, ndarray]~
        +verify_stratification(df: DataFrame) bool
    }

    class FeaturePipeline {
        +CATEGORICAL_COLS: list[str]
        +BOOLEAN_COLS: list[str]
        +NUMERIC_COLS: list[str]
        +engineer_features(df: DataFrame) DataFrame
        +extract_digit_keys(df: DataFrame) DataFrame
        +compute_velocity_interactions(df: DataFrame) DataFrame
    }

    class TargetEncoderNested {
        +smoothing: float = 20.0
        +inner_folds: int = 5
        +fit_transform_oof(train_df: DataFrame, val_df: DataFrame, cols: list[str]) tuple
        +transform_test(test_df: DataFrame) DataFrame
    }

    class AdditiveGLM {
        +solver: str = "newton-cholesky"
        +C: float = 0.3
        +fit_margins(X: ndarray, y: ndarray) ndarray
        +predict_margins(X: ndarray) ndarray
    }

    class ResidualGBDT {
        +num_leaves: int = 4
        +learning_rate: float = 0.03
        +fit_on_residual(X: ndarray, y: ndarray, init_score: ndarray) lgb.Booster
        +predict_proba(X: ndarray, init_score: ndarray) ndarray
    }

    class StackerEngine {
        +oof_registry: dict[str, ndarray]
        +test_registry: dict[str, ndarray]
        +rank_transform(arr: ndarray) ndarray
        +optimize_weights_nelder_mead(y_true: ndarray) ndarray
        +blend(weights: list[float]) tuple[ndarray, ndarray]
    }

    class QualityGate {
        +validate_submission_file(path: Path) list[str]
        +validate_champion_ledger(path: Path) list[str]
        +validate_secrets() list[str]
    }

    ValidationScheme ..> RepoManager : reads paths
    FeaturePipeline --> TargetEncoderNested : supplies raw groups
    TargetEncoderNested --> AdditiveGLM : standardized logit input
    AdditiveGLM --> ResidualGBDT : provides init_score baseline
    ResidualGBDT ..> StackerEngine : emits OOF & test predictions
    StackerEngine --> QualityGate : triggers pre-flight check
```

### 3.2 Data Contracts & Schemas

#### 1. Ingestion Parquet Schema (`train.parquet`)
- `id`: `int64` (Unique record index, monotonic ascending, range `[0, 699959]`).
- `fold`: `int8` (Precomputed fold assignment $\in \{0, 1, 2, 3, 4\}$).
- `is_fraud`: `int8` (Ground truth target $\in \{0, 1\}$, base rate $\approx 0.0167$).
- `amount_usd`, `hours_since_last_txn`, `distance_from_home_km`: `float32`.
- Categoricals (`merchant_category`, `card_type`, etc.): `category` dtype.

#### 2. Champion Ledger Schema (`CHAMPION.json`)
```json
{
  "label": "sota_wide_lm_stack_v12",
  "source": "submission.csv",
  "metric": "ROC AUC",
  "cv_score": 0.95252,
  "public_score": 0.95298,
  "submission_ref": 58118275,
  "files": [
    {
      "name": "submission.csv",
      "bytes": 7880343,
      "sha256": "f449932b2a9bb8d69f0a3f3a8c227c633ec567e54dfc6f46b0824f00b671fcdf"
    }
  ],
  "description": "201-member Wide Multi-Paradigm Stack combining GPT-2 target-first language models, digit representations, EBMs, RealMLPs, and GBDTs"
}
```

---

## 4. Pipeline Architecture: End-to-End Execution Flow

The training and inference pipeline follows an 8-stage directed sequence. Execution must proceed monotonically; no stage may execute if previous validation predicates fail.

```mermaid
flowchart TD
    subgraph STAGE_1["Stage 1: Ingestion & Serialization"]
        A1["Download raw train.csv & test.csv<br/>(kaggle.download_competition_data_files)"] --> A2["Schema validation & Parquet conversion<br/>(make_folds.py)"]
    end

    subgraph STAGE_2["Stage 2: Deterministic Partitioning"]
        A2 --> B1["StratifiedKFold(n_splits=5, shuffle=True, seed=42)"]
        B1 --> B2["Write static fold column into train.parquet<br/>Verify 0% class drift across folds"]
    end

    subgraph STAGE_3["Stage 3: Feature Engineering & Extraction"]
        B2 --> C1["Domain Feature Engine (features.py)<br/>Ratios, velocity, geographical travel feasibility"]
        C1 --> C2["Digit Tokenizer & Interaction Screener<br/>Cents, dec length, G-test joint pairs"]
        C2 --> C3["Nested Target Encoding (Bayesian Prior, s=20.0)<br/>Inner 5-fold isolation for train, full train for val"]
    end

    subgraph STAGE_4["Stage 4: Stage-1 Model Zoo (Parallel Folds)"]
        C3 --> D1["Additive GLM Risk Engine<br/>Newton-Cholesky Solver on Logit TEs"]
        D1 --> D2["Residual Shallow LightGBM<br/>init_score = GLM margin, num_leaves=4"]
        C3 --> D3["Deep Neural & Tabular Language Models<br/>GPT-2 Target-First + RealMLP"]
        C3 --> D4["Gradient Boosted Ensembles<br/>CatBoost + XGBoost Depth-wise"]
    end

    subgraph STAGE_5["Stage 5: Out-Of-Fold Collection & Stacking"]
        D2 --> E1["Assemble OOF Predictions Matrix (699,960 x M)"]
        D3 --> E1
        D4 --> E1
        E1 --> E2["Compute Fold-Averaged Test Predictions"]
    end

    subgraph STAGE_6["Stage 6: Metric-Aligned Rank Ensembling"]
        E2 --> F1["Rank Transformation: r_i = rank(x_i) / N"]
        F1 --> F2["Weighted Blending: 0.7 * r_wlm + 0.3 * r_part9"]
        F2 --> F3["Calculate Final Blended CV ROC AUC<br/>(Threshold: Must beat 0.95252)"]
    end

    subgraph STAGE_7["Stage 7: Pre-Flight Gatekeeper"]
        F3 --> G1["tools/checks/check_submission.py<br/>Shape: (299984, 2) | Nulls: 0 | Bounds: [0, 1]"]
        G1 --> G2["tools/checks/check_champion.py<br/>Monotonic CV verification vs CHAMPION.json"]
        G2 --> G3["tools/checks/check_secrets.py<br/>Zero leaked tokens or credentials"]
    end

    subgraph STAGE_8["Stage 8: Kaggle MCP Dispatch"]
        G3 --> H1["kaggle.start_competition_submission_upload<br/>Fetch signed blob URL"]
        H1 --> H2["tools/kaggle/upload_blob.py<br/>Stream submission payload"]
        H2 --> H3["kaggle.submit_to_competition<br/>Finalize submission ref"]
        H3 --> H4["Query leaderboard feedback & update CHAMPION.json"]
    end

    style STAGE_1 fill:#0f172a,stroke:#38bdf8,stroke-width:1px,color:#f8fafc
    style STAGE_2 fill:#0f172a,stroke:#818cf8,stroke-width:1px,color:#f8fafc
    style STAGE_3 fill:#0f172a,stroke:#a855f7,stroke-width:1px,color:#f8fafc
    style STAGE_4 fill:#0f172a,stroke:#ec4899,stroke-width:1px,color:#f8fafc
    style STAGE_5 fill:#0f172a,stroke:#f59e0b,stroke-width:1px,color:#f8fafc
    style STAGE_6 fill:#0f172a,stroke:#10b981,stroke-width:1px,color:#f8fafc
    style STAGE_7 fill:#0f172a,stroke:#ef4444,stroke-width:1px,color:#f8fafc
    style STAGE_8 fill:#0f172a,stroke:#06b6d4,stroke-width:1px,color:#f8fafc
```

---

## 5. Data Flow & Leakage Prevention Architecture

In competitive tabular ML, target leakage during cross-validation is the #1 cause of catastrophic public-to-private leaderboard shakeups.

### 5.1 Strict Nested Fold Boundary Protocol

```mermaid
sequenceDiagram
    autonumber
    participant D as Data Lake (Parquet)
    participant CV as StratifiedKFold Engine
    participant TF as Train Fold (80%)
    participant VF as Val Fold (20%)
    participant TE as Target Encoder
    participant M as Model Estimator
    participant OOF as OOF Ledger

    D->>CV: Load train.parquet (699,960 rows)
    Note over CV: Iterating Fold k in {0..4}
    CV->>TF: Extract 559,968 Training Rows
    CV->>VF: Extract 139,992 Validation Rows

    rect rgb(20, 30, 45)
        Note over TF,TE: Nested Cross-Validation for Target Encoding
        TF->>TE: Inner 5-Fold Split on Train Fold
        TE-->>TF: Compute smoothed priors: (sum_y + 20*prior) / (count + 20)
        TE->>VF: Project frozen Train Priors onto Val Fold
    end

    rect rgb(30, 20, 45)
        Note over TF,M: Estimator Training
        TF->>M: Fit GLM Margins & Residual Trees on Train Fold Only
        M->>VF: Score Validation Fold (Generate OOF Predictions)
        VF->>OOF: Store OOF Vector for Fold k
    end

    Note over OOF: Concatenate all 5 Folds -> Full OOF Vector (ROC AUC = 0.95252)
```

> [!CAUTION]
> **Cardinal Anti-Pattern:** Computing target encodings, frequency value counts, standard scalers, or quantile normalizations across the entire dataset *before* splitting leads to artificial variance reduction. Validation scores will inflate by $+0.005$ to $+0.015$, followed by complete collapse on the test leaderboard.

---

## 6. Multi-Paradigm Ensemble & Stacking Architecture

Top-percentile competitive fraud modeling requires ensembling models whose inductive biases are mathematically orthogonal.

### 6.1 Multi-Level Stacking Hierarchy

```mermaid
flowchart TD
    subgraph L0["Level-0: Multi-Paradigm Base Model Zoo"]
        direction LR
        M1["LightGBM Residual<br/>Shallow Trees (depth 4)"]
        M2["XGBoost DART<br/>Colsample 0.5, eta 0.02"]
        M3["CatBoost Classifier<br/>Ordered Categoricals"]
        M4["Additive GLM<br/>Newton-Cholesky Logits"]
        M5["RealMLP Tabular<br/>Residual MLP + LayerNorm"]
        M6["GPT-2 Language Model<br/>Target-First Tokenizer"]
        M7["Explainable Boosting<br/>EBM Spline Pairs"]
    end

    subgraph L1["Level-1: Out-Of-Fold Normalization & Calibration"]
        direction LR
        OOF1[OOF Matrix<br/>699,960 x 7]
        RANK1["Rank Transform Engine<br/>r_i = rank(p_i) / N"]
        CAL1["Isotonic Calibration<br/>Logit Margins"]
    end

    subgraph L2["Level-2: Blending & Meta-Optimizer"]
        direction LR
        NM["Nelder-Mead Simplex<br/>ROC AUC Maximizer"]
        RIDGE["L2-Regularized Meta-Learner<br/>(RidgeClassifier)"]
    end

    subgraph FINAL["Final Level-3 Ensembling"]
        SOTA_V12["Part 12 Ensemble Formula:<br/>0.70 * rank(Wide_LM_Stack) + 0.30 * rank(Part9_Ensemble)"]
        TEST_PRED["Calibrated Test Fraud Probability<br/>299,984 rows"]
    end

    M1 & M2 & M3 & M4 & M5 & M6 & M7 --> OOF1
    OOF1 --> RANK1 --> CAL1
    CAL1 --> NM & RIDGE
    NM & RIDGE --> SOTA_V12
    SOTA_V12 --> TEST_PRED

    classDef l0 fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#e0e7ff;
    classDef l1 fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#ecfdf5;
    classDef l2 fill:#701a75,stroke:#d946ef,stroke-width:2px,color:#fdf4ff;
    classDef out fill:#451a03,stroke:#f59e0b,stroke-width:2px,color:#fffbeb;

    class M1,M2,M3,M4,M5,M6,M7 l0;
    class OOF1,RANK1,CAL1 l1;
    class NM,RIDGE l2;
    class SOTA_V12,TEST_PRED out;
```

### 6.2 Rank Averaging vs. Probability Averaging

For ranking metrics like ROC AUC, simple arithmetic probability averaging is suboptimal when models have divergent calibration curves:

$$\text{Arithmetic Mean: } \bar{P} = \frac{1}{M}\sum_{m=1}^{M} P_m \quad \implies \text{Sensitive to overconfident model margins}$$

$$\text{Rank Average: } R = \sum_{m=1}^{M} w_m \frac{\text{rank}(P_m)}{N} \quad \implies \text{Invariant to monotonic margin scales}$$

Rank normalization maps every model's predictions to a uniform distribution $U(0, 1)$, ensuring that no individual overconfident tree dominates the ensemble boundary.

---

## 7. Operations, CI/CD Quality Gates & MCP Submission Engine

Every model generated in this repository must clear automated gates before code merges or Kaggle submissions occur.

### 7.1 Verification State Machine

```mermaid
stateDiagram-v2
    [*] --> GeneratedSubmission: make_sota_submission.py
    GeneratedSubmission --> CheckFormat: check_submission.py

    state CheckFormat {
        [*] --> ValidateFileExists
        ValidateFileExists --> CheckRowColumnShape
        CheckRowColumnShape --> CheckNullValues
        CheckNullValues --> CheckProbabilityBounds
        CheckProbabilityBounds --> CheckIdMonotonicity
        CheckIdMonotonicity --> [*]
    }

    CheckFormat --> SubmissionRejected: Failed Format Assertion
    CheckFormat --> CheckChampion: Format Validation OK

    state CheckChampion {
        [*] --> ReadChampionJson
        ReadChampionJson --> CompareCvScore
        CompareCvScore --> CheckHashIntegrity
        CheckHashIntegrity --> [*]
    }

    CheckChampion --> SubmissionBlocked: CV <= Current Champion
    CheckChampion --> CheckSecrets: CV > Current Champion (0.95252)

    state CheckSecrets {
        [*] --> ScanStagedCode
        ScanStagedCode --> VerifyZeroTokens
        VerifyZeroTokens --> [*]
    }

    CheckSecrets --> SubmissionHalted: Secrets / Hardcoded Keys Detected
    CheckSecrets --> KaggleDispatch: All Gates Passed

    state KaggleDispatch {
        [*] --> RequestBlobUrl: kaggle.start_competition_submission_upload
        RequestBlobUrl --> StreamPayload: upload_blob.py
        StreamPayload --> FinalizeSubmission: kaggle.submit_to_competition
        FinalizeSubmission --> UpdateChampionRegistry: Write new CHAMPION.json
        UpdateChampionRegistry --> [*]
    }

    KaggleDispatch --> [*]
    SubmissionRejected --> [*]
    SubmissionBlocked --> [*]
    SubmissionHalted --> [*]
```

### 7.2 Gate Verification Checklist

| Gate | Tool Script | Verification Condition |
| :--- | :--- | :--- |
| **G1: Shape & Format** | `tools/checks/check_submission.py` | Exactly 299,984 rows + 1 header; columns `id,is_fraud`; zero NaNs; all probabilities $\in [0, 1]$. |
| **G2: Monotonic Improvement** | `tools/checks/check_champion.py` | Verified Out-of-fold CV score must strictly exceed existing champion in `CHAMPION.json`. |
| **G3: Secret Cleanliness** | `tools/checks/check_secrets.py` | Git tree and staged diffs must contain zero Kaggle tokens, private keys, or passwords. |

---

## 8. Repository Topology & Artifact Map

```
playground-series-s6e11/
├── configs/
│   ├── competition.json               # Canonical specs, deadlines, metric rules, LB cutoffs
│   └── harness2_gemini.env            # Environment configuration for autonomous loop
├── data/
│   ├── competition/                   # READ-ONLY raw Kaggle inputs (train.csv, test.csv)
│   ├── processed/                     # Snappy-compressed Parquets with static fold column
│   └── fraud_artifacts/               # Cached intermediate representations (wide_lm_stack, part9)
├── docs/
│   ├── README.md                      # Documentation root index
│   ├── 01_project_overview.md         # Problem framing, leaderboard state, metric math
│   ├── 02_data_dictionary.md          # 18-variable schema, types, skewness, missingness
│   ├── 03_pipeline_and_modeling.md    # Preprocessing, feature engineering, LGBM baseline
│   ├── 04_operations_and_submission.md# Quality gates, Kaggle MCP upload protocol
│   └── architecture/                  # ARCHITECTURE SUBSYSTEM
│       ├── README.md                  # This high-density technical blueprint
│       └── index.html                 # Interactive, extensible architecture dashboard
├── src/
│   ├── qaggle/                        # Core competitive library
│   │   ├── repo.py                    # Root resolution & deterministic file pathing
│   │   ├── cv.py                      # Stratified 5-Fold split validation engine
│   │   ├── metric.py                  # ROC AUC exact calculation utilities
│   │   ├── package.py                 # Submission sanity check predicates
│   │   ├── champion.py                # CHAMPION.json ledger parser & updater
│   │   └── keys.py                    # Sandboxed Kaggle authentication keys
│   ├── features.py                    # Domain ratios, risk counts, velocity, spatial
│   ├── features_ladder.py             # Feature ablation & ladder analysis
│   ├── make_folds.py                  # Parquet conversion & stratified partitioning
│   ├── train_fast_baseline.py         # 5-Fold LightGBM baseline runner
│   ├── train_sota_pipeline.py         # Additive GLM + Residual LightGBM pipeline
│   ├── autoresearch_stacker.py        # Meta-learner & automated rank blender
│   └── make_sota_submission.py       # Production SOTA submission generator
├── tools/
│   ├── checks/
│   │   ├── check_submission.py        # Gate 1: Submission validation
│   │   ├── check_champion.py          # Gate 2: Champion advancement gate
│   │   └── check_secrets.py           # Gate 3: Credential leak audit
│   └── kaggle/
│       └── upload_blob.py             # Authenticated Kaggle blob upload streamer
├── CHAMPION.json                      # Cryptographically bound current top model ledger
├── submission.csv                     # Active submission ready for dispatch
└── pyproject.toml                     # Python dependencies & tooling config
```

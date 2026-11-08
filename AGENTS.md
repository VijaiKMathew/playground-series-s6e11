# Agent rules for this repository

**Created:** 2026-11-08  
**Competition:** Playground Series Season 6 Episode 11 - Predicting Credit Card Fraud  
**Version:** 1.0  

Binding rules for this competition repository. Facts that can go stale live in `configs/competition.json`.

## Competition

| item | value |
|---|---|
| slug | `playground-series-s6e11` |
| title | Predicting Credit Card Fraud |
| metric | ROC AUC (higher is better) |
| target | `is_fraud` (binary / probability) |
| id column | `id` |
| rows | 699,960 train / 299,984 test |
| deadline | 2026-11-30 23:59 UTC |
| submissions | 10 per day, team size 3 |
| license | CC BY 4.0 |

## Global Kaggle MCP Protocol

All interactions with Kaggle **MUST** use the **Kaggle MCP server** (`kaggle`) at the agent level:

1. **Competition & Rules**:
   - `kaggle.get_competition`: Inspect competition metadata, deadlines, metrics.
   - `kaggle.list_competition_topics`: Search discussion forums for insights, leakage warnings, and discussions.

2. **Data & Datasets**:
   - `kaggle.list_competition_data_files`: List competition data files and sizes.
   - `kaggle.download_competition_data_files`: Fetch signed download URLs for archives.
   - `kaggle.download_competition_data_file`: Download individual competition files.

3. **Leaderboard Tracking**:
   - `kaggle.get_competition_leaderboard`: Query live public leaderboard, leading scores, and cutoff points.
   - `kaggle.download_competition_leaderboard`: Download full leaderboard snapshot.

4. **Guarded Submissions**:
   - First validate file format locally: `tools/checks/check_submission.py --file <path>`.
   - Call `kaggle.start_competition_submission_upload` with file name and size.
   - Stream upload payload to returned `create_url` via `tools/kaggle/upload_blob.py`.
   - Finalize submission via `kaggle.submit_to_competition` with `blobFileTokens` and description.
   - Confirm upload and score via `kaggle.search_competition_submissions`.

Do not rely on an external `kaggle` CLI binary or local `~/.kaggle/kaggle.json` credentials when MCP tools are available.

## Local Commands

- Lint and format: `.venv/bin/ruff check .`
- Check submission: `.venv/bin/python tools/checks/check_submission.py --file <path>`
- Check champion: `.venv/bin/python tools/checks/check_champion.py`
- Check secrets: `.venv/bin/python tools/checks/check_secrets.py`

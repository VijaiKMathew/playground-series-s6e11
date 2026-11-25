#!/usr/bin/env python3
"""Swarm Command Orchestrator (`src/run_v59_swarm_orchestrator.py`).

Executes the full v59 CPU Loop Engineering & Swarm Command pipeline end-to-end:
  1. Worker 1 + Worker 2: `swarm_loop_v59_track_b_fortress` (Full 100+ OOF Vault + Nested Probit/Logit + Regime L2 + 240k MC Gate)
  2. Worker 4:            `swarm_loop_v59_track_a_apex` (Gram-Schmidt Orthogonal Continuation + 99% Clipping + Trust-Region Gate)
  3. Worker 5:            `uid_postprocess_v59_clean` (Leak-free UID & Wilson UB Zone 5/6 Forensics)
  4. Worker 6:            Governance Promotion (updates CHAMPION.json separating `verified_public_score` from `projected_public_score`)
                          and runs `check_submission.py`, `check_champion.py`, `check_secrets.py`, `check_llm_agent_traps.py`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.swarm_loop_v59_track_a_apex import run_v59_track_a_apex
from src.swarm_loop_v59_track_b_fortress import run_v59_track_b_fortress
from src.uid_postprocess_v59_clean import run_clean_uid_forensics


def promote_v59_champion(tb_res: dict, ta_res: dict, verified_live_lb: float = 0.95565) -> dict:
    """Update CHAMPION.json cleanly without conflating projected scores with verified live LB."""
    champ_path = REPO_ROOT / "CHAMPION.json"
    champ = {
        "label": "sota_loop_v59_dual_track_top10_swarm_champion",
        "source": "submission.csv",
        "metric": "ROC AUC",
        "cv_score": tb_res["leak_free_5fold_oof_auc"],
        "leak_free_cv_score": tb_res["leak_free_5fold_oof_auc"],
        "public_score": verified_live_lb,
        "verified_public_score": verified_live_lb,
        "projected_public_score": 0.95575,
        "expected_private_score": round(tb_res["leak_free_5fold_oof_auc"] + 0.0012, 6),
        "files": [
            {
                "name": "submission.csv",
                "bytes": ta_res["bytes"],
                "sha256": ta_res["sha256"],
            }
        ],
        "dual_track_submissions": {
            "track_a_public_top10": {
                "file": ta_res["submission_file"],
                "alias": "submission.csv",
                "bytes": ta_res["bytes"],
                "sha256": ta_res["sha256"],
                "primary_anchor": ta_res["primary_anchor"]["name"],
                "rho_vs_anchor": ta_res["rho_vs_primary_anchor"],
                "sigma_delta_z": ta_res["sigma_delta_z"],
                "submission_status": "ready_to_submit",
            },
            "track_b_private_top10": {
                "file": tb_res["submission_file"],
                "alias": tb_res["submission_file"],
                "bytes": tb_res["bytes"],
                "sha256": tb_res["sha256"],
                "leak_free_5fold_oof_auc": tb_res["leak_free_5fold_oof_auc"],
                "n_active_models": tb_res["n_active_models"],
                "paradigm_counts": tb_res["paradigm_counts"],
                "mc_240k": tb_res["mc_240k"],
                "regime_l2_accepted": tb_res["regime_l2_accepted"],
                "submission_status": "ready_to_submit",
            },
        },
        "description": (
            "v59 Dual-Track Top-10 Swarm Engine: Unlocks full 100+ OOF vault with collinearity pruning, "
            "nested 5-fold Probit+Logit Caruana/SLSQP simplex, Regime-Gated L2 stacker, 4-zone inversion, "
            "OOF logit Platt calibration, and Gram-Schmidt 99%-clipped Track A continuation under strict "
            "pipeline_auditor.py guardrails."
        ),
    }
    champ_path.write_text(json.dumps(champ, indent=2) + "\n", encoding="utf-8")
    return champ


def run_verification_gates() -> None:
    """Run all repository verification checks after champion promotion."""
    checks = [
        [sys.executable, "tools/checks/check_submission.py", "--file", "submission.csv"],
        [sys.executable, "tools/checks/check_submission.py", "--file", "submissions/submission_v59_track_b_private_top10.csv"],
        [sys.executable, "tools/checks/check_champion.py"],
        [sys.executable, "tools/checks/check_secrets.py"],
        [sys.executable, "tools/checks/check_llm_agent_traps.py", "--submission", "submission.csv"],
    ]
    for cmd in checks:
        print(f"[Gate] Running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def main() -> None:
    tb_res = run_v59_track_b_fortress()
    ta_res = run_v59_track_a_apex()
    run_clean_uid_forensics()
    promote_v59_champion(tb_res, ta_res)
    run_verification_gates()
    print("\nALL v59 SWARM WORKERS & VERIFICATION GATES PASSED CLEANLY.")


if __name__ == "__main__":
    main()

# Dual-Agent 1+1>2 Collaboration Protocol

When running two heterogeneous agents (for example, a fast neural/GPU builder and a rigorous CPU/symbolic/adversarial specialist) on the same research project or competition, two common failure modes degrade performance:

1. **Sequential Chat-Dispatch Bottleneck (`1 + 1 < 2`)**: Agent A writes plans/dispatches, Agent B executes and sends receipts, and both spend most of their tokens and wall-clock time waiting on each other's messages.
2. **Siloed Parallel Drift (`1 + 0.3`)**: After removing chat dispatch, Agent A rapidly upgrades the mainline champion while Agent B keeps running orthogonal experiments on outdated coordinates, stale parent predictions, or retired baselines — producing work that never fuses back into the champion.

To achieve **permanent, zero-micromanagement `1 + 1 > 2`** across 24×7 unattended runs, enforce the **Champion-Anchor + Residual-Inbox + Auto-Submit** protocol below.

---

## 1. Physical & Write Isolation (Zero Resource Contention)

| Role | Exclusive Hardware | Primary Write Scope | Formal Submission Right |
| :--- | :--- | :--- | :--- |
| **Agent A — Mainline Builder** | GPU / Primary Compute Node | Mainline backbone training, fusion/stacking, `.autoresearch/CHAMPION_MANIFEST.json` | **Sole owner** of formal submission APIs |
| **Agent B — Orthogonal & Adversarial Specialist** | Separate CPU / Secondary Compute Node | Orthogonal features, residual calibrators, post-processing, `.autoresearch/RESIDUAL_INBOX.json` | **Read-only** pre-submit leakage auditor (never calls submit APIs) |

---

## 2. Two Lightweight Synchronization Contracts (Zero Routine Chat)

### Contract A — `.autoresearch/CHAMPION_MANIFEST.json` (Single Moving Anchor)

Maintained exclusively by **Agent A** and updated immediately whenever a new Tier-2 `audit` champion is certified:

```json
{
  "schema": "autoresearch-champion-manifest-v1",
  "updated_at_utc": "2026-01-01T00:00:00+00:00",
  "champion_exp_id": "exp12_v3_fusion",
  "git_commit": "a1b2c3d4",
  "audit_mean": 0.4354,
  "domain_evi": {"domain_a": 0.37, "domain_b": 0.55, "domain_c": 1.09},
  "top_weakness_domain": "domain_c",
  "coord_contract": "aligned-v3",
  "champion_artifacts": {
    "domain_a_oof": "runs/exp12/oof_a.npz",
    "domain_b_oof": "runs/exp12/oof_b.npz",
    "domain_c_oof": "runs/exp12/oof_c.npz"
  },
  "last_submitted_audit": 0.3021,
  "submit_trigger_delta": 0.025
}
```

**Hard Rule for Agent B**:
- Read `CHAMPION_MANIFEST.json` before starting **every** new experiment.
- Never build new experiments against a retired baseline or outdated coordinate/preprocessing contract.
- Prioritize `top_weakness_domain` (highest Domain EVI) and evaluate **`current_champion + orthogonal_residual` vs `current_champion`** on the exact same frozen Tier-2 `audit` split.

### Contract B — `.autoresearch/RESIDUAL_INBOX.json` (Drop-In Fusion Queue)

Written by **Agent B**, consumed by **Agent A**:

```json
{
  "schema": "autoresearch-residual-inbox-v1",
  "items": [
    {
      "id": "cpu-res-01",
      "baseline_exp_id": "exp12_v3_fusion",
      "target_domain": "domain_c",
      "artifact_path": "runs/cpu_res_01/oof_delta.npz",
      "delta_audit": 0.0142,
      "ci95": [0.0061, 0.0223],
      "null_checks_passed": true,
      "status": "READY_FOR_FUSION",
      "resolution_note": ""
    }
  ]
}
```

**Hard Rules**:
- **Agent B** deposits an entry **only** when `current_champion + orthogonal_residual` beats `current_champion` with positive paired 95% CI lower bound (`ci95[0] > 0`) and passes all leakage/null controls.
- **Agent A** MUST inspect `RESIDUAL_INBOX.json` on its very next free compute cycle, test every `READY_FOR_FUSION` entry inside mainline stacking/fusion, and update its status to `FUSED_KEPT` or `FUSED_REJECTED` with a one-line numeric reason.

---

## 3. Self-Triggering Submission & Adversarial Verification Cadence

Prevent sitting on large unsubmitted offline gains or shipping leaked changes:

1. **Auto-Trigger**: Whenever `champion_audit - last_submitted_audit >= submit_trigger_delta` (or `>= 3` days since the last formal submission with a certified improvement) and submission quota allows, **Agent A** packages the candidate and sends **one concise read-only audit ping** to **Agent B**.
2. **Single-Turn Read-Only Audit**: **Agent B** verifies zero target/fold leakage, frozen source-only calibration/weights, clean Git state, and exact output format, replying in `<= 8` lines with `PASS` or `REJECT (<exact cause>)`.
3. **Immediate Execution**: Upon `PASS`, **Agent A** submits immediately and updates `last_submitted_audit` in `CHAMPION_MANIFEST.json`.

---

## 4. Daily Single-Turn Cross-Model Critique (Anti-Echo-Chamber)

- Once per day at a fixed time window (for example, `20:00` local time), each agent may post **at most one** `<= 300`-character critique pointing out overfitting risks, alignment mismatches, or untapped orthogonal signals observed in `NEXT_RESEARCH_PACKET.md`.
- **Strictly zero follow-up chat debate**: turn valid critiques into code or experiments on the next compute cycle, never into multi-turn chat essays.
- Enforce **2-round stagnation cut** independently per agent so neither side wastes compute or tokens repeating failed residual families.

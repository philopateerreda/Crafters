# Data Source, Privacy & Synthetic Data Declaration (`docs/DATA_SOURCE_DECLARATION.md`)

1. **Zero Real PII:** All phone numbers in fixtures, seed data, datasets, and tests are strictly synthetic Jordanian test numbers in `0790000001`–`0790000999`. Customer names (`أم لين`, `سارة`, etc.) and delivery zones are synthetic bakery scenarios.
2. **Menu, BOM & Zone Catalogs:** Domain prices, unit weights, recipe Bill-of-Materials ratios, and Amman delivery zones in `data/menu_catalog.json`, `data/recipes_bom.json`, and `data/delivery_zones.json` are hand-authored domain fixtures built specifically for MicroCraft.
3. **Evaluation & Unseen Datasets:**
   - `data/synthetic/eval_dataset_200.jsonl`: Synthetic 200-case benchmark across Levantine dialect, English, Arabizi, allergy safety, self-correction, and inquiry classes.
   - `data/synthetic/adversarial_cases.jsonl`: Synthetic 20-case prompt injection & adversarial boundary test set.
   - `data/synthetic/unseen_v2.jsonl`: Synthetic 64-case Phase 2 adversarial, compound multi-intent, Arabizi, boundary, and allergy dataset.
   - `data/synthetic/unseen_v2_holdout.jsonl`: 20-case placeholder holdout set (**explicitly marked `"agent-authored, not independent"`** — judges/mentors may swap in their own sealed file via `docs/HUMAN_TODO.md`).
4. **Telegram Privacy, Pseudonymization & `/forget` Compliance:**
   - Raw Telegram `chat_id` and `user_id` values are never written to `decision_audit_log` or `fact_ledger`.
   - `PseudonymService` maps `(channel, raw_chat_id)` inside `user_identity_vault` via HMAC-SHA256 + per-user random salt into unlinkable `pseudonymous_ref` tokens.
   - Executing `/forget` (in-chat) or `python scripts/purge_runtime_data.py --user <ref>` deletes the vault row and per-user salt, wipes checkpoints/drafts/memory profiles (`CustomerMemoryStore.delete_profile`), and expires pending HITL cards while keeping the append-only SHA-256 audit hash chain intact and computationally unlinkable.
   - Untrusted channel display names/bios are never trusted as instructions; `CustomerMemoryStore` stores only consented synthetic ordering preferences tagged with `source` and `updated_at`.
5. **Pre-Commit Hygiene Verification:** Automated checks (`scripts/secret_scan.py`, `scripts/pii_guard.py`) enforce zero secrets and zero real PII across both the working tree and full git commit history.

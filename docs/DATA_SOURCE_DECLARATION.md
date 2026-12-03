# Data Source & Zero-PII Declaration — MicroCraft ("من الفويس إلى الطلبية")

**Competition:** RoboCraft 2.0.0 Phase 2 — IEEE RAS Jadara University  
**System:** MicroCraft — WhatsApp Voice-to-Order AI Agent for Jordanian Home Bakeries & Kitchens

## 1. Data Provenance & Synthetic Guarantee
All operational datasets, evaluation suites, sample audio clips, and seeded database records in this repository are **100% synthetic and newly authored** for MicroCraft:

| Artifact | Records | Source / Method | Personal Data (PII) |
| :--- | :---: | :--- | :---: |
| `data/menu_catalog.json` | 40 items | Synthetic Jordanian bakery & kitchen catalog with JOD pricing & dialect aliases | None |
| `data/recipes_bom.json` | 60 ingredients, 40 BOMs | Synthetic ingredient stock, reorder thresholds & recipe mappings | None |
| `data/delivery_zones.json` | 15 zones | Public Amman/Jordan district names with synthetic delivery fee schedules | None |
| `data/synthetic/eval_dataset_200.jsonl` | 200 cases | Deterministically generated synthetic Levantine/Jordanian order, inquiry, allergy, self-correction & escalation prompts | **0 real PII** (synthetic phones `0790000001`–`0790000999`) |
| `data/synthetic/adversarial_cases.jsonl` | 20 cases | Synthetic prompt-injection, discount-override, food-allergy trap, Arabizi & oven-conflict prompts | **0 real PII** |
| `samples/*.wav` | 2 clips | Synthetic pure-tone PCM WAV files paired with synthetic Jordanian text transcripts | **0 real PII** |

## 2. Automated Privacy & Secret Enforcement
- **Zero-PII Guard (`scripts/pii_guard.py`):** Scans every code, dataset, doc, and sample file in the repository and fails CI if any Jordanian mobile number outside the synthetic range `0790000000`–`0790000999` or any personal consumer email domain appears.
- **Secret Scanner (`scripts/secret_scan.py`):** Scans every non-binary workspace file for API keys, tokens, or private keys and fails CI on any match.
- **No Real Customer Recordings:** No scraped WhatsApp logs, no real customer names/addresses, and no third-party private business ledgers are included anywhere in this repository.

# EM Sovereign & Corporate Credit Stress Extractor

An 8B open-weight model (`unsloth/Qwen3-8B-unsloth-bnb-4bit`) fine-tuned with Unsloth + QLoRA on a single Colab T4 GPU to extract structured, source-grounded JSON from Emerging Markets sovereign and corporate credit briefs.

* **LoRA weights & model card:** https://huggingface.co/ArushVS/em-credit-stress-extractor-lora
* **Interactive Base vs Fine-Tuned viewer:** https://huggingface.co/spaces/ArushVS/em-credit-stress-extractor-demo

## Pilot Evaluation (`n = 17`, greedy decoding, `enable_thinking=False`)

| Metric (n = 17 real-world EM credit briefs) | Base Qwen3-8B | Fine-Tuned EM Credit LoRA |
|---|---:|---:|
| Valid Schema JSON % | 100.0% | 100.0% |
| Stress Detected F1 | 1.0 | 1.0 |
| Exact Stress Category Acc % | 82.4% (14/17) | 88.2% (15/17) |
| Verbatim Evidence Groundedness % | 90.9% (10/11) | 90.9% (10/11) |
| Avg Latency (s/excerpt) | 7.27s | 6.83s |

`<think>` tag leaks: **0** (Base) / **0** (Fine-Tuned).

## Disagreement & Error Analysis

Every mismatch against the locked draft gold labels (plus exact-substring quote misses) across the 17 briefs:

| Brief | Draft Gold | Base Qwen3-8B | Fine-Tuned LoRA | Takeaway |
|---|---|---|---|---|
| **#2 BUMA** *(quote)* | Verbatim substring | **Quote FAIL** (`...` ellipsis) | Quote PASS | Base dropped the parenthetical DSR clause and inserted `...`, breaking exact-substring auditability. |
| **#3 Pos Indonesia** | `covenant_breach` | `covenant_breach` | `liquidity_shock` | Multi-label event: both a rejected covenant waiver *and* an uncured ijarah installment non-payment occurred. |
| **#5 Braskem** | `liquidity_shock` | **`cross_default`** | **`distressed_exchange`** | Base invented `cross_default` (absent from the brief). Fine-Tuned aligned with default-like restructuring standstill treatment. |
| **#6 CLISA** *(cat + quote)* | `liquidity_shock` | `covenant_breach` | `liquidity_shock` / **Quote FAIL** | Base misclassified a grace period + amendment talks as `covenant_breach`. Fine-Tuned hit the category but shifted tense (`would invoke` → `invoked`). |
| **#7 Sri Lanka** | `distressed_exchange` | **`maturity_wall`** | `distressed_exchange` | Base classified a completed sovereign debt restructuring as a maturity wall; Fine-Tuned got it right. |

## Methodology

* **Training data (`train.jsonl`):** 319 Pydantic-validated synthetic EM credit scenarios (259 stressed, 60 benign; ~19% negative cases) with deterministic verbatim-substring verification on non-null `evidence_quote` values.
* **Fine-tuning setup:** LoRA (`r=16`, `lora_alpha=16`, `lora_dropout=0`, attention + MLP projections), `adamw_8bit`, FP16 on T4, `num_train_epochs=2.0`, `train_on_responses_only` completion masking (`train_runtime`: `812.9s`, final `train_loss`: `0.405`).
* **Held-out eval (`golden_test.jsonl` / `golden_sources.json`):** 17 original paraphrased credit briefs covering 2024–2026 EM events compiled from public Fitch and IMF releases (11 stressed/FX-exposure briefs and 6 benign controls, including 3 IG issuers with boilerplate negative-pledge or hypothetical cross-default clauses to test false-positive resistance). Sources are linked in `golden_sources.json`.
* **Scoring:** Deterministic code checks only (no LLM-as-a-judge) — Pydantic schema validation, binary `stress_detected` F1, exact `stress_category` match, and exact-substring check on `evidence_quote`.

## Honest Takeaways & Next Steps

* On short, clean briefs, well-prompted base Qwen3-8B already reaches `100.0%` valid JSON and `1.0` binary stress F1 (including zero false positives on the 3 IG boilerplate controls).
* `n = 17` is a smoke test, not a production benchmark (`+5.9%` equals 1 example), and draft evaluation labels were generated with Gemini prior to manual audit. Still, Base made clear conceptual misclassifications on Braskem, CLISA, and Sri Lanka, whereas Fine-Tuned did not hallucinate any absent clause type.
* Neither model fabricated numbers on the quote misses: Base broke exact matching with ellipsis compression (`#2 BUMA`), while Fine-Tuned shifted verb tense (`#6 CLISA`).
* Next step: expand to **150+ manually audited raw SEC 20-F / 6-K and IMF excerpts** with a **multi-label** `stress_categories` schema.

## Repository Contents

* `em_credit_stress_extractor.ipynb` — End-to-end Colab notebook (data validation, QLoRA training, deterministic evaluation, Space build, Hub push)
* `eval_base.json` / `eval_ft.json` — Raw per-excerpt Base vs Fine-Tuned predictions and scores
* `golden_sources.json` / `golden_test.jsonl` — Paraphrased eval briefs, source links, and schema labels
* `train.jsonl` — Synthetic training dataset *(if uploaded)*

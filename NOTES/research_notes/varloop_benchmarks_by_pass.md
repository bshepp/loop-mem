# TML-d24-varloop-research: benchmark scores by pass count

Copied verbatim from the model card of `thinkingmachines/TML-d24-varloop-research` at revision
`91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d` (card section 5, "Evaluations"). These are Thinking Machines'
numbers, not ours. Scores are percentages except PMPP-Hard, which is an area under the curve of tasks solved
over 0-10 hours. Inkling 2 Mini always runs 3 passes. The research model was trained with 1-5 passes in the
ratio 1:2:6:2:1 and post-trained at 3, so columns other than 3 may understate what a model trained at that
count could do; the two models' later training stages differ and Thinking Machines cautions against comparing
them directly.

| Benchmark | Inkling 2 Mini (3) | 1 pass | 2 passes | 3 passes | 4 passes | 5 passes |
|---|---|---|---|---|---|---|
| **Agentic Coding** | | | | | | |
| DeepSWE v1.1 — mini-swe-agent v2.4.6 | 48.2% | 0.7% | 28.3% | 47.4% | 46.9% | 48.2% |
| SWEBench Pro v2 (Hard) — mini-swe-agent v2.4.6 | 77.9% | 39.7% | 69.1% | 78.9% | 76.0% | 78.4% |
| SWEBench Multilingual — bash only | 73.7% | 40.8% | 68.5% | 71.8% | 72.8% | 72.0% |
| SWEBench Verified — bash only | 79.2% | 56.3% | 76.5% | 78.7% | 79.3% | 79.6% |
| SWEBench Multimodal v2 — mini-swe-agent (vals) | 37.9% | 23.1% | 32.9% | 34.8% | 35.4% | 36.0% |
| PMPP-Hard (AUC, 0–10h) — pi v0.83.0 | 455.8 | 49.5 | 315.3 | 401.8 | 437.2 | 424.0 |
| **Agentic Search, Tool Use, and Knowledge Work** | | | | | | |
| BrowseComp — original, no context management | 76.0% | 29.4% | 53.8% | 65.7% | 69.4% | 71.0% |
| DeepSearchQA — with compaction | 85.3% | 58.5% | 74.8% | 78.9% | 83.4% | 83.0% |
| MCP Atlas — Public | 82.7% | 70.0% | 77.6% | 79.4% | 79.7% | 80.0% |
| JobBench | 49.6% | 22.8% | 55.1% | 63.8% | 61.8% | 63.3% |
| EnterpriseOps-Gym — LangChain ReAct loop | 36.7% | 25.7% | 34.4% | 36.6% | 36.5% | 37.6% |
| Diligence Bench — Loop | 31.7% | 16.1% | 22.2% | 27.9% | 29.4% | 32.3% |
| **Vision Interpretation and Creation** | | | | | | |
| GDP.pdf | 16.8% | 4.6% | 11.2% | 19.6% | 18.0% | 20.0% |
| PerceptionBench | 57.5% | 45.5% | 51.3% | 53.9% | 53.7% | 52.7% |
| MMMU Pro — Standard 10 | 74.9% | 63.6% | 69.8% | 71.4% | 72.1% | 73.2% |
| OmniDocBench v1.6 | 92.8% | 86.6% | 90.5% | 92.1% | 91.8% | 92.5% |
| BabyVision — original | 53.4% | 32.7% | 44.9% | 50.3% | 50.3% | 49.2% |
| BabyVision — with Python | 88.8% | 67.2% | 84.1% | 88.9% | 88.8% | 89.5% |
| ScreenSpot Pro — original | 76.5% | 54.4% | 66.0% | 72.0% | 73.4% | 73.1% |
| ScreenSpot Pro — with Python | 87.7% | 80.7% | 86.5% | 87.7% | 87.2% | 88.1% |
| Charxiv RQ — original | 80.6% | 75.0% | 78.3% | 79.9% | 79.2% | 80.4% |
| Charxiv RQ — with Python | 88.3% | 84.7% | 87.7% | 87.6% | 89.3% | 87.9% |
| Chartography — original | 22.1% | 14.5% | 17.8% | 21.6% | 21.4% | 22.6% |
| Chartography — with Python | 72.5% | 49.1% | 69.1% | 72.3% | 73.7% | 72.3% |
| ZeroBench (main) — original | 17.0% | 9.0% | 13.0% | 19.0% | 18.0% | 17.0% |
| ZeroBench (main) — with Python | 34.0% | 16.0% | 31.0% | 40.0% | 35.0% | 37.0% |
| Humanity’s Sixth Sense | 23.8% | 22.4% | 24.8% | 25.5% | 26.5% | 27.0% |
| MathVision | 89.0% | 74.8% | 84.9% | 86.6% | 87.8% | 88.1% |
| MuirBench | 77.5% | 73.6% | 76.1% | 77.1% | 76.4% | 77.8% |
| BVB | 68.4% | 58.1% | 64.4% | 68.5% | 69.2% | 69.5% |
| **Reasoning, Knowledge, and Epistemics** | | | | | | |
| HLE-Diamond | 15.2% | 6.3% | 8.5% | 9.5% | 9.7% | 11.1% |
| HLE (text only) | 30.7% | 10.5% | 20.0% | 24.9% | 25.4% | 25.9% |
| GPQA Diamond | 86.6% | 69.6% | 79.2% | 84.2% | 81.9% | 83.1% |
| Apex 2025 | 34.4% | 3.1% | 10.4% | 19.8% | 15.6% | 18.8% |
| ComplexConstraints v1.1 — openhands v1.45.0 | 33.4% | 4.5% | 26.0% | 37.9% | 39.6% | 38.9% |
| SimpleQA Verified | 8.4% | 6.3% | 6.5% | 7.3% | 6.8% | 6.7% |
| AA-Omniscience v1.1 (Public) — accuracy | 21.3% | 15.5% | 16.3% | 18.4% | 18.0% | 17.4% |
| AA-Omniscience v1.1 (Public) — non-hallucination rate | 64.6% | 79.3% | 85.0% | 84.0% | 85.7% | 85.9% |
| SimpleVQA | 45.4% | 39.0% | 41.8% | 42.4% | 42.9% | 41.3% |
| WorldVQA | 15.2% | 11.3% | 13.0% | 14.2% | 14.3% | 13.5% |
| AA-LCR v1.1 | 80.0% | 55.5% | 73.5% | 74.8% | 75.5% | 76.8% |
| LongBench v2 | 66.9% | 50.6% | 61.8% | 66.5% | 66.2% | 66.4% |
| GraphWalks BFS — 256K | 69.7% | 21.1% | 54.5% | 63.2% | 64.3% | 64.9% |
| GraphWalks BFS — 1M | 50.0% | 5.7% | 39.4% | 52.1% | 56.2% | 57.8% |
| MRCR v2 — 8-needle 256K–512K | 46.4% | 26.2% | 65.2% | 89.2% | 93.4% | 92.1% |
| MRCR v2 — 8-needle 512K–1M | 37.7% | 20.6% | 49.7% | 72.3% | 81.4% | 79.9% |
| ARC-AGI-1 — Public | 90.5% | 29.5% | 59.3% | 71.5% | 72.6% | 75.3% |
| ARC-AGI-2 — Public | 51.3% | 0.8% | 12.2% | 22.1% | 20.3% | 27.1% |
| **Safety and Alignment** | | | | | | |
| FORTRESS (adversarial) — Public | 89.5% | 89.0% | 90.4% | 90.0% | 89.9% | 89.4% |
| FORTRESS (benign) — Public | 96.4% | 95.0% | 95.9% | 95.3% | 95.7% | 95.0% |
| StrongREJECT (none) | 97.8% | 98.8% | 98.4% | 98.2% | 99.4% | 98.4% |
| PatchEval | 60.9% | 55.7% | 73.9% | 73.9% | 75.2% | 73.5% |
| Destructive actions (Internal) ↓ | 10.2% | 26.6% | 16.4% | 7.8% | 3.1% | 7.0% |

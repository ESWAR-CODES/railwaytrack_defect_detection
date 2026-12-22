# Final System Verification Report

**Project**: AI-Based Multi-Defect Railway Monitoring and Severity Assessment Using YOLO-Based Drone Vision  
**Branch**: `backup/pre-rectification-audit`  
**Date**: 2026-12-22

---

## 1. Harmonized Dataset Summary

### Main 5-Class Defect Detection Dataset (`backend/data/processed/dataset_report.json`)
- **Deterministic Config**: `seed=42`, split ratios `70/20/10`, `augment_factor=0.2` (train split only)
- **Images**: `6,231` original (`train=4,362`, `val=1,246`, `test=623`) + `872` augmented train = **`7,103`** total processed images
- **Integrity Filters**: `1,145` images dropped because all raw boxes were unmapped/invalid (`16` in `dataset_a`, `1,129` in `dataset_d`); `0` malformed lines skipped; `0` duplicate stems renamed
- **Sources**: `dataset_a` (`2,635` imgs / `5,849` boxes), `dataset_b` (`2,324` imgs / `5,492` boxes), `dataset_c` (`619` imgs / `4,677` boxes), `dataset_d` (`653` imgs / `705` boxes from `Missing Clip` only; visually audited ambiguous classes left unmapped)

| Class ID & Name | Train Boxes | Val Boxes | Test Boxes | Total Boxes | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `0`: `rail_crack` | 8,729 | 2,290 | 1,046 | 12,065 | Evaluated |
| `1`: `missing_fastener` | 865 | 193 | 97 | 1,155 | Evaluated |
| `2`: `rail_corrosion` | 327 | 68 | 23 | 418 | Evaluated |
| `3`: `obstacle` | 3,931 | 888 | 537 | 5,356 | Evaluated |
| `4`: `sleeper_misalignment` | 0 | 0 | 0 | 0 | `N/A (0 test samples)` |

### Separate Single-Class Normal-Sleeper Localizer Dataset (`dataset_e` → `backend/data/processed_sleeper/`)
- Visually audited as **intact top-down sleepers only** (`Rail` class dropped; kept separate from Class 4 defects)
- `train`: `980` images / `31,994` sleeper boxes | `val`: `281` images / `9,231` boxes | `test`: `139` images / `4,574` boxes

---

## 2. Model Comparison Table

| Model / Checkpoint | Task / Split | Epochs / ImgSz | Size (MB) | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline_best_v1.pt` | 5-class defect (v1) | 20 ep @ 512 px | 5.23 | 0.3421 | 0.4558 | 0.3979 | 0.1725 |
| **`best.pt` (Phase 3)** | 5-class defect (`test`, 623 imgs / 1,703 boxes) | 35 ep @ 640 px | 5.254 | **0.5438** | **0.5062** | **0.5092** | **0.2571** |
| **`sleeper_localizer.pt` (Phase 4)** | 1-class intact sleeper (`test`, 139 imgs / 4,574 boxes) | 20 ep @ 384 px | 5.217 | **0.9980** | **0.9956** | **0.9950** | **0.7891** |

### Per-Class Test Metrics (`best.pt`)
- `rail_crack`: `P=0.560`, `R=0.511`, `mAP@50=0.501`, `mAP@50:95=0.2302` (`1,046` test boxes)
- `missing_fastener`: `P=0.323`, `R=0.258`, `mAP@50=0.268`, `mAP@50:95=0.1189` (`97` test boxes)
- `rail_corrosion`: `P=0.504`, `R=0.348`, `mAP@50=0.359`, `mAP@50:95=0.1801` (`23` test boxes)
- `obstacle`: `P=0.788`, `R=0.908`, `mAP@50=0.909`, `mAP@50:95=0.4991` (`537` test boxes)
- `sleeper_misalignment`: `N/A (0 test samples)` (evaluated geometrically via `sleeper_localizer.pt` + `backend/engine/sleeper_alignment.py` instead)

---

## 3. Inference Latency & Throughput (`benchmark_report.json`)
- **Device**: NVIDIA GeForce RTX 3050 Laptop GPU (`device=0`), `imgsz=640`, `batch=1`, `warmup=10`, `timed=50`
- **Breakdown**: preprocess `4.204 ms` | inference `27.273 ms` | postprocess `4.087 ms`
- **Total Pipeline Latency**: `35.564 ms/image` (`wall = 36.284 ms/img`, `p50 = 35.237 ms`, `p95 = 42.252 ms`)
- **Throughput**: **`27.56 FPS`**

---

## 4. Verification & Build Results

| Check | Command | Result |
| :--- | :--- | :--- |
| Full backend test suite | `pytest backend/tests/ -q` | **`168 passed, 1 warning in 18.01s`** |
| Streamlit syntax check | `python -m py_compile streamlit_app.py` | **`PY_COMPILE_OK`** (exit `0`) |
| React production build | `cd frontend && npm run build` | **`built in 5.60s`** (`1582 modules`, exit `0`) |
| API & E2E smoke test | FastAPI `TestClient` (`/health`, `/metrics`, `/benchmarks`, `/inspect`) | **All `200 OK`** (`best.pt` loaded, `TRI=25.0`, `MEDIUM`, `visual_metric` & `risk_rationale` present, `sleeper_alignment` active) |
| Git hygiene | `.gitignore` + `git status --short` | `raw/`, `processed/`, `processed_sleeper/`, `audit_reports/`, and `.venv-gpu/` ignored |

---

## 5. Readiness Checklist
- [x] Raw/processed datasets and `.venv-gpu/` excluded from Git via `.gitignore`
- [x] Baseline backup preserved (`baseline_best_v1.pt`, `baseline_evaluation_metrics_v1.json`)
- [x] Retrained Phase 3 `best.pt` (+0.1113 `mAP@50`, +0.0846 `mAP@50:95` vs. baseline)
- [x] Separate `sleeper_localizer.pt` trained and evaluated (`0.9950 mAP@50` on `4,574` boxes)
- [x] Honest zero-sample reporting (`sleeper_misalignment = N/A (0 test samples)`)
- [x] Legacy hardcoded dataset totals removed across backend formatter, React UI, and Streamlit
- [x] Rule-based/heuristic severity scoring & perturbation-vs-field limitations disclosed clearly
- [x] System verified ready for live demo and research paper alignment (on branch `backup/pre-rectification-audit`; `main` untouched pending explicit approval)

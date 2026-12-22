import React, { useEffect, useState } from "react";
import { BarChart3, Database, RefreshCw, AlertCircle, Gauge, ShieldAlert } from "lucide-react";
import { getBenchmarks, getMetrics } from "@/services/api";
import { BenchmarksResponse, HealthResponse, MetricsResponse } from "@/types/api";

interface ModelDatasetViewProps {
  health: HealthResponse | null;
}

export const ModelDatasetView: React.FC<ModelDatasetViewProps> = ({ health }) => {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const fetchMetricsData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [metricsData, benchmarkData] = await Promise.all([
        getMetrics(),
        getBenchmarks().catch(() => null),
      ]);
      setMetrics(metricsData);
      setBenchmarks(benchmarkData);
    } catch (err: any) {
      setError(err.message || "Failed to retrieve evaluation metrics from server.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchMetricsData();
  }, []);

  const liveSplits = metrics?.dataset_summary?.split_counts;
  const totalProcessed = metrics?.dataset_summary?.total_processed_images ?? 0;
  const originalTotal = metrics?.dataset_summary?.original_images ?? 0;
  const augmentedTotal = metrics?.dataset_summary?.augmented_sample_count ?? 0;

  const trainCount = liveSplits?.train?.total_images ?? 0;
  const valCount = liveSplits?.val?.total_images ?? 0;
  const testCount = liveSplits?.test?.total_images ?? 0;
  const pct = (n: number) => (totalProcessed > 0 ? ((n / totalProcessed) * 100).toFixed(1) + "%" : "0.0%");
  const sleeperLoc = metrics?.sleeper_localizer_metrics ?? benchmarks?.sleeper_localizer_metrics ?? null;
  const totalDroppedBoxes = metrics?.dataset_summary?.label_mapping_summary?.totals?.total_dropped_boxes;

  const datasetSplits = [
    {
      split: "Train",
      count: trainCount,
      percentage: pct(trainCount),
      description: `Harmonized base images + ${augmentedTotal.toLocaleString()} drone vision augmentations`,
    },
    {
      split: "Validation",
      count: valCount,
      percentage: pct(valCount),
      description: "Model checkpoint tuning & hyperparameter evaluation",
    },
    {
      split: "Test",
      count: testCount,
      percentage: pct(testCount),
      description: "Held-out test split for strict metric verification",
    },
  ];

  return (
    <section id="metrics" className="space-y-8">
      {/* Section Header */}
      <div className="border-b border-border-muted pb-4 flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h2 className="font-editorial text-2xl sm:text-3xl font-bold text-navy">
            Model Evaluation & Dataset Telemetry
          </h2>
          <p className="text-xs text-text-muted mt-1 max-w-2xl">
            This view provides objective empirical verification that the YOLOv11 model is rigorously trained and benchmarked on harmonized aerial track data rather than heuristic mockups.
          </p>
        </div>
        <button
          onClick={fetchMetricsData}
          className="text-xs font-telemetry px-3 py-1.5 rounded-btn bg-white hover:bg-slate-100 text-navy border border-border-muted transition-colors flex items-center space-x-1 shadow-sm"
        >
          <RefreshCw className={`w-3.5 h-3.5 text-gold ${loading ? "animate-spin" : ""}`} />
          <span>Refresh Benchmark</span>
        </button>
      </div>

      {/* Model Status Headline Banner */}
      <div className="bg-navy text-white rounded-card p-6 shadow-card border border-navy-surface flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center space-x-2">
            <span className="w-2 h-2 rounded-full bg-gold"></span>
            <span className="font-telemetry text-xs uppercase tracking-wider text-gold font-bold">
              Neural Network Architecture
            </span>
          </div>
          <h3 className="font-editorial text-xl font-bold text-white">
            {health?.model_name || "Ultralytics YOLOv11n"}
          </h3>
          <p className="text-xs text-slate-300 font-telemetry">
            Target: 5 Canonical Defect Classes • Input: {metrics?.imgsz || metrics?.training_parameters?.imgsz || 640}×{metrics?.imgsz || metrics?.training_parameters?.imgsz || 640} px
            {metrics?.epochs || metrics?.training_parameters?.epochs
              ? ` • ${metrics?.epochs || metrics?.training_parameters?.epochs} Epochs (batch=${metrics?.batch || metrics?.training_parameters?.batch || "-"})`
              : ""}
          </p>
        </div>

        <div className="flex items-center gap-3 font-telemetry text-xs">
          <div className="px-3.5 py-2 rounded-btn bg-navy-surface border border-navy-light text-center">
            <div className="text-[10px] text-slate-400 font-bold uppercase">Device</div>
            <div className="font-bold text-gold uppercase">{metrics?.device || "CPU"}</div>
          </div>
          <div className="px-3.5 py-2 rounded-btn bg-navy-surface border border-navy-light text-center">
            <div className="text-[10px] text-slate-400 font-bold uppercase">Status</div>
            <div className="font-bold text-emerald-400 uppercase">{health?.model_loaded ? "Loaded" : "Pending"}</div>
          </div>
        </div>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-300 text-red-900 text-xs p-4 rounded-card flex items-start space-x-3">
          <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* Key Headline Cards */}
      <div className="space-y-3">
        <h3 className="font-editorial text-lg font-bold text-navy flex items-center space-x-2">
          <BarChart3 className="w-4 h-4 text-gold" />
          <span>Test Split Performance Benchmark</span>
        </h3>

        {metrics?.status === "unavailable" && (
          <div className="bg-amber-50 border border-amber-300 text-amber-900 text-xs p-4 rounded-card flex items-start space-x-3">
            <AlertCircle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="font-bold">Evaluation Metrics Pending Full Epoch Run</p>
              <p>
                The backend is operational in fast-inference mode. Execute <code className="font-telemetry bg-amber-100 px-1 py-0.5 rounded text-amber-950 font-bold">python backend/scripts/train_yolo.py --epochs 50</code> to run a multi-epoch training pass.
              </p>
            </div>
          </div>
        )}

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-white p-5 rounded-card border border-border-muted shadow-card space-y-1">
            <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">
              mAP @ 0.50
            </div>
            <div className="font-telemetry text-2xl font-black text-navy">
              {metrics?.metrics?.mAP50 !== undefined
                ? (metrics.metrics.mAP50 * 100).toFixed(2) + "%"
                : "—"}
            </div>
            <div className="text-[10px] font-telemetry text-slate-400">IoU 0.50 Threshold</div>
          </div>

          <div className="bg-white p-5 rounded-card border border-border-muted shadow-card space-y-1">
            <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">
              mAP @ 0.50:0.95
            </div>
            <div className="font-telemetry text-2xl font-black text-navy">
              {metrics?.metrics?.mAP50_95 !== undefined
                ? (metrics.metrics.mAP50_95 * 100).toFixed(2) + "%"
                : "—"}
            </div>
            <div className="text-[10px] font-telemetry text-slate-400">Strict Multi-IoU Metric</div>
          </div>

          <div className="bg-white p-5 rounded-card border border-border-muted shadow-card space-y-1">
            <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">
              Precision
            </div>
            <div className="font-telemetry text-2xl font-black text-navy">
              {metrics?.metrics?.precision !== undefined
                ? (metrics.metrics.precision * 100).toFixed(2) + "%"
                : "—"}
            </div>
            <div className="text-[10px] font-telemetry text-slate-400">Positive Predictive Value</div>
          </div>

          <div className="bg-white p-5 rounded-card border border-border-muted shadow-card space-y-1">
            <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">
              Recall
            </div>
            <div className="font-telemetry text-2xl font-black text-navy">
              {metrics?.metrics?.recall !== undefined
                ? (metrics.metrics.recall * 100).toFixed(2) + "%"
                : "—"}
            </div>
            <div className="text-[10px] font-telemetry text-slate-400">Defect Detection Sensitivity</div>
          </div>
        </div>

        {/* Per-Class Evaluation Table */}
        {metrics?.metrics?.per_class_map && (
          <div className="bg-white rounded-card border border-border-muted shadow-card overflow-hidden mt-4">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="bg-surface text-text-muted uppercase font-telemetry text-[10px] tracking-wider border-b border-border-muted">
                  <th className="py-3 px-4">Defect Class</th>
                  <th className="py-3 px-4">mAP @ 0.50:0.95</th>
                  <th className="py-3 px-4">Train Boxes</th>
                  <th className="py-3 px-4">Val Boxes</th>
                  <th className="py-3 px-4">Test Boxes</th>
                  <th className="py-3 px-4">Evaluation Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-muted font-telemetry">
                {Object.entries(metrics.metrics.per_class_map).map(([clsName, val]) => {
                  const detailRow = metrics.metrics?.per_class_details?.find(
                    (d) => d["Defect Class"] === clsName
                  );
                  const trainBoxes = detailRow?.["Train Boxes"] ?? liveSplits?.train?.class_instances?.[clsName] ?? "—";
                  const valBoxes = detailRow?.["Val Boxes"] ?? liveSplits?.val?.class_instances?.[clsName] ?? "—";
                  const testBoxes = detailRow?.["Test Boxes"] ?? liveSplits?.test?.class_instances?.[clsName] ?? "—";
                  const isNA = typeof val === "string" || testBoxes === 0;
                  const displayVal =
                    typeof val === "number"
                      ? isNA
                        ? "N/A (0 test samples)"
                        : (val * 100).toFixed(2) + "%"
                      : String(val);
                  return (
                    <tr key={clsName} className="hover:bg-surface/50 transition-colors">
                      <td className="py-3 px-4 font-bold text-navy">{clsName}</td>
                      <td className="py-3 px-4 font-semibold text-navy">{displayVal}</td>
                      <td className="py-3 px-4 text-slate-600">{typeof trainBoxes === "number" ? trainBoxes.toLocaleString() : trainBoxes}</td>
                      <td className="py-3 px-4 text-slate-600">{typeof valBoxes === "number" ? valBoxes.toLocaleString() : valBoxes}</td>
                      <td className="py-3 px-4 text-slate-600">{typeof testBoxes === "number" ? testBoxes.toLocaleString() : testBoxes}</td>
                      <td className="py-3 px-4 text-slate-600 font-sans">
                        {detailRow?.["Evaluation Status"] || (isNA ? "Unrepresented in Test Split" : "Evaluated")}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {/* Separate Sleeper Localizer & Geometric Alignment (dataset_e) Card */}
        <div className="bg-white rounded-card border border-border-muted shadow-card p-5 space-y-3 mt-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h4 className="font-editorial text-base font-bold text-navy">
                Sleeper Localizer &amp; Geometric Alignment (dataset_e)
              </h4>
              <p className="text-[11px] text-text-muted">
                Separate single-class intact sleeper detector used for inter-sleeper spacing &amp; orientation checks. Not merged into the 5-class YOLO defect detector.
              </p>
            </div>
            <span className="text-[10px] font-telemetry uppercase px-2.5 py-1 rounded-btn bg-slate-100 text-navy font-bold border border-border-muted">
              {sleeperLoc?.status === "trained_and_evaluated" ? "Evaluated" : "Pending"}
            </span>
          </div>
          {sleeperLoc?.metrics ? (
            <div className="grid grid-cols-2 md:grid-cols-5 gap-3 font-telemetry">
              <div className="p-3 rounded-btn bg-surface border border-border-muted">
                <div className="text-[10px] text-text-muted uppercase font-bold">mAP@50</div>
                <div className="text-lg font-black text-navy">
                  {typeof sleeperLoc.metrics.mAP50 === "number" ? (sleeperLoc.metrics.mAP50 * 100).toFixed(2) + "%" : "—"}
                </div>
              </div>
              <div className="p-3 rounded-btn bg-surface border border-border-muted">
                <div className="text-[10px] text-text-muted uppercase font-bold">mAP@50:95</div>
                <div className="text-lg font-black text-navy">
                  {typeof sleeperLoc.metrics.mAP50_95 === "number" ? (sleeperLoc.metrics.mAP50_95 * 100).toFixed(2) + "%" : "—"}
                </div>
              </div>
              <div className="p-3 rounded-btn bg-surface border border-border-muted">
                <div className="text-[10px] text-text-muted uppercase font-bold">Precision</div>
                <div className="text-lg font-black text-navy">
                  {typeof sleeperLoc.metrics.precision === "number" ? (sleeperLoc.metrics.precision * 100).toFixed(2) + "%" : "—"}
                </div>
              </div>
              <div className="p-3 rounded-btn bg-surface border border-border-muted">
                <div className="text-[10px] text-text-muted uppercase font-bold">Recall</div>
                <div className="text-lg font-black text-navy">
                  {typeof sleeperLoc.metrics.recall === "number" ? (sleeperLoc.metrics.recall * 100).toFixed(2) + "%" : "—"}
                </div>
              </div>
              <div className="p-3 rounded-btn bg-surface border border-border-muted">
                <div className="text-[10px] text-text-muted uppercase font-bold">Test Set</div>
                <div className="text-sm font-bold text-navy">
                  {(sleeperLoc.test_boxes ?? 0).toLocaleString()} boxes
                </div>
                <div className="text-[10px] text-slate-500">
                  {(sleeperLoc.test_images ?? 0).toLocaleString()} images
                </div>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500 font-telemetry">
              sleeper_localizer_metrics.json not available yet.
            </p>
          )}
        </div>
      </div>

      {/* Benchmark, Ablation & Latency Summary */}
      {benchmarks?.status === "available" && (
        <div className="space-y-4">
          <h3 className="font-editorial text-lg font-bold text-navy flex items-center space-x-2">
            <Gauge className="w-4 h-4 text-gold" />
            <span>Baseline Comparison, Ablation &amp; Inference Latency</span>
          </h3>

          {benchmarks.latency_benchmark && (
            <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
              <div className="bg-white p-4 rounded-card border border-border-muted shadow-card">
                <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">Throughput</div>
                <div className="font-telemetry text-xl font-black text-navy">
                  {benchmarks.latency_benchmark.fps ?? "—"} FPS
                </div>
                <div className="text-[10px] font-telemetry text-slate-400">
                  batch={benchmarks.latency_benchmark.batch_size ?? 1}, imgsz={benchmarks.latency_benchmark.imgsz ?? 640}
                </div>
              </div>
              <div className="bg-white p-4 rounded-card border border-border-muted shadow-card">
                <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">Wall Latency</div>
                <div className="font-telemetry text-xl font-black text-navy">
                  {benchmarks.latency_benchmark.wall_clock_ms_per_image ?? "—"} ms
                </div>
                <div className="text-[10px] font-telemetry text-slate-400">per image</div>
              </div>
              <div className="bg-white p-4 rounded-card border border-border-muted shadow-card">
                <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">Preprocess</div>
                <div className="font-telemetry text-xl font-black text-navy">
                  {benchmarks.latency_benchmark.preprocess_ms ?? "—"} ms
                </div>
              </div>
              <div className="bg-white p-4 rounded-card border border-border-muted shadow-card">
                <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">Inference</div>
                <div className="font-telemetry text-xl font-black text-navy">
                  {benchmarks.latency_benchmark.inference_ms ?? "—"} ms
                </div>
              </div>
              <div className="bg-white p-4 rounded-card border border-border-muted shadow-card">
                <div className="text-[10px] font-telemetry uppercase text-text-muted font-bold">Postprocess</div>
                <div className="font-telemetry text-xl font-black text-navy">
                  {benchmarks.latency_benchmark.postprocess_ms ?? "—"} ms
                </div>
              </div>
            </div>
          )}

          {benchmarks.baseline_comparison && benchmarks.baseline_comparison.length > 0 && (
            <div className="bg-white rounded-card border border-border-muted shadow-card overflow-hidden">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="bg-surface text-text-muted uppercase font-telemetry text-[10px] tracking-wider border-b border-border-muted">
                    <th className="py-3 px-4">Model</th>
                    <th className="py-3 px-4">Size (MB)</th>
                    <th className="py-3 px-4">mAP@50</th>
                    <th className="py-3 px-4">mAP@50-95</th>
                    <th className="py-3 px-4">FPS</th>
                    <th className="py-3 px-4">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-muted font-telemetry">
                  {benchmarks.baseline_comparison.map((row, idx) => (
                    <tr key={idx} className="hover:bg-surface/50">
                      <td className="py-3 px-4 font-bold text-navy">{row.model_name}</td>
                      <td className="py-3 px-4 text-slate-600">{row.model_size_mb ?? "—"}</td>
                      <td className="py-3 px-4 text-navy">{typeof row.mAP50 === "number" ? row.mAP50.toFixed(4) : "N/A"}</td>
                      <td className="py-3 px-4 text-navy">{typeof row.mAP50_95 === "number" ? row.mAP50_95.toFixed(4) : "N/A"}</td>
                      <td className="py-3 px-4 text-navy">{row.latency?.fps ?? "—"}</td>
                      <td className="py-3 px-4 font-sans text-slate-600">{row.status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {benchmarks.ablation_study?.variants && benchmarks.ablation_study.variants.length > 0 && (
            <div className="bg-white rounded-card border border-border-muted shadow-card p-4 space-y-2 text-xs font-telemetry">
              <div className="font-bold text-navy uppercase text-[11px]">Ablation Study ({benchmarks.ablation_study.split || "test"} split)</div>
              {benchmarks.ablation_study.variants.map((v: Record<string, any>, idx: number) => (
                <div key={idx} className="flex flex-wrap justify-between border-b border-border-muted/60 py-1.5">
                  <span className="font-semibold text-navy">{v.variant}</span>
                  <span className="text-slate-600">
                    mAP50={typeof v.mAP50 === "number" ? v.mAP50.toFixed(4) : "N/A"} | mAP50-95={typeof v.mAP50_95 === "number" ? v.mAP50_95.toFixed(4) : "N/A"}
                  </span>
                </div>
              ))}
              {benchmarks.ablation_study.note && (
                <p className="text-[11px] font-sans text-slate-500">{benchmarks.ablation_study.note}</p>
              )}
            </div>
          )}
        </div>
      )}

      {/* Compact Dataset Split Table */}
      <div className="space-y-3">
        <h3 className="font-editorial text-lg font-bold text-navy flex items-center space-x-2">
          <Database className="w-4 h-4 text-gold" />
          <span>Harmonized Dataset Distribution ({totalProcessed.toLocaleString()} Total Images)</span>
        </h3>

        <div className="bg-white rounded-card border border-border-muted shadow-card overflow-hidden">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="bg-surface text-text-muted uppercase font-telemetry text-[10px] tracking-wider border-b border-border-muted">
                <th className="py-3 px-4">Split Partition</th>
                <th className="py-3 px-4">Image Count</th>
                <th className="py-3 px-4">Percentage</th>
                <th className="py-3 px-4">Purpose & Specifications</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-muted font-telemetry">
              {datasetSplits.map((item) => (
                <tr key={item.split} className="hover:bg-surface/50 transition-colors">
                  <td className="py-3.5 px-4 font-bold text-navy">
                    {item.split}
                  </td>
                  <td className="py-3.5 px-4 font-semibold text-navy">
                    {item.count.toLocaleString()}
                  </td>
                  <td className="py-3.5 px-4 text-slate-600">
                    {item.percentage}
                  </td>
                  <td className="py-3.5 px-4 font-sans text-slate-600">
                    {item.description}
                  </td>
                </tr>
              ))}
              <tr className="bg-surface/60 font-bold text-navy">
                <td className="py-3 px-4">Total Processed Dataset</td>
                <td className="py-3 px-4">{totalProcessed.toLocaleString()}</td>
                <td className="py-3 px-4">100.0%</td>
                <td className="py-3 px-4 font-sans font-normal text-slate-600">
                  Ingested from {originalTotal.toLocaleString()} raw images
                  {typeof totalDroppedBoxes === "number" ? ` (${totalDroppedBoxes.toLocaleString()} unmapped/non-defect boxes dropped)` : ""}
                  {" + "}{augmentedTotal.toLocaleString()} drone vision aerial augmentations
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Methodology & Honest Limitations */}
      <div className="bg-amber-50/80 border border-amber-300 rounded-card p-5 space-y-2 text-xs text-amber-950">
        <div className="flex items-center space-x-2 font-bold text-amber-900">
          <ShieldAlert className="w-4 h-4 text-amber-700" />
          <span>Methodology &amp; Honest Evaluation Limitations</span>
        </div>
        <ul className="list-disc pl-5 space-y-1 text-amber-900">
          <li>
            <strong>Rule-Based / Heuristic Severity Scoring:</strong> Severity labels (LOW / MEDIUM / HIGH) and the 0–100 Track Risk Index (TRI) are computed from deterministic geometric and frame-count thresholds and should be treated as heuristic triage scoring unless calibrated against physical/expert-labeled ground truth.
          </li>
          <li>
            <strong>Simulated Perturbation Robustness vs. Field UAV Flights:</strong> Weather, motion blur, rotation, and illumination robustness checks apply synthetic image transformations to existing dataset frames rather than validating on unverified live UAV field flights.
          </li>
          <li>
            <strong>Zero-Sample Classes:</strong> Classes with 0 annotated test samples (<code>obstacle</code>, <code>sleeper_misalignment</code> when unrepresented) are explicitly reported as <code>N/A (0 test samples)</code>.
          </li>
        </ul>
      </div>
    </section>
  );
};

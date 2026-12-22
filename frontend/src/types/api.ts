/**
 * Strict TypeScript Type Definitions mirroring Backend API Schemas.
 */

export type SeverityLevel = "LOW" | "MEDIUM" | "HIGH";
export type OverallRiskCategory = "NONE" | "LOW" | "MEDIUM" | "HIGH";

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  weights_path: string | null;
  model_name: string;
  classes: Record<string, string>;
  timestamp: string;
}

export interface DetectionItem {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
  bbox_norm: [number, number, number, number];
  area_ratio: number;
  diagonal_ratio: number;
  severity: SeverityLevel;
  color_hex: string;
  recommended_action: string;
}

export interface InspectionSummary {
  total_defects: number;
  counts_by_class: Record<string, number>;
  counts_by_severity: Record<string, number>;
  track_risk_index: number;
  overall_risk_level: OverallRiskCategory;
  overall_color_hex: string;
  recommended_action: string;
  scoring_methodology?: string;
}

export interface SleeperLocalizerMetrics {
  timestamp?: string;
  status?: string;
  source_dataset?: string;
  model_path?: string;
  model_size_mb?: number;
  task?: string;
  class_names?: Record<string, string>;
  note?: string;
  test_images?: number;
  test_boxes?: number;
  split_counts?: Record<string, { images?: number; sleeper_boxes?: number; rail_boxes_dropped?: number }>;
  metrics?: {
    mAP50?: number;
    mAP50_95?: number;
    precision?: number;
    recall?: number;
  };
  [key: string]: any;
}

export interface InspectionResponse {
  inspection_id: string;
  filename: string;
  image_width: number;
  image_height: number;
  confidence_threshold: number;
  summary: InspectionSummary;
  detections: DetectionItem[];
  sleeper_alignment?: Record<string, any> | null;
  annotated_image_base64: string | null;
  crops_base64: string[];
  created_at: string;
}

export interface MetricsResponse {
  status: string;
  timestamp?: string | null;
  model_path?: string | null;
  device?: string | null;
  training_parameters?: {
    model_name?: string;
    dataset_yaml?: string;
    epochs?: number;
    batch?: number;
    imgsz?: number;
    device?: string;
    fraction?: number;
    seed?: number;
    [key: string]: any;
  } | null;
  metrics?: {
    mAP50?: number;
    mAP50_95?: number;
    precision?: number;
    recall?: number;
    per_class_map?: Record<string, number | string>;
    per_class_details?: Array<Record<string, any>>;
    [key: string]: any;
  } | null;
  epochs?: number | null;
  imgsz?: number | null;
  batch?: number | null;
  results_csv?: string | null;
  training_history?: Record<string, any> | null;
  dataset_summary?: {
    total_processed_images?: number;
    original_images?: number;
    augmented_sample_count?: number;
    split_counts?: Record<
      string,
      {
        original_images?: number;
        augmented_images?: number;
        total_images?: number;
        class_instances?: Record<string, number>;
      }
    >;
    [key: string]: any;
  } | null;
  sleeper_localizer_metrics?: SleeperLocalizerMetrics | null;
  benchmark_report?: BenchmarksResponse | null;
  message?: string | null;
}

export interface BenchmarksResponse {
  status: string;
  timestamp?: string | null;
  device?: string | null;
  split?: string | null;
  baseline_comparison?: Array<Record<string, any>> | null;
  ablation_study?: Record<string, any> | null;
  latency_benchmark?: Record<string, any> | null;
  sleeper_localizer_metrics?: SleeperLocalizerMetrics | null;
  message?: string | null;
}

export interface InspectionHistoryItem {
  inspection_id: string;
  filename: string;
  image_width: number;
  image_height: number;
  total_defects: number;
  track_risk_index: number;
  overall_risk_level: string;
  created_at: string;
}

export interface InspectionHistoryResponse {
  total_inspections: number;
  items: InspectionHistoryItem[];
}

export interface SampleItem {
  id: string;
  filename: string;
  split: string;
  url: string;
  label?: string | null;
}

export interface SampleListResponse {
  samples: SampleItem[];
}


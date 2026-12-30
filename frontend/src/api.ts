export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: { x1: number; y1: number; x2: number; y2: number };
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  priority_score: number;
}

export interface InferenceJob {
  jobId: string;
  filename: string;
  status: 'QUEUED' | 'PROCESSING' | 'COMPLETED' | 'FAILED';
  dispatchMode: 'kafka' | 'http';
  createdAt: string;
  completedAt?: string;
  error?: string;
  result?: {
    image_width: number;
    image_height: number;
    detection_count: number;
    detections: Detection[];
    surface_condition?: { label: string; confidence: number };
    metrics?: {
      backend: string;
      total_ms: number;
      fps: number;
      cache_hit: boolean;
      spatial_clusters: number;
    };
  };
}

export interface LiDARSimResult {
  total_points: number;
  clusters: Array<{
    pothole_id: number;
    depth_mm: number;
    area_cm2: number;
    point_count: number;
    centroid: { x: number; y: number };
    severity: string;
  }>;
  point_cloud_preview: Array<{ x: number; y: number; depth_mm: number }>;
}

const API_BASE = '/api/v1';

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error('Health check failed');
  return res.json();
}

export async function analyzeRoadImage(file: File, conf: number, enhanceClahe: boolean): Promise<InferenceJob> {
  const form = new FormData();
  form.append('file', file);
  form.append('conf', String(conf));
  form.append('enhanceClahe', String(enhanceClahe));
  const res = await fetch(`${API_BASE}/inference/analyze`, { method: 'POST', body: form });
  if (!res.ok) throw new Error('Inference submission failed');
  return res.json();
}

export async function pollJob(jobId: string): Promise<InferenceJob> {
  const res = await fetch(`${API_BASE}/inference/jobs/${jobId}`);
  if (!res.ok) throw new Error('Failed to fetch job');
  return res.json();
}

export async function listJobs(): Promise<InferenceJob[]> {
  const res = await fetch(`${API_BASE}/inference/jobs`);
  if (!res.ok) throw new Error('Failed to list jobs');
  return res.json();
}

export async function runLidarSim(d1: number, d2: number): Promise<LiDARSimResult> {
  const res = await fetch(`${API_BASE}/inference/lidar-sim`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ pothole1_depth_mm: d1, pothole2_depth_mm: d2 }),
  });
  if (!res.ok) throw new Error('LiDAR simulation failed');
  return res.json();
}

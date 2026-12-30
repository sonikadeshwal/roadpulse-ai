import { useEffect, useRef, useState } from 'react';
import { Activity, Cpu, Layers, Radar, Upload } from 'lucide-react';
import {
  analyzeRoadImage,
  fetchHealth,
  InferenceJob,
  LiDARSimResult,
  listJobs,
  pollJob,
  runLidarSim,
} from './api';

export default function App() {
  const [tab, setTab] = useState<'vision' | 'lidar' | 'pipeline'>('vision');
  const [health, setHealth] = useState<any>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [conf, setConf] = useState(0.25);
  const [enhanceClahe, setEnhanceClahe] = useState(false);
  const [loading, setLoading] = useState(false);
  const [activeJob, setActiveJob] = useState<InferenceJob | null>(null);
  const [jobs, setJobs] = useState<InferenceJob[]>([]);

  const [d1, setD1] = useState(60);
  const [d2, setD2] = useState(30);
  const [lidarRes, setLidarRes] = useState<LiDARSimResult | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    listJobs().then(setJobs).catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!previewUrl || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = new Image();
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.drawImage(img, 0, 0);

      const dets = activeJob?.result?.detections ?? [];
      for (const det of dets) {
        const { x1, y1, x2, y2 } = det.bbox;
        const color =
          det.severity === 'CRITICAL' || det.severity === 'HIGH'
            ? '#ef4444'
            : det.severity === 'MEDIUM'
            ? '#f59e0b'
            : '#10b981';
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, Math.round(img.width / 250));
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}% [${det.severity}]`;
        ctx.font = 'bold 14px Inter, sans-serif';
        const tw = ctx.measureText(label).width + 10;
        ctx.fillStyle = color;
        ctx.fillRect(x1, Math.max(0, y1 - 22), tw, 22);
        ctx.fillStyle = '#0b1120';
        ctx.fillText(label, x1 + 5, Math.max(15, y1 - 6));
      }
    };
    img.src = previewUrl;
  }, [previewUrl, activeJob]);

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setLoading(true);
    try {
      let job = await analyzeRoadImage(selectedFile, conf, enhanceClahe);
      if (job.status === 'QUEUED' || job.status === 'PROCESSING') {
        for (let i = 0; i < 15; i++) {
          await new Promise((r) => setTimeout(r, 400));
          job = await pollJob(job.jobId);
          if (job.status === 'COMPLETED' || job.status === 'FAILED') break;
        }
      }
      setActiveJob(job);
      listJobs().then(setJobs).catch(() => undefined);
    } finally {
      setLoading(false);
    }
  };

  const handleLidar = async () => {
    setLoading(true);
    try {
      const data = await runLidarSim(d1, d2);
      setLidarRes(data);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header className="header">
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>RoadPulse AI — Distributed CV &amp; LiDAR Platform</h1>
          <p style={{ margin: '4px 0 0', color: 'var(--muted)', fontSize: 13 }}>
            YOLOv8s + ONNX Runtime + ResNet-18 + RANSAC/DBSCAN • NestJS + Apache Kafka + React
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <span className={`badge ${health?.status === 'ok' ? 'badge-ok' : 'badge-warn'}`}>
            Gateway: {health?.status === 'ok' ? 'ONLINE' : 'STANDBY'}
          </span>
          <span className={`badge ${health?.kafkaConnected ? 'badge-ok' : 'badge-warn'}`}>
            Kafka: {health?.kafkaConnected ? 'CONNECTED' : 'HTTP BRIDGE'}
          </span>
        </div>
      </header>

      <div className="tabs">
        <button className={`tab-btn ${tab === 'vision' ? 'active' : ''}`} onClick={() => setTab('vision')}>
          <Cpu size={15} style={{ marginRight: 6, verticalAlign: 'middle' }} />
          CV Distress Detection
        </button>
        <button className={`tab-btn ${tab === 'lidar' ? 'active' : ''}`} onClick={() => setTab('lidar')}>
          <Radar size={15} style={{ marginRight: 6, verticalAlign: 'middle' }} />
          LiDAR Depth (RANSAC + DBSCAN)
        </button>
        <button className={`tab-btn ${tab === 'pipeline' ? 'active' : ''}`} onClick={() => setTab('pipeline')}>
          <Activity size={15} style={{ marginRight: 6, verticalAlign: 'middle' }} />
          Kafka Pipeline &amp; Jobs ({jobs.length})
        </button>
      </div>

      {tab === 'vision' && (
        <div className="grid-2">
          <div className="card">
            <h3 style={{ marginTop: 0 }}>Road Frame Inference</h3>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                <Upload size={16} />
                <input
                  type="file"
                  accept="image/*"
                  onChange={(e) => {
                    const f = e.target.files?.[0] || null;
                    setSelectedFile(f);
                    setActiveJob(null);
                    if (f) setPreviewUrl(URL.createObjectURL(f));
                  }}
                />
              </label>

              <label style={{ fontSize: 13, color: 'var(--muted)' }}>
                Confidence Threshold: <strong>{conf.toFixed(2)}</strong>
                <input
                  type="range"
                  min="0.05"
                  max="0.90"
                  step="0.05"
                  value={conf}
                  onChange={(e) => setConf(parseFloat(e.target.value))}
                  style={{ width: '100%' }}
                />
              </label>

              <label style={{ fontSize: 13, display: 'flex', gap: 8, alignItems: 'center' }}>
                <input
                  type="checkbox"
                  checked={enhanceClahe}
                  onChange={(e) => setEnhanceClahe(e.target.checked)}
                />
                Apply CLAHE Asphalt Contrast Enhancement
              </label>

              <button className="btn-primary" disabled={!selectedFile || loading} onClick={handleAnalyze}>
                {loading ? 'Running Inference...' : 'Analyze Road Frame'}
              </button>

              {previewUrl && (
                <canvas
                  ref={canvasRef}
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)', marginTop: 8 }}
                />
              )}
            </div>
          </div>

          <div className="card">
            <h3 style={{ marginTop: 0 }}>
              <Layers size={16} style={{ marginRight: 6, verticalAlign: 'middle' }} />
              Telemetry &amp; Detections
            </h3>
            {!activeJob?.result ? (
              <p style={{ color: 'var(--muted)', fontSize: 14 }}>
                Upload a road image and run inference to inspect YOLOv8 detections, ResNet surface condition,
                LRU cache hits, QuadTree spatial clusters, and latency metrics.
              </p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 10 }}>
                  <div className="card" style={{ padding: 10 }}>
                    <div style={{ fontSize: 12, color: 'var(--muted)' }}>Backend / Latency</div>
                    <div style={{ fontWeight: 700 }}>
                      {activeJob.result.metrics?.backend.toUpperCase()} • {activeJob.result.metrics?.total_ms} ms
                    </div>
                  </div>
                  <div className="card" style={{ padding: 10 }}>
                    <div style={{ fontSize: 12, color: 'var(--muted)' }}>LRU Cache / QuadTree</div>
                    <div style={{ fontWeight: 700 }}>
                      {activeJob.result.metrics?.cache_hit ? 'HIT' : 'MISS'} •{' '}
                      {activeJob.result.metrics?.spatial_clusters} clusters
                    </div>
                  </div>
                </div>

                {activeJob.result.surface_condition && (
                  <div className="card" style={{ padding: 10 }}>
                    <div style={{ fontSize: 12, color: 'var(--muted)' }}>ResNet-18 Surface Condition</div>
                    <div style={{ fontWeight: 700 }}>
                      {activeJob.result.surface_condition.label} (
                      {(activeJob.result.surface_condition.confidence * 100).toFixed(1)}%)
                    </div>
                  </div>
                )}

                <table>
                  <thead>
                    <tr>
                      <th>Damage</th>
                      <th>Conf</th>
                      <th>Severity</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeJob.result.detections.map((d, i) => (
                      <tr key={i}>
                        <td>{d.class_name}</td>
                        <td>{(d.confidence * 100).toFixed(1)}%</td>
                        <td>
                          <span className={`badge ${d.severity === 'HIGH' || d.severity === 'CRITICAL' ? 'badge-err' : 'badge-warn'}`}>
                            {d.severity}
                          </span>
                        </td>
                      </tr>
                    ))}
                    {activeJob.result.detections.length === 0 && (
                      <tr>
                        <td colSpan={3} style={{ color: 'var(--muted)' }}>
                          No distress boxes above confidence {conf.toFixed(2)}.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'lidar' && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>3D LiDAR Road Plane (RANSAC) &amp; Pothole Clustering (DBSCAN)</h3>
          <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap', marginBottom: 16 }}>
            <label style={{ fontSize: 13 }}>
              Pothole 1 Depth: <strong>{d1} mm</strong>
              <input type="range" min="20" max="100" value={d1} onChange={(e) => setD1(Number(e.target.value))} />
            </label>
            <label style={{ fontSize: 13 }}>
              Pothole 2 Depth: <strong>{d2} mm</strong>
              <input type="range" min="20" max="100" value={d2} onChange={(e) => setD2(Number(e.target.value))} />
            </label>
            <button className="btn-primary" onClick={handleLidar} disabled={loading}>
              {loading ? 'Simulating...' : 'Run LiDAR Scan'}
            </button>
          </div>

          {lidarRes && (
            <table>
              <thead>
                <tr>
                  <th>Pothole ID</th>
                  <th>Measured Depth (mm)</th>
                  <th>Area (cm²)</th>
                  <th>Points</th>
                  <th>Severity</th>
                </tr>
              </thead>
              <tbody>
                {lidarRes.clusters.map((c) => (
                  <tr key={c.pothole_id}>
                    <td>#{c.pothole_id}</td>
                    <td>{c.depth_mm}</td>
                    <td>{c.area_cm2}</td>
                    <td>{c.point_count}</td>
                    <td>
                      <span className={`badge ${c.severity === 'HIGH' || c.severity === 'CRITICAL' ? 'badge-err' : 'badge-warn'}`}>
                        {c.severity}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {tab === 'pipeline' && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Distributed Kafka Inference Jobs</h3>
          <p style={{ color: 'var(--muted)', fontSize: 13 }}>
            Event Flow: <code>React UI</code> → <code>NestJS Gateway</code> →{' '}
            <code>Kafka (road.frames.raw)</code> → <code>Python CV Worker</code> →{' '}
            <code>Kafka (road.detections.completed)</code>
          </p>
          <table>
            <thead>
              <tr>
                <th>Job ID</th>
                <th>Filename</th>
                <th>Mode</th>
                <th>Status</th>
                <th>Detections</th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((j) => (
                <tr key={j.jobId}>
                  <td><code>{j.jobId.slice(0, 8)}</code></td>
                  <td>{j.filename}</td>
                  <td>{j.dispatchMode.toUpperCase()}</td>
                  <td>
                    <span className={`badge ${j.status === 'COMPLETED' ? 'badge-ok' : j.status === 'FAILED' ? 'badge-err' : 'badge-warn'}`}>
                      {j.status}
                    </span>
                  </td>
                  <td>{j.result?.detection_count ?? '-'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

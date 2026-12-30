import { Injectable, Logger, NotFoundException, OnModuleInit } from '@nestjs/common';
import { v4 as uuidv4 } from 'uuid';
import { KafkaService } from '../kafka/kafka.service';

export type JobStatus = 'QUEUED' | 'PROCESSING' | 'COMPLETED' | 'FAILED';

export interface InferenceJob {
  jobId: string;
  filename: string;
  status: JobStatus;
  dispatchMode: 'kafka' | 'http';
  createdAt: string;
  completedAt?: string;
  result?: Record<string, any>;
  error?: string;
}

@Injectable()
export class InferenceService implements OnModuleInit {
  private readonly logger = new Logger(InferenceService.name);
  private readonly cvEngineUrl = process.env.CV_ENGINE_URL || 'http://localhost:8000';
  private readonly jobs = new Map<string, InferenceJob>();

  constructor(private readonly kafkaService: KafkaService) {}

  onModuleInit(): void {
    this.kafkaService.onDetectionCompleted((event) => {
      const job = this.jobs.get(event.jobId);
      if (!job) return;
      job.status = event.status === 'FAILED' ? 'FAILED' : 'COMPLETED';
      job.completedAt = new Date().toISOString();
      job.result = event.status === 'FAILED' ? undefined : event;
      job.error = event.error;
      this.logger.log(`Kafka job ${job.jobId} finished with status ${job.status}`);
    });
  }

  async submitFrame(
    file: Express.Multer.File,
    conf = 0.25,
    enhanceClahe = false,
  ): Promise<InferenceJob> {
    const jobId = uuidv4();
    const job: InferenceJob = {
      jobId,
      filename: file.originalname,
      status: 'QUEUED',
      dispatchMode: this.kafkaService.isConnected() ? 'kafka' : 'http',
      createdAt: new Date().toISOString(),
    };
    this.jobs.set(jobId, job);

    // 1. Distributed event-driven mode via Apache Kafka
    if (this.kafkaService.isConnected()) {
      await this.kafkaService.publishRawFrame({
        jobId,
        filename: file.originalname,
        conf,
        enhanceClahe,
        imageBase64: file.buffer.toString('base64'),
      });
      return job;
    }

    // 2. Direct HTTP microservice bridge to FastAPI CV Engine
    job.status = 'PROCESSING';
    try {
      const form = new FormData();
      const blob = new Blob([new Uint8Array(file.buffer)], { type: file.mimetype || 'image/png' });
      form.append('file', blob, file.originalname);
      form.append('conf', String(conf));
      form.append('enhance_clahe', String(enhanceClahe));

      const res = await fetch(`${this.cvEngineUrl}/v1/detect`, {
        method: 'POST',
        body: form,
      });
      if (!res.ok) {
        throw new Error(`CV Engine returned HTTP ${res.status}`);
      }
      job.result = await res.json();
      job.status = 'COMPLETED';
      job.completedAt = new Date().toISOString();
    } catch (err) {
      job.status = 'FAILED';
      job.error = (err as Error).message;
      job.completedAt = new Date().toISOString();
    }

    return job;
  }

  async runLidarSimulation(pothole1DepthMm: number, pothole2DepthMm: number): Promise<Record<string, any>> {
    const res = await fetch(`${this.cvEngineUrl}/v1/lidar-sim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        pothole1_depth_mm: pothole1DepthMm,
        pothole2_depth_mm: pothole2DepthMm,
      }),
    });
    if (!res.ok) {
      throw new Error(`CV Engine LiDAR simulation failed (${res.status})`);
    }
    return res.json();
  }

  getJob(jobId: string): InferenceJob {
    const job = this.jobs.get(jobId);
    if (!job) {
      throw new NotFoundException(`Job ${jobId} not found`);
    }
    return job;
  }

  listJobs(limit = 20): InferenceJob[] {
    return Array.from(this.jobs.values()).reverse().slice(0, limit);
  }
}

import { Test, TestingModule } from '@nestjs/testing';
import { InferenceService } from './inference.service';
import { KafkaService } from '../kafka/kafka.service';

describe('InferenceService', () => {
  let service: InferenceService;
  let kafkaMock: Partial<KafkaService>;
  let completedCb: ((event: Record<string, any>) => void) | null = null;

  beforeEach(async () => {
    completedCb = null;
    kafkaMock = {
      isConnected: jest.fn().mockReturnValue(true),
      publishRawFrame: jest.fn().mockResolvedValue(true),
      onDetectionCompleted: jest.fn((cb) => {
        completedCb = cb;
      }),
    };

    const module: TestingModule = await Test.createTestingModule({
      providers: [
        InferenceService,
        { provide: KafkaService, useValue: kafkaMock },
      ],
    }).compile();

    service = module.get<InferenceService>(InferenceService);
    service.onModuleInit();
  });

  it('dispatches frame to Kafka and updates job on completion event', async () => {
    const fakeFile = {
      originalname: 'road_01.jpg',
      mimetype: 'image/jpeg',
      buffer: Buffer.from('fake-image-bytes'),
    } as Express.Multer.File;

    const job = await service.submitFrame(fakeFile, 0.3, true);
    expect(job.status).toBe('QUEUED');
    expect(job.dispatchMode).toBe('kafka');
    expect(kafkaMock.publishRawFrame).toHaveBeenCalledTimes(1);

    // Simulate Kafka consumer receiving completed event
    completedCb?.({
      jobId: job.jobId,
      status: 'COMPLETED',
      detection_count: 2,
      detections: [],
    });

    const updated = service.getJob(job.jobId);
    expect(updated.status).toBe('COMPLETED');
    expect(updated.result?.detection_count).toBe(2);
  });
});

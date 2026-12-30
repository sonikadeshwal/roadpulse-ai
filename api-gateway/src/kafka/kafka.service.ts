import { Injectable, Logger, OnModuleDestroy, OnModuleInit } from '@nestjs/common';
import { Consumer, Kafka, Producer } from 'kafkajs';

export type DetectionCompletedHandler = (event: Record<string, any>) => void;

@Injectable()
export class KafkaService implements OnModuleInit, OnModuleDestroy {
  private readonly logger = new Logger(KafkaService.name);
  private readonly brokers = (process.env.KAFKA_BROKERS || '').split(',').filter(Boolean);
  private readonly rawTopic = process.env.KAFKA_RAW_TOPIC || 'road.frames.raw';
  private readonly resultTopic = process.env.KAFKA_RESULT_TOPIC || 'road.detections.completed';

  private kafka: Kafka | null = null;
  private producer: Producer | null = null;
  private consumer: Consumer | null = null;
  private connected = false;
  private handlers: DetectionCompletedHandler[] = [];

  async onModuleInit(): Promise<void> {
    if (this.brokers.length === 0) {
      this.logger.warn('KAFKA_BROKERS not set; running in HTTP direct-bridge mode.');
      return;
    }

    try {
      this.kafka = new Kafka({
        clientId: 'roadpulse-api-gateway',
        brokers: this.brokers,
        retry: { retries: 3 },
      });
      this.producer = this.kafka.producer();
      this.consumer = this.kafka.consumer({ groupId: 'api-gateway-results' });

      await this.producer.connect();
      await this.consumer.connect();
      await this.consumer.subscribe({ topic: this.resultTopic, fromBeginning: false });

      await this.consumer.run({
        eachMessage: async ({ message }) => {
          if (!message.value) return;
          try {
            const payload = JSON.parse(message.value.toString('utf-8'));
            for (const handler of this.handlers) {
              handler(payload);
            }
          } catch (err) {
            this.logger.error('Failed to parse Kafka result message', err);
          }
        },
      });

      this.connected = true;
      this.logger.log(`Connected to Kafka brokers: ${this.brokers.join(', ')}`);
    } catch (err) {
      this.logger.warn(`Kafka unavailable (${(err as Error).message}); falling back to HTTP bridge.`);
      this.connected = false;
    }
  }

  async onModuleDestroy(): Promise<void> {
    await this.consumer?.disconnect().catch(() => undefined);
    await this.producer?.disconnect().catch(() => undefined);
  }

  isConnected(): boolean {
    return this.connected;
  }

  onDetectionCompleted(handler: DetectionCompletedHandler): void {
    this.handlers.push(handler);
  }

  async publishRawFrame(payload: Record<string, any>): Promise<boolean> {
    if (!this.connected || !this.producer) {
      return false;
    }
    await this.producer.send({
      topic: this.rawTopic,
      messages: [{ key: payload.jobId, value: JSON.stringify(payload) }],
    });
    return true;
  }
}

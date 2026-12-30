import { Module } from '@nestjs/common';
import { KafkaModule } from './kafka/kafka.module';
import { InferenceModule } from './inference/inference.module';
import { HealthModule } from './health/health.module';

@Module({
  imports: [KafkaModule, InferenceModule, HealthModule],
})
export class AppModule {}

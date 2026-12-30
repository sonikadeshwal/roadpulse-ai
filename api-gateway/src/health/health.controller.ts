import { Controller, Get } from '@nestjs/common';
import { KafkaService } from '../kafka/kafka.service';

@Controller('api/v1/health')
export class HealthController {
  private readonly cvEngineUrl = process.env.CV_ENGINE_URL || 'http://localhost:8000';

  constructor(private readonly kafkaService: KafkaService) {}

  @Get()
  async getHealth() {
    let cvHealth: Record<string, any> = { status: 'unreachable' };
    try {
      const res = await fetch(`${this.cvEngineUrl}/health`);
      if (res.ok) {
        cvHealth = await res.json();
      }
    } catch {
      // CV engine offline
    }

    return {
      status: 'ok',
      service: 'api-gateway',
      kafkaConnected: this.kafkaService.isConnected(),
      cvEngine: cvHealth,
      timestamp: new Date().toISOString(),
    };
  }
}

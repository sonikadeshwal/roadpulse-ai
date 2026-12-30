import {
  BadRequestException,
  Body,
  Controller,
  Get,
  Param,
  Post,
  UploadedFile,
  UseInterceptors,
} from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import { InferenceService } from './inference.service';

@Controller('api/v1/inference')
export class InferenceController {
  constructor(private readonly inferenceService: InferenceService) {}

  @Post('analyze')
  @UseInterceptors(FileInterceptor('file'))
  async analyzeFrame(
    @UploadedFile() file: Express.Multer.File,
    @Body('conf') conf?: string,
    @Body('enhanceClahe') enhanceClahe?: string,
  ) {
    if (!file) {
      throw new BadRequestException('Image file is required');
    }
    const parsedConf = conf ? parseFloat(conf) : 0.25;
    const parsedClahe = enhanceClahe === 'true';
    return this.inferenceService.submitFrame(file, parsedConf, parsedClahe);
  }

  @Post('lidar-sim')
  async lidarSim(
    @Body() body: { pothole1_depth_mm?: number; pothole2_depth_mm?: number },
  ) {
    const d1 = Number(body?.pothole1_depth_mm ?? 60);
    const d2 = Number(body?.pothole2_depth_mm ?? 30);
    return this.inferenceService.runLidarSimulation(d1, d2);
  }

  @Get('jobs')
  listJobs() {
    return this.inferenceService.listJobs();
  }

  @Get('jobs/:id')
  getJob(@Param('id') id: string) {
    return this.inferenceService.getJob(id);
  }
}

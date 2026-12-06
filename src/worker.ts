import { stitchPanorama, type RawImageData, type StitchOptions } from './stitcher';

interface WorkerRequest {
  images: RawImageData[];
  options: StitchOptions;
}

self.onmessage = (e: MessageEvent<WorkerRequest>) => {
  try {
    const result = stitchPanorama(e.data.images, e.data.options, (progress) => {
      self.postMessage({ type: 'progress', progress });
    });
    self.postMessage(
      { type: 'done', result },
      { transfer: [result.data.buffer] },
    );
  } catch (err) {
    self.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};

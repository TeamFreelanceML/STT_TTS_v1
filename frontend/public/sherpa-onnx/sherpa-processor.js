/**
 * sherpa-processor.js - High-Performance Circular Audio Pipe
 * 
 * Optimized for Zero-Latency real-time STT.
 * Uses SharedArrayBuffer for zero-copy transfers when available,
 * falls back to message-passing on older browsers or non-HTTPS.
 */

class SherpaProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    // Shared state for circular buffer synchronization
    this.sharedBuffer = options?.processorOptions?.sharedBuffer;
    this.sharedState = options?.processorOptions?.sharedState; // Int32Array: [writePtr, readPtr, bufferSize]
    
    this.isSharedMode = !!(this.sharedBuffer && this.sharedState);
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;

    const channelData = input[0];

    if (this.isSharedMode) {
      // ZERO-COPY MODE: Write into circular buffer
      this.writeToSharedBuffer(channelData);
    } else {
      // FALLBACK MODE: Standard cloning (faster coding, slightly slower runtime)
      this.port.postMessage({
        samples: channelData,
        sampleRate: sampleRate
      });
    }

    return true;
  }

  writeToSharedBuffer(samples) {
    const writePtr = Atomics.load(this.sharedState, 0);
    const bufferSize = this.sharedState[2];
    const view = new Float32Array(this.sharedBuffer);

    for (let i = 0; i < samples.length; i++) {
      view[(writePtr + i) % bufferSize] = samples[i];
    }

    // Atomic increment of write pointer
    Atomics.add(this.sharedState, 0, samples.length);
    
    // Notify Main Thread that data is ready
    Atomics.notify(this.sharedState, 0); 
  }
}

registerProcessor("sherpa-processor", SherpaProcessor);

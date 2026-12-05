/**
 * AudioWorklet that turns the meeting's audio graph output into the exact PCM
 * format the backend expects: 16 kHz, mono, signed 16-bit little-endian.
 *
 * Normally the capture AudioContext is already constructed at 16 kHz, so Chrome
 * has done the resampling and `ratio` is 1 - this processor is then just a
 * float-to-int16 converter with buffering. When the context cannot be forced to
 * 16 kHz, `ratio` is greater than 1 and each output sample becomes the mean of
 * the input samples under it. A box average is a crude low-pass, but it is a
 * real one, which matters: decimating 48 kHz by simply dropping samples folds
 * everything above 8 kHz back down into the speech band as aliasing noise, and
 * the recogniser hears it as consonants that were never spoken.
 */

const DEFAULT_CHUNK_SAMPLES = 1024; // 64 ms at 16 kHz

class PCMDownsampler extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetRate = opts.targetRate || 16000;
    // `sampleRate` is a global in AudioWorkletGlobalScope.
    this.ratio = sampleRate / this.targetRate;
    this.chunkSamples = opts.chunkSamples || DEFAULT_CHUNK_SAMPLES;

    this.out = new Int16Array(this.chunkSamples);
    this.outIndex = 0;

    // Input samples not yet consumed, plus a fractional read cursor into them.
    this.carry = new Float32Array(0);
    this.cursor = 0;

    this.closed = false;
    this.port.onmessage = (event) => {
      if (event.data === 'flush') this.flush();
      if (event.data === 'close') this.closed = true;
    };
  }

  /** Average the input channels down to one. */
  static downmix(input) {
    const channels = input.length;
    if (channels === 1) return input[0];
    const frames = input[0].length;
    const mono = new Float32Array(frames);
    for (let c = 0; c < channels; c += 1) {
      const chan = input[c];
      for (let i = 0; i < frames; i += 1) mono[i] += chan[i];
    }
    for (let i = 0; i < frames; i += 1) mono[i] /= channels;
    return mono;
  }

  flush() {
    if (this.outIndex === 0) return;
    const slice = this.out.slice(0, this.outIndex);
    this.port.postMessage(slice.buffer, [slice.buffer]);
    this.outIndex = 0;
  }

  emit(sample) {
    // Clamp before scaling: values slightly outside [-1, 1] are normal after
    // mixing and would wrap to the opposite sign as int16.
    const clamped = sample < -1 ? -1 : sample > 1 ? 1 : sample;
    this.out[this.outIndex] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    this.outIndex += 1;
    if (this.outIndex >= this.chunkSamples) this.flush();
  }

  process(inputs) {
    if (this.closed) return false;

    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      // No input connected yet. Stay alive; the stream may still arrive.
      return true;
    }

    const mono = PCMDownsampler.downmix(input);

    // Prepend whatever did not fit into a whole output sample last time.
    let buffer;
    if (this.carry.length > 0) {
      buffer = new Float32Array(this.carry.length + mono.length);
      buffer.set(this.carry, 0);
      buffer.set(mono, this.carry.length);
    } else {
      buffer = mono;
    }

    if (this.ratio === 1) {
      for (let i = 0; i < buffer.length; i += 1) this.emit(buffer[i]);
      this.carry = new Float32Array(0);
      this.cursor = 0;
      return true;
    }

    let pos = this.cursor;
    while (pos + this.ratio <= buffer.length) {
      const start = Math.floor(pos);
      const end = Math.min(buffer.length, Math.ceil(pos + this.ratio));
      let sum = 0;
      for (let i = start; i < end; i += 1) sum += buffer[i];
      this.emit(sum / Math.max(1, end - start));
      pos += this.ratio;
    }

    // Keep the tail that a future output sample will still need.
    const keepFrom = Math.floor(pos);
    this.carry = buffer.slice(keepFrom);
    this.cursor = pos - keepFrom;
    return true;
  }
}

registerProcessor('pcm-downsampler', PCMDownsampler);

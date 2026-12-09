class PcmSender extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.target = opts.targetRate || 16000;
    this.chunk = opts.chunkSamples || 1600;
    this.ratio = sampleRate / this.target;
    this.queue = new Float32Array(0);
    this.offset = 0;
  }

  append(data) {
    const merged = new Float32Array(this.queue.length + data.length);
    merged.set(this.queue);
    merged.set(data, this.queue.length);
    this.queue = merged;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    this.append(input[0]);
    const need = Math.ceil(this.offset + this.chunk * this.ratio) + 1;
    while (this.queue.length >= need) {
      const out = new Int16Array(this.chunk);
      let peak = 0;
      for (let k = 0; k < this.chunk; k++) {
        const pos = this.offset + k * this.ratio;
        const i = Math.floor(pos);
        const frac = pos - i;
        const v = this.queue[i] * (1 - frac) + this.queue[i + 1] * frac;
        const c = Math.max(-1, Math.min(1, v));
        peak = Math.max(peak, Math.abs(c));
        out[k] = c < 0 ? c * 32768 : c * 32767;
      }
      const end = this.offset + this.chunk * this.ratio;
      const drop = Math.floor(end);
      this.offset = end - drop;
      this.queue = this.queue.slice(drop);
      this.port.postMessage({ pcm: out.buffer, peak }, [out.buffer]);
    }
    return true;
  }
}

registerProcessor("pcm-sender", PcmSender);

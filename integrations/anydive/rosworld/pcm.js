class PCM extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Int16Array(960);
    this.n = 0;
  }
  process(inputs) {
    const audio = inputs[0][0];
    if (audio)
      for (const v of audio) {
        this.buf[this.n++] = Math.max(-32768, Math.min(32767, v * 32768));
        if (this.n === this.buf.length) {
          this.port.postMessage(this.buf.buffer, [this.buf.buffer]);
          this.buf = new Int16Array(960);
          this.n = 0;
        }
      }
    return true;
  }
}
registerProcessor("pcm", PCM);

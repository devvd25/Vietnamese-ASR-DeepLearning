export function downmixChannels(channels) {
  if (!channels.length) return new Float32Array();
  const mono = new Float32Array(channels[0].length);
  for (const channel of channels) {
    for (let index = 0; index < mono.length; index += 1) {
      mono[index] += channel[index] / channels.length;
    }
  }
  return mono;
}

export function downsampleBuffer(samples, inputRate, targetRate = 16000) {
  if (!samples || !samples.length) return new Float32Array();
  if (!inputRate || inputRate <= targetRate) {
    return new Float32Array(samples);
  }
  const ratio = inputRate / targetRate;
  const outputLength = Math.max(1, Math.floor(samples.length / ratio));
  const result = new Float32Array(outputLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.min(
      samples.length,
      Math.round((offsetResult + 1) * ratio),
    );
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i += 1) {
      accum += samples[i];
      count += 1;
    }
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult += 1;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

if (typeof AudioWorkletProcessor !== "undefined" && typeof registerProcessor === "function") {
  class PcmCaptureProcessor extends AudioWorkletProcessor {
    process(inputs, outputs) {
      const inputChannels = inputs[0] || [];
      const outputChannels = outputs[0] || [];
      for (let index = 0; index < outputChannels.length; index += 1) {
        const source = inputChannels[index] || inputChannels[0];
        if (source) outputChannels[index].set(source);
        else outputChannels[index].fill(0);
      }
      if (inputChannels.length) {
        const mono = downmixChannels(inputChannels);
        const currentRate = typeof sampleRate === "number" ? sampleRate : 48000;
        const pcm16k = downsampleBuffer(mono, currentRate, 16000);
        this.port.postMessage(pcm16k.buffer, [pcm16k.buffer]);
      }
      return true;
    }
  }

  registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
}

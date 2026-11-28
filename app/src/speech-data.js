/** Pure helpers for dictation: WAV encoding and transcription errors. */

/** Stop a little before the server's two-minute limit. */
export const MAX_RECORDING_SECONDS = 115;
/** 16 kHz mono PCM16 keeps two minutes under the 5 MiB upload limit. */
export const TARGET_SAMPLE_RATE = 16000;

/** Average neighbouring samples to reach the target rate (simple, enough for speech). */
export function downsample(samples, inputRate, targetRate = TARGET_SAMPLE_RATE) {
  if (!(inputRate > 0) || inputRate <= targetRate) return Float32Array.from(samples);
  const ratio = inputRate / targetRate;
  const length = Math.floor(samples.length / ratio);
  const result = new Float32Array(length);
  for (let index = 0; index < length; index += 1) {
    const start = Math.floor(index * ratio);
    const end = Math.min(samples.length, Math.floor((index + 1) * ratio));
    let sum = 0;
    for (let position = start; position < end; position += 1) sum += samples[position];
    result[index] = end > start ? sum / (end - start) : 0;
  }
  return result;
}

/** Join recorded Float32Array chunks into one array. */
export function joinChunks(chunks) {
  const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const joined = new Float32Array(total);
  let offset = 0;
  chunks.forEach((chunk) => { joined.set(chunk, offset); offset += chunk.length; });
  return joined;
}

/** Encode mono Float32 samples (-1..1) as a complete 16-bit PCM WAV file. */
export function encodeWav(samples, sampleRate = TARGET_SAMPLE_RATE) {
  const dataBytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const text = (offset, value) => { for (let i = 0; i < value.length; i += 1) view.setUint8(offset + i, value.charCodeAt(i)); };
  text(0, 'RIFF'); view.setUint32(4, 36 + dataBytes, true); text(8, 'WAVE');
  text(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, dataBytes, true);
  for (let index = 0; index < samples.length; index += 1) {
    const value = Math.max(-1, Math.min(1, samples[index]));
    view.setInt16(44 + index * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true);
  }
  return new Uint8Array(buffer);
}

/** Put the transcript in the message box: replace an empty box, otherwise append. */
export function mergeTranscript(current, transcript) {
  const before = typeof current === 'string' ? current.trimEnd() : '';
  const added = typeof transcript === 'string' ? transcript.trim() : '';
  if (!added) return before;
  return before ? `${before} ${added}` : added;
}

/** Explain a failed transcription. Only the server's own short 422 messages are shown. */
export function speechErrorMessage(status, detail) {
  if (status === 422 && typeof detail === 'string' && detail.length <= 200) return detail;
  if (status === 413) return 'The recording is too long. Record up to two minutes.';
  if (status === 415 || status === 422) return 'The recording couldn’t be read. Please record your request again.';
  if (status === 401) return 'Your session has expired. Please sign in again.';
  if (status === 503) return 'Speech recognition is unavailable right now. You can still type your message.';
  return 'Your recording couldn’t be transcribed. You can try again or type your message.';
}

/** Explain a refused or failed microphone request (getUserMedia errors). */
export function microphoneErrorMessage(error) {
  if (error?.name === 'NotAllowedError' || error?.name === 'SecurityError') return 'Microphone access was refused in your browser. Allow it to dictate, or type your message.';
  if (error?.name === 'NotFoundError') return 'No microphone was found. You can type your message instead.';
  return 'The microphone couldn’t start. You can type your message instead.';
}

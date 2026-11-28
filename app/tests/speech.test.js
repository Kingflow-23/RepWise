import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  downsample, encodeWav, joinChunks, mergeTranscript, microphoneErrorMessage, speechErrorMessage,
} from '../src/speech-data.js';
import { request } from '../src/api.js';

test('a WAV file has the header the server checks (PCM16, mono, sample rate, size)', () => {
  const wav = encodeWav(Float32Array.from([0, 0.5, -0.5, 1, -1, 2]), 16000);
  const view = new DataView(wav.buffer);
  const text = (offset) => String.fromCharCode(...wav.slice(offset, offset + 4));
  assert.equal(text(0), 'RIFF'); assert.equal(text(8), 'WAVE'); assert.equal(text(12), 'fmt '); assert.equal(text(36), 'data');
  assert.equal(view.getUint16(20, true), 1); // PCM
  assert.equal(view.getUint16(22, true), 1); // mono
  assert.equal(view.getUint32(24, true), 16000);
  assert.equal(view.getUint16(34, true), 16); // 16-bit
  assert.equal(view.getUint32(40, true), 12); // 6 samples × 2 bytes
  assert.equal(wav.length, 44 + 12);
  assert.deepEqual([0, 1, 2, 3, 4, 5].map((i) => view.getInt16(44 + i * 2, true)), [0, 16383, -16384, 32767, -32768, 32767]);
});

test('48 kHz audio is reduced to 16 kHz and chunks are joined in order', () => {
  const joined = joinChunks([Float32Array.from([1, 1, 1]), Float32Array.from([0, 0, 0])]);
  assert.deepEqual([...joined], [1, 1, 1, 0, 0, 0]);
  assert.deepEqual([...downsample(joined, 48000, 16000)], [1, 0]);
  assert.equal(downsample(Float32Array.from([0.5]), 16000).length, 1);
});

test('two minutes at 16 kHz stay under the 5 MiB upload limit', () => {
  assert.ok(44 + 115 * 16000 * 2 < 5 * 1024 * 1024);
});

test('the transcript fills an empty box or is appended for editing', () => {
  assert.equal(mergeTranscript('', ' Find a gym near me '), 'Find a gym near me');
  assert.equal(mergeTranscript('I missed Monday.  ', 'Reorganise my week'), 'I missed Monday. Reorganise my week');
  assert.equal(mergeTranscript('Keep this', '  '), 'Keep this');
});

test('errors are explained; only short 422 messages from the server are shown', () => {
  assert.equal(speechErrorMessage(422, 'No speech was detected. Please record your request again.'), 'No speech was detected. Please record your request again.');
  assert.match(speechErrorMessage(422, { code: 'x' }), /couldn’t be read/);
  assert.match(speechErrorMessage(503, 'faster-whisper failed at C:\\models'), /unavailable/);
  assert.match(speechErrorMessage(413), /two minutes/);
  assert.match(microphoneErrorMessage({ name: 'NotAllowedError' }), /refused/);
  assert.match(microphoneErrorMessage({ name: 'NotFoundError' }), /No microphone/);
});

test('a recording is sent as raw WAV bytes, not JSON', async (t) => {
  let sent;
  t.mock.method(globalThis, 'fetch', async (_url, options) => { sent = options; return Response.json({ text: 'hello' }); });
  const wav = encodeWav(Float32Array.from([0]), 16000);
  assert.deepEqual(await request('/speech/transcribe', { method: 'POST', rawBody: wav, contentType: 'audio/wav' }), { text: 'hello' });
  assert.equal(sent.headers['Content-Type'], 'audio/wav');
  assert.equal(sent.body, wav);
});

test('a string error detail reaches the caller', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: 'No speech was detected. Please record your request again.' }, { status: 422 }));
  await assert.rejects(request('/speech/transcribe', { method: 'POST', rawBody: new Uint8Array(1), contentType: 'audio/wav' }), (error) => error.detail.startsWith('No speech'));
});

import { authenticatedRequest, onSessionChange } from './auth.js';
import {
  MAX_RECORDING_SECONDS, TARGET_SAMPLE_RATE, downsample, encodeWav, joinChunks, mergeTranscript,
  microphoneErrorMessage, speechErrorMessage,
} from './speech-data.js';

/**
 * Record from the microphone as raw samples (Web Audio), so the browser can
 * build the PCM16 WAV the server expects. Nothing is sent until stop().
 */
async function startRecording() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  const context = new AudioContextClass();
  const source = context.createMediaStreamSource(stream);
  // ScriptProcessorNode is deprecated but works everywhere without a separate worklet file.
  const processor = context.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  processor.onaudioprocess = (event) => { chunks.push(new Float32Array(event.inputBuffer.getChannelData(0))); };
  source.connect(processor); processor.connect(context.destination);
  const release = () => {
    processor.disconnect(); source.disconnect();
    stream.getTracks().forEach((track) => track.stop());
    context.close().catch(() => {});
  };
  return {
    stop() {
      release();
      return encodeWav(downsample(joinChunks(chunks), context.sampleRate, TARGET_SAMPLE_RATE), Math.min(context.sampleRate, TARGET_SAMPLE_RATE));
    },
    cancel: release,
  };
}

/** The "Dictate" button: record, transcribe, and put the text in the message box to edit. */
// Only one dictation can use the microphone at a time across the page.
let microphoneInUse = false;

export function initializeDictation({
  buttonId = 'assistant-dictate', inputId = 'assistant-message', statusId = 'assistant-dictation-status',
  errorId = 'assistant-error', nextStep = 'Check the text, edit it if needed, then press Send.',
} = {}) {
  const button = document.getElementById(buttonId);
  const input = document.getElementById(inputId);
  const status = document.getElementById(statusId);
  const error = document.getElementById(errorId);
  let account = null;
  let recording = null;
  let state = 'idle';
  let timer;
  let started = 0;
  let revision = 0;

  const supported = Boolean(navigator.mediaDevices?.getUserMedia && (window.AudioContext || window.webkitAudioContext));
  button.hidden = !supported;

  function showError(message) {
    error.textContent = message; error.hidden = !message;
    if (message) error.focus({ preventScroll: true });
  }
  function setState(value) {
    state = value;
    button.textContent = value === 'recording' ? 'Stop and transcribe' : value === 'transcribing' ? 'Transcribing…' : 'Dictate';
    button.setAttribute('aria-pressed', String(value === 'recording'));
    button.disabled = value === 'transcribing';
    if (value === 'idle') { clearInterval(timer); status.textContent = ''; }
  }

  async function finish() {
    clearInterval(timer);
    const current = revision;
    const wav = recording.stop(); recording = null; microphoneInUse = false;
    setState('transcribing'); status.textContent = 'Transcribing your recording… It is not saved.';
    try {
      const result = await authenticatedRequest('/speech/transcribe', { method: 'POST', rawBody: new Blob([wav], { type: 'audio/wav' }), contentType: 'audio/wav', timeout: 120000 });
      if (current !== revision) return;
      if (typeof result?.text !== 'string') throw new Error('unexpected');
      input.value = mergeTranscript(input.value, result.text).slice(0, Number(input.maxLength) || 1000);
      input.dispatchEvent(new Event('input', { bubbles: true }));
      setState('idle');
      status.textContent = nextStep;
      input.focus();
    } catch (failure) {
      if (current !== revision) return;
      setState('idle');
      showError(failure.name === 'ApiError' ? speechErrorMessage(failure.status, failure.detail) : speechErrorMessage(0));
    }
  }

  button.addEventListener('click', async () => {
    if (!account) return;
    if (state === 'recording') { finish(); return; }
    // Not while a message is being sent: the box is locked then.
    if (state !== 'idle' || input.matches(':disabled')) return;
    showError(''); status.textContent = '';
    if (microphoneInUse) { showError('Another dictation is already recording. Stop it first.'); return; }
    const current = revision;
    microphoneInUse = true;
    try { recording = await startRecording(); }
    catch (failure) { microphoneInUse = false; if (current === revision) showError(microphoneErrorMessage(failure)); return; }
    if (current !== revision) { recording.cancel(); recording = null; microphoneInUse = false; return; }
    setState('recording'); started = Date.now();
    const tick = () => {
      const seconds = Math.floor((Date.now() - started) / 1000);
      status.textContent = `Recording… ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')} (up to 2 minutes). Press the button again to stop.`;
      if (seconds >= MAX_RECORDING_SECONDS && state === 'recording') finish();
    };
    tick(); timer = setInterval(tick, 500);
  });

  onSessionChange((session) => {
    // Never keep the microphone open across accounts or after signing out.
    revision += 1; account = session;
    if (recording) { recording.cancel(); recording = null; microphoneInUse = false; }
    setState('idle');
  });
}

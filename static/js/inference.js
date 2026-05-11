/**
 * ─── VoiceScreen — In-Browser Inference Engine (Full) ───────────────────
 * Replicates librosa.feature.melspectrogram + torch model execution.
 */

const INFERENCE_CONFIG = {
    modelPath: '/static/models/parkinsons_model.onnx',
    filterPath: '/static/models/mel_filters.json',
    sampleRate: 22050,
    n_fft: 1024,
    hop_length: 256,
    n_mels: 64,
    max_frames: 128
};

let onnxSession = null;
let melFilters = null;

/**
 * Initialize model and filters
 */
async function initModel() {
    if (onnxSession && melFilters) return;
    try {
        console.log('🧠 Loading AI components...');
        const [session, filtersResp] = await Promise.all([
            ort.InferenceSession.create(INFERENCE_CONFIG.modelPath),
            fetch(INFERENCE_CONFIG.filterPath)
        ]);
        
        if (!filtersResp.ok) throw new Error(`Could not load Mel filters: ${filtersResp.statusText}`);
        
        onnxSession = session;
        melFilters = await filtersResp.json();
        console.log('✅ AI components loaded');
    } catch (e) {
        console.error('❌ Init failed:', e);
        throw e;
    }
}

/**
 * Main inference entry point
 */
async function runInference(audioBlob) {
    await initModel();

    // 1. Resample and get mono audio
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: INFERENCE_CONFIG.sampleRate });
    const arrayBuffer = await audioBlob.arrayBuffer();
    const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
    let signal = audioBuffer.getChannelData(0);
    signal = preprocessAudio(signal);

    // 2. Compute Mel Spectrogram
    const spectrogram = computeMelSpectrogram(signal);

    // 3. Tensor conversion (1, 1, 64, 128)
    const inputData = new Float32Array(1 * 1 * 64 * 128);
    for (let i = 0; i < 64; i++) {
        for (let j = 0; j < 128; j++) {
            inputData[i * 128 + j] = spectrogram[i][j];
        }
    }
    const inputTensor = new ort.Tensor('float32', inputData, [1, 1, 64, 128]);

    // 4. Run model
    const results = await onnxSession.run({ input: inputTensor });
    const logits = results.logits.data;
    const exp = logits.map(Math.exp);
    const sum = exp.reduce((a, b) => a + b);
    const probs = exp.map(x => x / sum);

    return {
        confidence_healthy: probs[0] * 100,
        confidence_parkinsons: probs[1] * 100,
        label: probs[1] > 0.60 ? 'parkinsons' : 'healthy',
        attention_weights: Array.from(results.attention_weights.data),
        spectrogram: spectrogram,
        duration: audioBuffer.duration.toFixed(1)
    };
}

/**
 * Audio Processing: STFT -> Mel Filter -> Log Scaling
 */
function computeMelSpectrogram(signal) {
    const { n_fft, hop_length, n_mels, max_frames } = INFERENCE_CONFIG;
    const n_freqs = n_fft / 2 + 1;
    
    // a. Create Window (Hanning)
    const window = new Float32Array(n_fft);
    for (let i = 0; i < n_fft; i++) window[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (n_fft - 1)));

    // b. STFT (Power Spectrogram)
    const powerSpec = [];
    for (let i = 0; i < max_frames; i++) {
        const start = i * hop_length;
        const frame = new Float32Array(n_fft);
        for (let j = 0; j < n_fft; j++) {
            frame[j] = (start + j < signal.length) ? signal[start + j] * window[j] : 0;
        }
        
        // Fast Fourier Transform
        const magnitudes = fftMagnitudes(frame);
        powerSpec.push(magnitudes.map(m => m * m));
    }

    // c. Apply Mel Filterbank (64 x n_freqs)
    const melSpec = Array.from({ length: n_mels }, () => new Float32Array(max_frames));
    for (let m = 0; m < n_mels; m++) {
        const filter = melFilters[m];
        for (let t = 0; t < max_frames; t++) {
            let sum = 0;
            for (let f = 0; f < n_freqs; f++) {
                sum += filter[f] * powerSpec[t][f];
            }
            // d. Log scaling (Natural log to match Python's np.log)
            melSpec[m][t] = Math.log(Math.max(1e-9, sum));
        }
    }

    // e. Normalization (Z-Score)
    let sum = 0, count = 0;
    for (let m = 0; m < n_mels; m++) {
        for (let t = 0; t < max_frames; t++) {
            sum += melSpec[m][t];
            count++;
        }
    }
    const mean = sum / count;
    let sqSum = 0;
    for (let m = 0; m < n_mels; m++) {
        for (let t = 0; t < max_frames; t++) {
            sqSum += Math.pow(melSpec[m][t] - mean, 2);
        }
    }
    const std = Math.sqrt(sqSum / count) + 1e-9;

    for (let m = 0; m < n_mels; m++) {
        for (let t = 0; t < max_frames; t++) {
            melSpec[m][t] = (melSpec[m][t] - mean) / std;
        }
    }

    return melSpec;
}

/**
 * Preprocessing: Noise Gating + VAD (Trim Silence)
 */
function preprocessAudio(signal) {
    // 1. Find absolute max for thresholding
    let maxVal = 0;
    for (let i = 0; i < signal.length; i++) {
        const abs = Math.abs(signal[i]);
        if (abs > maxVal) maxVal = abs;
    }

    if (maxVal === 0) return signal;

    // 2. Noise Gate: Zero out samples below 2% of max
    const gateThreshold = maxVal * 0.02;
    for (let i = 0; i < signal.length; i++) {
        if (Math.abs(signal[i]) < gateThreshold) signal[i] = 0;
    }

    // 3. VAD: Find first and last indices above threshold (25dB below max approx)
    const vadThreshold = maxVal * 0.056; // Approx -25dB
    let start = 0;
    while (start < signal.length && Math.abs(signal[start]) < vadThreshold) start++;
    
    let end = signal.length - 1;
    while (end > start && Math.abs(signal[end]) < vadThreshold) end--;

    // Return the trimmed slice
    return signal.slice(start, end + 1);
}

/**
 * Simple FFT implementation (Cooley-Tukey)
 * Returns magnitudes for first n_fft/2 + 1 bins
 */
function fftMagnitudes(real) {
    const n = real.length;
    const imag = new Float32Array(n).fill(0);
    
    // Bit-reversal permutation
    for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            [real[i], real[j]] = [real[j], real[i]];
            [imag[i], imag[j]] = [imag[j], imag[i]];
        }
    }

    // Butterfly computations
    for (let len = 2; len <= n; len <<= 1) {
        const ang = 2 * Math.PI / len;
        const wlen_r = Math.cos(ang);
        const wlen_i = -Math.sin(ang);
        for (let i = 0; i < n; i += len) {
            let w_r = 1, w_i = 0;
            for (let j = 0; j < len / 2; j++) {
                const u_r = real[i + j], u_i = imag[i + j];
                const v_r = real[i + j + len / 2] * w_r - imag[i + j + len / 2] * w_i;
                const v_i = real[i + j + len / 2] * w_i + imag[i + j + len / 2] * w_r;
                real[i + j] = u_r + v_r;
                imag[i + j] = u_i + v_i;
                real[i + j + len / 2] = u_r - v_r;
                imag[i + j + len / 2] = u_i - v_i;
                const next_w_r = w_r * wlen_r - w_i * wlen_i;
                w_i = w_r * wlen_i + w_i * wlen_r;
                w_r = next_w_r;
            }
        }
    }

    const mags = new Float32Array(n / 2 + 1);
    for (let i = 0; i <= n / 2; i++) {
        mags[i] = Math.sqrt(real[i] * real[i] + imag[i] * imag[i]);
    }
    return mags;
}

window.VoiceScreenAI = { runInference, initModel };

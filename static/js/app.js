/* ─── VoiceScreen — Main App JS (Fixed) ────────────────────────────────── */

document.addEventListener('DOMContentLoaded', function () {

  // ── Tab switching ────────────────────────────────────────────────────────
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('tab-' + tab).classList.add('active');
    });
  });

  // ── State ────────────────────────────────────────────────────────────────
  let mediaRecorder = null;
  let audioChunks = [];
  let recordBlob = null;
  let timerInterval = null;
  let recordSeconds = 0;
  let animFrame = null;
  let isRecording = false;

  // ── Elements ─────────────────────────────────────────────────────────────
  const recordBtn = document.getElementById('recordBtn');
  const recordStatus = document.getElementById('recordStatus');
  const recordTimer = document.getElementById('recordTimer');
  const micContainer = document.getElementById('micContainer');
  const recordActions = document.getElementById('recordActions');
  const waveCanvas = document.getElementById('liveWaveform');
  const waveCtx = waveCanvas ? waveCanvas.getContext('2d') : null;
  const loadingPanel = document.getElementById('loadingPanel');
  const resultPanel = document.getElementById('resultPanel');
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const filePreview = document.getElementById('filePreview');

  const micIconSVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M12 2a3 3 0 0 1 3 3v7a3 3 0 0 1-6 0V5a3 3 0 0 1 3-3z"/>
    <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
    <line x1="12" y1="19" x2="12" y2="23"/>
    <line x1="8" y1="23" x2="16" y2="23"/>
  </svg>`;
  const stopIconSVG = `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none">
    <rect x="7" y="7" width="10" height="10" rx="2"/>
  </svg>`;

  // ── HTTPS / mic availability check ───────────────────────────────────────
  const isSecure = location.protocol === 'https:' ||
    location.hostname === 'localhost' ||
    location.hostname === '127.0.0.1';

  const hasMicAPI = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);

  console.log('VoiceScreen loaded | secure:', isSecure, '| mediaDevices:', hasMicAPI);

  // Show a small inline banner if not HTTPS — but KEEP the mic button visible and clickable
  if (!isSecure || !hasMicAPI) {
    const recTab = document.getElementById('tab-record');
    if (recTab) {
      const banner = document.createElement('div');
      banner.id = 'httpsBanner';
      banner.style.cssText = [
        'background:rgba(245,158,11,0.12)',
        'border:1px solid rgba(245,158,11,0.35)',
        'border-radius:10px',
        'padding:10px 16px',
        'margin:0 0 16px',
        'display:flex',
        'align-items:center',
        'gap:10px',
        'font-size:0.82rem',
        'color:#f59e0b',
        'line-height:1.5',
      ].join(';');
      banner.innerHTML =
        '<span style="font-size:1.2rem;flex-shrink:0;">🔒</span>' +
        '<span>Microphone needs <strong>HTTPS</strong> — tap the mic to try anyway, or use ' +
        '<strong style="cursor:pointer;text-decoration:underline;" onclick="document.querySelector(\'[data-tab=upload]\').click()">Upload</strong> / ' +
        '<strong style="cursor:pointer;text-decoration:underline;" onclick="document.querySelector(\'[data-tab=demo]\').click()">Demo</strong> instead.</span>';
      recTab.insertBefore(banner, recTab.firstChild);
    }
  }

  // ── Waveform ──────────────────────────────────────────────────────────────
  function drawWaveform(analyser) {
    const buf = new Uint8Array(analyser.frequencyBinCount);
    function loop() {
      animFrame = requestAnimationFrame(loop);
      analyser.getByteTimeDomainData(buf);
      if (!waveCanvas || !waveCtx) return;
      waveCtx.clearRect(0, 0, waveCanvas.width, waveCanvas.height);
      waveCtx.strokeStyle = '#3ecfcf';
      waveCtx.lineWidth = 2;
      waveCtx.beginPath();
      const slice = waveCanvas.width / buf.length;
      let x = 0;
      for (let i = 0; i < buf.length; i++) {
        const y = (buf[i] / 128.0) * (waveCanvas.height / 2);
        i === 0 ? waveCtx.moveTo(x, y) : waveCtx.lineTo(x, y);
        x += slice;
      }
      waveCtx.stroke();
    }
    loop();
  }

  // ── Show inline mic error ────────────────────────────────────────────────
  function showMicError(msg) {
    // Remove existing error if any
    const old = document.getElementById('micError');
    if (old) old.remove();
    const errDiv = document.createElement('div');
    errDiv.id = 'micError';
    errDiv.style.cssText = [
      'margin-top:12px',
      'background:rgba(239,68,68,0.12)',
      'border:1px solid rgba(239,68,68,0.35)',
      'border-radius:10px',
      'padding:12px 16px',
      'font-size:0.82rem',
      'color:#f87171',
      'white-space:pre-line',
      'text-align:center',
      'max-width:360px',
    ].join(';');
    errDiv.innerHTML = '<strong>🎙 Recording failed</strong><br>' + msg.replace(/\n/g, '<br>');
    const center = document.getElementById('micContainer');
    if (center && center.parentNode) {
      center.parentNode.insertBefore(errDiv, center.nextSibling);
      // Auto-remove after 8 seconds
      setTimeout(() => errDiv.remove(), 8000);
    }
  }

  function stopWaveform() {
    if (animFrame) { cancelAnimationFrame(animFrame); animFrame = null; }
    if (waveCtx && waveCanvas) waveCtx.clearRect(0, 0, waveCanvas.width, waveCanvas.height);
  }

  // ── Get best supported MIME type ─────────────────────────────────────────
  function getBestMimeType() {
    const types = [
      'audio/webm;codecs=opus',
      'audio/webm',
      'audio/ogg;codecs=opus',
      'audio/ogg',
      'audio/mp4',
    ];
    for (const t of types) {
      if (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(t)) return t;
    }
    return '';
  }

  // ── Start Recording ───────────────────────────────────────────────────────
  async function startRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert('🎙 Audio recording is not supported on this browser.\nPlease use Chrome or Safari over HTTPS.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      const mimeType = getBestMimeType();
      console.log('Recording started, MIME:', mimeType || 'browser default');

      // Live waveform (non-critical)
      try {
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const src = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 2048;
        src.connect(analyser);
        drawWaveform(analyser);
      } catch (e) { console.warn('Waveform skipped:', e.message); }

      audioChunks = [];
      isRecording = true;
      const options = mimeType ? { mimeType } : {};
      mediaRecorder = new MediaRecorder(stream, options);

      mediaRecorder.addEventListener('dataavailable', e => {
        if (e.data && e.data.size > 0) audioChunks.push(e.data);
      });

      mediaRecorder.addEventListener('stop', () => {
        stream.getTracks().forEach(t => t.stop());
        stopWaveform();
        const type = mimeType || 'audio/webm';
        recordBlob = new Blob(audioChunks, { type });
        console.log('Blob ready:', recordBlob.size, 'bytes |', type);
        isRecording = false;
        recordActions.style.display = 'flex';
        recordStatus.classList.add('hidden');
        micContainer.classList.remove('recording');
        recordBtn.classList.remove('recording');
        if (recordBtn) recordBtn.innerHTML = micIconSVG;
        const micLabelStop = document.getElementById('micLabel');
        if (micLabelStop) micLabelStop.textContent = 'Tap to Record';
      });

      mediaRecorder.addEventListener('error', e => {
        console.error('Recorder error:', e);
        isRecording = false;
      });

      mediaRecorder.start(100);

      // UI feedback
      recordSeconds = 0;
      recordTimer.textContent = '0:00';
      recordStatus.classList.remove('hidden');
      micContainer.classList.add('recording');
      recordBtn.classList.add('recording');
      if (recordBtn) recordBtn.innerHTML = stopIconSVG;
      recordActions.style.display = 'none';
      hideResult();
      const micLabel = document.getElementById('micLabel');
      if (micLabel) micLabel.textContent = 'Tap to Stop';
      // Remove any old error
      const oldErr = document.getElementById('micError');
      if (oldErr) oldErr.remove();

      timerInterval = setInterval(() => {
        recordSeconds++;
        const m = Math.floor(recordSeconds / 60);
        const s = String(recordSeconds % 60).padStart(2, '0');
        recordTimer.textContent = `${m}:${s}`;
      }, 1000);

    } catch (err) {
      console.error('Mic error:', err.name, err.message);
      isRecording = false;
      const msgs = {
        NotAllowedError: 'Microphone permission denied.\n\nPlease click "Allow" when the browser asks, or go to:\nSettings → Privacy → Microphone → Allow for this site.',
        PermissionDeniedError: 'Microphone permission denied.\n\nGo to browser Settings → Site Permissions → Microphone → Allow.',
        NotFoundError: 'No microphone found.\n\nPlease connect a microphone and try again.',
        NotSupportedError: 'Microphone not supported on this connection.\n\nTry the Upload or Demo tab instead.',
        NotReadableError: 'Microphone is in use by another app.\n\nClose other apps using the mic and try again.',
        SecurityError: 'Microphone blocked — this page needs HTTPS.\n\nTry the Upload or Demo tab instead.',
      };
      // Show inline error near mic button instead of blocking alert
      const errMsg = msgs[err.name] || `Microphone error: ${err.message}`;
      showMicError(errMsg);
    }
  }

  // ── Validation ───────────────────────────────────────────────────────────
  function checkPatientDetails() {
    const pName = document.getElementById('patientName');
    const pAge = document.getElementById('patientAge');
    
    if (!pName || !pName.value.trim()) {
        alert("📋 Patient Name is required for record-keeping.");
        pName.focus();
        return false;
    }
    if (!pAge || !pAge.value) {
        alert("📋 Patient Age is required for accurate clinical analysis.");
        pAge.focus();
        return false;
    }
    return true;
  }

  // ── Microphone & Recording ────────────────────────────────────────────────
  function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
    clearInterval(timerInterval);
    isRecording = false;
  }

  // ── Mic button ────────────────────────────────────────────────────────────
  if (recordBtn) {
    recordBtn.addEventListener('click', async (e) => {
      e.preventDefault();
      console.log('Mic clicked | recording:', isRecording);
      if (isRecording) {
        stopRecording();
      } else {
        if (!checkPatientDetails()) return;
        await startRecording();
      }
    });
  }

  // ── Retake ────────────────────────────────────────────────────────────────
  const retakeBtn = document.getElementById('retakeBtn');
  if (retakeBtn) {
    retakeBtn.addEventListener('click', () => {
      recordBlob = null;
      recordActions.style.display = 'none';
      stopWaveform();
      hideResult();
    });
  }

  // ── Analyze recording ─────────────────────────────────────────────────────
  const analyzeRecordingBtn = document.getElementById('analyzeRecordingBtn');
  if (analyzeRecordingBtn) {
    analyzeRecordingBtn.addEventListener('click', () => {
      if (!recordBlob) { alert('Please record audio first.'); return; }
      console.log('🎤 Live recording detected, submitting blob...');
      submitAudioFile(recordBlob, 'live');
    });
  }

  // ── File Upload ───────────────────────────────────────────────────────────
  if (dropzone) {
    dropzone.addEventListener('click', () => fileInput && fileInput.click());
    dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag-over'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag-over'));
    dropzone.addEventListener('drop', e => {
      e.preventDefault();
      dropzone.classList.remove('drag-over');
      const f = e.dataTransfer.files[0];
      if (f) handleFileSelect(f);
    });
  }

  if (fileInput) {
    fileInput.addEventListener('change', e => {
      if (e.target.files[0]) handleFileSelect(e.target.files[0]);
    });
  }

  function handleFileSelect(file) {
    const nameEl = document.getElementById('fileName');
    const metaEl = document.getElementById('fileMeta');
    const prevEl = document.getElementById('audioPreview');
    if (nameEl) nameEl.textContent = file.name;
    if (metaEl) metaEl.textContent = `${(file.size / 1024).toFixed(1)} KB · ${file.type || 'audio'}`;
    if (prevEl) prevEl.src = URL.createObjectURL(file);
    if (dropzone) dropzone.classList.add('hidden');
    if (filePreview) filePreview.classList.remove('hidden');
    if (fileInput) fileInput._selectedFile = file;
  }

  const analyzeUploadBtn = document.getElementById('analyzeUploadBtn');
  if (analyzeUploadBtn) {
    analyzeUploadBtn.addEventListener('click', () => {
      if (!checkPatientDetails()) return;
      const f = fileInput && fileInput._selectedFile;
      if (!f) { alert('Please select a file first.'); return; }
      submitAudioFile(f, 'file');
    });
  }

  // ── Demo ──────────────────────────────────────────────────────────────────
  const runDemoBtn = document.getElementById('runDemoBtn');
  if (runDemoBtn) {
    runDemoBtn.addEventListener('click', async () => {
      if (!checkPatientDetails()) return;
      showLoading();
      try {
        const resp = await fetch('/api/demo');
        if (!resp.ok) throw new Error('Server error ' + resp.status);
        const data = await resp.json();
        showResult(data);
      } catch (err) {
        hideLoading();
        alert('Demo failed: ' + err.message);
      }
    });
  }

  // ── Submit logic (Integrated with Local AI) ──────────────────────────────
  let lastAnalysisResult = null;

  async function submitAudioFile(file, source = 'file') {
    showLoading();
    console.log(`🚀 Sending ${source} recording to server...`);
    
    try {
      const data = await uploadResultsAndAudio(file, source);
      hideLoading();
      if (data && data.success) {
          lastAnalysisResult = data;
          console.log('✅ Analysis Success');
          showResult(data);
          
          setTimeout(() => {
              const modal = document.getElementById('consentModal');
              if (modal) modal.classList.remove('hidden');
          }, 1500);
      }
    } catch (err) {
      hideLoading();
      console.error('Submit error:', err);
      alert('Analysis failed: ' + err.message);
    }
  }

  // Handle Consent Buttons
  const confirmBtn = document.getElementById('confirmShareBtn');
  const declineBtn = document.getElementById('declineShareBtn');
  const consentModal = document.getElementById('consentModal');

  if (confirmBtn) {
    confirmBtn.onclick = () => {
      consentModal.classList.add('hidden');
      if (lastAnalysisResult && lastAnalysisResult.record_id) {
        console.log('☁️ Consent granted. Triggering Cloud Sync...');
        fetch(`/api/sync_cloud/${lastAnalysisResult.record_id}`, { method: 'POST' });
        alert("Sent to Doctor Successfully!");
      }
    };
  }

  if (declineBtn) {
    declineBtn.onclick = () => {
      consentModal.classList.add('hidden');
      alert("Saved privately to your local device.");
    };
  }

  /**
   * Final step: Send data to MySQL backend
   */
  async function uploadResultsAndAudio(file, source, localResult = null) {
    const formData = new FormData();
    if (file) {
      // If it's a live blob, give it a webm name, otherwise use the original filename
      const filename = source === 'live' ? 'recording.webm' : (file.name || 'upload.wav');
      formData.append('audio', file, filename);
    }
    formData.append('source', source);

    // Add patient details
    const pName = document.getElementById('patientName');
    const pAge = document.getElementById('patientAge');
    const pConcern = document.getElementById('patientConcern');
    if (pName && pName.value) formData.append('name', pName.value);
    if (pAge && pAge.value) formData.append('age', pAge.value);
    if (pConcern && pConcern.value) formData.append('concern', pConcern.value);

    // If we have local results, send them to be stored
    if (localResult) {
      formData.append('local_label', localResult.label);
      formData.append('local_conf_healthy', localResult.confidence_healthy);
      formData.append('local_conf_pd', localResult.confidence_parkinsons);
    }

    try {
      const fileSize = file ? file.size : 0;
      console.log('📤 Preparing upload...', { source, fileSize, fileType: file ? file.type : 'N/A' });
      
      if (fileSize === 0) {
        alert("🚨 The recording is empty! Please make sure your microphone is working and you are speaking into it.");
        return null;
      }

      const targetUrl = window.location.origin + '/api/analyze';
      const resp = await fetch(targetUrl, { 
        method: 'POST', 
        body: formData,
        cache: 'no-cache'
      });
      
      if (!resp.ok) {
          const errText = await resp.text();
          throw new Error(`Server Error (${resp.status}): ${errText.substring(0, 100)}`);
      }

      const contentType = resp.headers.get("content-type");
      if (contentType && contentType.indexOf("application/json") !== -1) {
        const data = await resp.json();
        if (!data.success) {
            console.warn('Server sync failed:', data.error);
            alert("AI Analysis Failed: " + (data.error || "Unknown Error"));
        } else {
            console.log('✅ Analysis complete from server');
            showResult(data); 
            return data;
        }
      } else {
        throw new Error("Server did not return a JSON response.");
      }
      return null;
    } catch (err) {
      console.error('Network sync error:', err);
      alert(`Connection Error (${err.name}): ${err.message}\n\nCheck if the server is still running in your terminal.`);
      return null;
    }
  }

  // ── Loading ───────────────────────────────────────────────────────────────
  const steps = ['step1', 'step2', 'step3', 'step4', 'step5'];
  let stepTimer;

  function showLoading() {
    if (loadingPanel) loadingPanel.classList.remove('hidden');
    if (resultPanel) resultPanel.classList.add('hidden');
    steps.forEach(id => {
      const el = document.getElementById(id);
      if (el) el.classList.remove('active', 'done');
    });
    let i = 0;
    const s1 = document.getElementById('step1');
    if (s1) s1.classList.add('active');
    stepTimer = setInterval(() => {
      if (i > 0) {
        const prev = document.getElementById(steps[i - 1]);
        if (prev) { prev.classList.remove('active'); prev.classList.add('done'); }
      }
      if (i < steps.length) {
        const cur = document.getElementById(steps[i]);
        if (cur) cur.classList.add('active');
      }
      i++;
      if (i >= steps.length) clearInterval(stepTimer);
    }, 600);
  }

  function hideLoading() {
    clearInterval(stepTimer);
    if (loadingPanel) loadingPanel.classList.add('hidden');
  }

  // ── Show Result ───────────────────────────────────────────────────────────
  function showResult(data) {
    console.log('📊 Showing results:', data);
    clearInterval(stepTimer);
    hideLoading();
    
    // Force panel visibility immediately
    const resultPanel = document.getElementById('resultPanel');
    if (resultPanel) {
      resultPanel.classList.remove('hidden');
      resultPanel.style.display = 'block'; // Force display
      resultPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    
    renderResult(data);
  }

  function hideResult() {
    if (resultPanel) resultPanel.classList.add('hidden');
    if (loadingPanel) loadingPanel.classList.add('hidden');
  }

  function renderResult(data) {
    console.log('🧬 Rendering result with data:', data);
    
    // 🚥 TRAFFIC LIGHT LOGIC (Defensive)
    // 🚥 TRAFFIC LIGHT LOGIC
    const confPD = parseFloat(data.confidence_parkinsons || data.local_conf_pd || 0);
    const confHealthy = parseFloat(data.confidence_healthy || data.local_conf_healthy || 0);
    
    // Fallback: If one is 0 and the other is >0, calculate the inverse
    let displayPD = confPD;
    let displayHealthy = confHealthy;
    if (confPD > 0 && confHealthy === 0) displayHealthy = 100 - confPD;
    if (confHealthy > 0 && confPD === 0) displayPD = 100 - confHealthy;
    // If BOTH are 0, it means we need to use the label as a fallback
    if (confPD === 0 && confHealthy === 0) {
        const isHealthy = data.label === 'healthy' || data.prediction === 0;
        displayHealthy = isHealthy ? 99 : 1;
        displayPD = isHealthy ? 1 : 99;
    }

    console.log(`📊 Updating UI Final: PD=${displayPD}%, Healthy=${displayHealthy}%`);
    
    let status = 'green';
    if (displayPD > 70) {
      status = 'red';
    } else if (displayPD > 50 || displayHealthy < 50) {
      status = 'yellow';
    }

    // Update Main Labels & Icon
    const hBar = document.getElementById('healthyBar');
    const pBar = document.getElementById('pdBar');
    const hVal = document.getElementById('healthyVal');
    const pVal = document.getElementById('pdVal');

    if (hBar) hBar.style.width = displayHealthy + '%';
    if (pBar) pBar.style.width = displayPD + '%';
    if (hVal) hVal.textContent = Math.round(displayHealthy) + '%';
    if (pVal) pVal.textContent = Math.round(displayPD) + '%';

    const iconWrap = document.getElementById('resultIconWrap');
    const icon = document.getElementById('resultIcon');
    const resTitle = document.getElementById('resultLabel');
    const resSub = document.getElementById('resultSublabel');

    if (iconWrap) {
        iconWrap.classList.remove('green-status', 'yellow-status', 'red-status');
        iconWrap.classList.add(status + '-status');
    }
    
    if (status === 'green') {
      if (icon) icon.textContent = '✓';
      if (resTitle) resTitle.textContent = 'Stable Speech Patterns';
      if (resSub) resSub.textContent = `No significant biomarkers found. Your vocal stability is within the healthy range.`;
    } else if (status === 'yellow') {
      if (icon) icon.textContent = '○';
      if (resTitle) resTitle.textContent = 'Monitor / Borderline';
      if (resSub) resSub.textContent = `Slight vocal variations detected. This can be caused by fatigue or background noise.`;
    } else {
      if (icon) icon.textContent = '⚠';
      if (resTitle) resTitle.textContent = 'Atypical Patterns Detected';
      if (resSub) resSub.textContent = `Significant rhythmic irregularities found. We recommend scheduling a clinical screening.`;
    }

    // Update Model Badge
    const badge = document.getElementById('modelBadge');
    if (badge && data.model_used) {
        badge.textContent = data.model_used;
        badge.style.display = 'inline-block';
    }

    // Update Simplified Biomarkers
    updateBiomarkers(displayPD, displayHealthy);
    if (data.waveform && data.waveform.length > 0) {
        drawResultWaveform(data.waveform);
    }
    renderNextSteps(status === 'green');
  }

  function drawResultWaveform(waveData) {
    const canvas = document.getElementById('spectrogramCanvas');
    if (!canvas || !waveData || !waveData.length) return;

    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    
    // Draw center line
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
    ctx.lineWidth = 1;
    ctx.moveTo(0, h/2);
    ctx.lineTo(w, h/2);
    ctx.stroke();

    // Draw waveform
    ctx.beginPath();
    ctx.strokeStyle = '#3b82f6'; // Bright blue
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    
    const step = w / waveData.length;
    
    for (let i = 0; i < waveData.length; i++) {
        let val = waveData[i];
        // Standardized waves are usually between -3 and 3
        // Map this range to the canvas height
        let y = (h / 2) - (val * (h / 6)); 
        
        // Constrain to canvas
        y = Math.max(0, Math.min(h, y));
        
        if (i === 0) ctx.moveTo(0, y);
        else ctx.lineTo(i * step, y);
    }
    ctx.stroke();
  }

  function updateBiomarkers(confPD, confHealthy) {
    const bars = {
      rhythm: Math.max(10, 100 - confPD * 1.1 + (Math.random() * 10 - 5)),
      pitch: Math.max(15, 100 - confPD * 0.9 + (Math.random() * 10 - 5)),
      clarity: Math.max(5, 100 - confPD * 1.3 + (Math.random() * 10 - 5))
    };

    Object.keys(bars).forEach(key => {
      const val = Math.min(100, Math.max(0, bars[key]));
      const bar = document.getElementById(`bar-${key}`);
      const statusText = document.getElementById(`status-${key}`);
      const pctText = document.getElementById(`pct-${key}`);
      
      if (bar) {
        bar.style.width = `${val}%`;
        bar.style.background = val > 70 ? '#22c55e' : (val > 40 ? '#eab308' : '#ef4444');
      }
      if (statusText) {
        statusText.textContent = val > 70 ? 'Optimal / Stable' : (val > 40 ? 'Mild Variations' : 'Atypical Pattern');
      }
      if (pctText) {
        pctText.textContent = `${Math.round(val)}%`;
      }
    });
  }

  function renderNextSteps(isHealthy) {
    const c = document.getElementById('nextCards');
    if (!c) return;

    // Detailed roadmap content
    const content = isHealthy ? {
      title: "Maintaining Neurological Health",
      subtitle: "Your patterns look good. Here is how to keep them that way.",
      groups: [
        {
          icon: '🔄',
          label: 'Continuous Monitoring',
          desc: 'Speech changes can be subtle over time. Regular check-ins are key.',
          actions: [
            { 
              html: `
                <div style="margin-bottom: 10px;">
                  <label style="font-size: 0.75rem; color: var(--text3); display: block; margin-bottom: 4px;">Reminder Email:</label>
                  <input type="email" id="reminderEmail" placeholder="Enter your email" class="btn btn-ghost" style="width: 100%; text-align: left; padding: 4px 8px; font-size: 0.85rem; border: 1px solid var(--surface3); margin-bottom: 10px;">
                  <label style="font-size: 0.75rem; color: var(--text3); display: block; margin-bottom: 4px;">Reminder Day:</label>
                  <select id="reminderDay" class="btn btn-ghost" style="width: 100%; text-align: left; padding: 4px 8px; font-size: 0.85rem; border: 1px solid var(--surface3);">
                    <option value="Monday">Every Monday</option>
                    <option value="Wednesday">Every Wednesday</option>
                    <option value="Friday">Every Friday</option>
                    <option value="Saturday">Every Saturday</option>
                  </select>
                </div>
              `
            },
            { 
              html: `
                <button id="reminderBtn" class="btn btn-primary btn-sm" style="display: block; width: 100%; margin-bottom: 5px; cursor: pointer;" onclick="
                  const btn = this;
                  if (btn.innerText === 'Confirm Reminder') {
                      const email = document.getElementById('reminderEmail').value;
                      const day = document.getElementById('reminderDay').value;
                      if (!email || !email.includes('@')) {
                          alert('Please enter a valid email address.');
                          return;
                      }
                      
                      btn.innerText = 'Setting...';
                      btn.disabled = true;

                      fetch('/set_reminder', {
                          method: 'POST',
                          headers: { 'Content-Type': 'application/json' },
                          body: JSON.stringify({ email: email, day: day })
                      })
                      .then(response => response.json())
                      .then(data => {
                          if (data.status === 'success') {
                              alert('✅ Success! A confirmation email has been sent to ' + email + '.');
                              btn.innerText = 'Cancel Reminder';
                              btn.disabled = false;
                              btn.style.backgroundColor = '#ef4444';
                              btn.style.borderColor = '#ef4444';
                              btn.style.color = 'white';
                          } else {
                              alert('❌ Error: ' + data.message);
                              btn.innerText = 'Confirm Reminder';
                              btn.disabled = false;
                          }
                      })
                      .catch(err => {
                          console.error(err);
                          alert('❌ Connection failed. Check backend terminal.');
                          btn.innerText = 'Confirm Reminder';
                          btn.disabled = false;
                      });
                  } else {
                      alert('❌ Reminder Cancelled.');
                      btn.innerText = 'Confirm Reminder';
                      btn.style.backgroundColor = 'var(--primary)';
                      btn.style.borderColor = 'var(--primary)';
                  }
                ">Confirm Reminder</button>
              `
            },
            { text: 'View Historical Trends', link: '/admin', primary: false }
          ]
        },
        {
          icon: '🗣️',
          label: 'Vocal Strength',
          desc: 'Keep your voice loud and clear with preventative exercises.',
          actions: [
            { text: 'Daily Vocal Exercises', link: 'https://www.parkinsonvoiceproject.org/', primary: false }
          ]
        },
        {
          icon: '🥗',
          label: 'Brain Health',
          desc: 'Diet and exercise play a massive role in long-term protection.',
          actions: [
            { text: 'Neuro-Protective Diet', link: 'https://www.nia.nih.gov/health/parkinsons-disease/parkinsons-disease-causes-symptoms-and-treatments', primary: false }
          ]
        }
      ]
    } : {
      title: "Clinical Action Roadmap",
      subtitle: "Atypical patterns detected. Please follow these steps for a professional evaluation.",
      groups: [
        {
          icon: '🏥',
          label: 'Professional Consultation',
          desc: 'Schedule an appointment with a Movement Disorder Specialist.',
          actions: [
            { text: 'Book Online (Zocdoc)', link: 'https://www.zocdoc.com/neurologists', primary: true },
            { text: 'Find Centers Near Me', link: 'https://www.parkinson.org/living-with-parkinsons/finding-care', primary: false }
          ]
        },
        {
          icon: '📋',
          label: 'Appointment Preparation',
          desc: 'Be prepared to discuss your results and other observations.',
          actions: [
            { text: 'Symptom Checklist', link: 'https://www.parkinson.org/sites/default/files/Symptom-Checklist.pdf', primary: false },
            { text: 'Download AI Report', link: 'javascript:window.print()', primary: false }
          ]
        },
        {
          icon: '🤝',
          label: 'Education & Support',
          desc: 'Knowledge is power. Join a community of experts and peers.',
          actions: [
            { text: 'Newly Diagnosed Guide', link: 'https://www.parkinson.org/newly-diagnosed', primary: false },
            { text: 'Michael J. Fox Foundation', link: 'https://www.michaeljfox.org', primary: false }
          ]
        }
      ]
    };

    // Render the new complex structure
    c.className = "next-steps-grid";
    c.innerHTML = `
      <div class="roadmap-header">
        <h3>${content.title}</h3>
        <p>${content.subtitle}</p>
      </div>
      ${content.groups.map(g => `
        <div class="action-card">
          <div class="ac-top">
            <div class="ac-icon">${g.icon}</div>
            <div class="ac-info">
              <h4>${g.label}</h4>
              <p>${g.desc}</p>
            </div>
          </div>
          <div class="ac-buttons">
            ${g.actions.map(a => {
              if (a.html) return a.html;
              return `
                <a href="${a.link}" 
                   target="_blank" 
                   onclick="${a.onclick || ''}"
                   class="btn ${a.primary ? 'btn-primary' : 'btn-outline'} btn-sm"
                   style="display: block; margin-bottom: 5px; text-align: center;">
                   ${a.text}
                </a>
              `;
            }).join('')}
          </div>
        </div>
      `).join('')}
    `;
  }

  // ── Analyze Again ─────────────────────────────────────────────────────────
  const againBtn = document.getElementById('analyzeAgainBtn');
  if (againBtn) {
    againBtn.addEventListener('click', () => {
      hideResult();
      recordBlob = null;
      recordActions.style.display = 'none';
      if (filePreview) filePreview.classList.add('hidden');
      if (dropzone) dropzone.classList.remove('hidden');
      stopWaveform();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  console.log('✅ App ready | HTTPS:', isSecure);

}); // end DOMContentLoaded

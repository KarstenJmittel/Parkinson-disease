"""
Flask backend for Parkinson's Disease Detection Web App
Handles audio upload, live recording, and inference via CNN-BiLSTM model.
"""

import os
import smtplib
from email.message import EmailMessage
import uuid
import json
import base64
import tempfile
import numpy as np
import torch
import pandas as pd
import datetime
from dotenv import load_dotenv

# Load Environment Variables (.env)
load_dotenv()
EMAIL_SENDER = os.getenv('EMAIL_SENDER')
EMAIL_PASSWORD = os.getenv('EMAIL_PASSWORD')

import io
from flask import Flask, request, jsonify, render_template, send_from_directory, Response, session, redirect, url_for, send_file
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy

from model import ParkinsonsDetector
from dataset import load_audio, audio_to_logmel

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB max
app.config['UPLOAD_FOLDER_LIVE'] = os.path.join('uploads', 'live')
app.config['UPLOAD_FOLDER_FILES'] = os.path.join('uploads', 'files')

# MySQL setup - replace YOUR_PASSWORD_HERE with your real Workbench password!
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:kj02@localhost/parkinsons_db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = 'pd-detector-secret-12345' # Needed for sessions

ADMIN_PASSWORD = '1234' # Change this to your preferred PIN!

db = SQLAlchemy(app)

class PatientRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_name = db.Column(db.String(100), nullable=True)
    age = db.Column(db.Integer, nullable=True)
    concern = db.Column(db.Text, nullable=True)
    prediction = db.Column(db.String(50))
    confidence_pd = db.Column(db.Float)
    confidence_healthy = db.Column(db.Float)
    audio_file = db.Column(db.String(255))
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    def __init__(self, **kwargs):
        super(PatientRecord, self).__init__(**kwargs)

with app.app_context():
    # Will try to create tables (fails gracefully if DB doesn't exist yet, but user should create it)
    try:
        db.create_all()
    except Exception as e:
        print("Warning: Could not create tables. Did you create parkinsons_db in MySQL?", e)


ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'webm', 'm4a'}

# ─── Load models once at startup ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model 1: CNN-BiLSTM (Legacy/Fast)
model = ParkinsonsDetector().to(device)
CHECKPOINT = os.path.join("checkpoints", "best_model.pth")
if os.path.isfile(CHECKPOINT):
    try:
        ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        print(f"Loaded CNN-BiLSTM checkpoint: {CHECKPOINT}")
    except:
        print("CNN-BiLSTM checkpoint version mismatch, running raw")
else:
    print("No CNN checkpoint found - running in demo mode.")

# Model 2: Wav2Vec 2.0 (High Accuracy)
wav2vec_model = None
try:
    from model_wav2vec import Wav2VecParkinsonsDetector
    wav2vec_model = Wav2VecParkinsonsDetector().to(device)
    W2V_CHECKPOINT = os.path.join("checkpoints", "best_wav2vec.pth")
    if os.path.exists(W2V_CHECKPOINT):
        wav2vec_model.load_state_dict(torch.load(W2V_CHECKPOINT, map_location=device, weights_only=False))
        wav2vec_model.eval()
        print(f"Loaded Wav2Vec 2.0 checkpoint: {W2V_CHECKPOINT}")
    else:
        print("Wav2Vec checkpoint not found yet")
except Exception as e:
    print(f"Wav2Vec model initialization skipped: {e}")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_audio(file_path, sr=16000):
    """Fallback audio loader."""
    import librosa
    try:
        y, _ = librosa.load(file_path, sr=sr)
        return y, sr
    except Exception as e:
        print(f"❌ Audio Load Error: {e}")
        return None, sr

def run_inference_on_file(filepath):
    """Load audio → Denoise (RNN) → Model prediction. Uses Wav2Vec if available, else CNN."""
    try:
        from noise_suppression import apply_denoising
        
        # 1. Professional Noise Suppression (RNN)
        denoised_path = filepath.replace(".wav", "_clean.wav")
        if not denoised_path.endswith("_clean.wav"):
            denoised_path += "_clean.wav"
            
        apply_denoising(filepath, denoised_path)
        print(f"RNN Noise Suppression Applied: {denoised_path}")
        
        # 2. Initialize Probabilities
        probs_w2v = None
        probs_cnn = None
        spec_for_ui = None
        attn_for_ui = []
        duration = 0
        
        # --- Run Wav2Vec 2.0 (Raw Audio) ---
        if wav2vec_model is not None and os.path.exists(os.path.join("checkpoints", "best_wav2vec.pth")):
            from dataset_wav2vec import load_audio_wav2vec
            waveform_w2v = load_audio_wav2vec(denoised_path, target_sr=16000)
            
            if waveform_w2v.max() == 0 and waveform_w2v.min() == 0:
                print("⚠️ Warning: Audio waveform is empty.")
            else:
                waveform_w2v = (waveform_w2v - waveform_w2v.mean()) / (waveform_w2v.std() + 1e-5)
                duration = len(waveform_w2v) / 16000
                input_values = torch.tensor(waveform_w2v).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    logits_w2v, _ = wav2vec_model(input_values)
                    probs_w2v = torch.softmax(logits_w2v, dim=1).squeeze(0).cpu().numpy()
        
        # --- Run CNN-BiLSTM (Spectrogram) ---
        from dataset import audio_to_logmel
        waveform_cnn, sr = load_audio(denoised_path)
        if waveform_cnn is not None and model is not None:
            if duration == 0:
                duration = len(waveform_cnn) / sr
            spec = audio_to_logmel(waveform_cnn, sr=sr, n_mels=64, max_frames=128)
            spec_for_ui = spec.tolist()
            
            spec_tensor = torch.tensor(spec).unsqueeze(0).to(device)
            with torch.no_grad():
                logits_cnn, attn_weights = model(spec_tensor)
                probs_cnn = torch.softmax(logits_cnn, dim=1).squeeze(0).cpu().numpy()
                if attn_weights is not None:
                    attn_for_ui = attn_weights.squeeze(0).squeeze(-1).cpu().numpy().tolist()
        elif waveform_cnn is not None:
            # Still generate the UI features even if CNN is missing
            if duration == 0:
                duration = len(waveform_cnn) / sr
            spec = audio_to_logmel(waveform_cnn, sr=sr, n_mels=64, max_frames=128)
            spec_for_ui = spec.tolist()
        
        # --- Combine Results (Ensemble) ---
        if probs_w2v is not None and probs_cnn is not None:
            final_probs = (probs_w2v + probs_cnn) / 2.0
            model_used = "Hybrid Ensemble (Wav2Vec + CNN-BiLSTM)"
            print(f"🧬 Ensemble Used. W2V: {probs_w2v[1]*100:.1f}% | CNN: {probs_cnn[1]*100:.1f}%")
        elif probs_w2v is not None:
            final_probs = probs_w2v
            model_used = "Wav2Vec 2.0 (High Precision)"
        elif probs_cnn is not None:
            final_probs = probs_cnn
            model_used = "CNN-BiLSTM (Temporal Fusion)"
        else:
            raise Exception("Both models failed to process the audio.")

        pred_class = int(final_probs.argmax())
        
        print(f"✅ Final AI Result: {pred_class} | PD Confidence: {final_probs[1]*100:.2f}%")
        
        # UI fallback if spec wasn't generated
        if spec_for_ui is None:
            spec_for_ui = []
            
        # Extract downsampled waveform for UI
        ui_wave = []
        try:
            if 'waveform_w2v' in locals() and waveform_w2v is not None:
                step = max(1, len(waveform_w2v) // 800)
                ui_wave = waveform_w2v[::step].tolist()
            elif 'waveform_cnn' in locals() and waveform_cnn is not None:
                step = max(1, len(waveform_cnn) // 800)
                ui_wave = waveform_cnn[::step].tolist()
        except Exception as e:
            print("Waveform UI extraction error:", e)

        return {
            "success": True,
            "prediction": pred_class,
            "label": "parkinsons" if pred_class == 1 else "healthy",
            "confidence_healthy": float(final_probs[0] * 100),
            "confidence_parkinsons": float(final_probs[1] * 100),
            "duration": round(duration, 2),
            "attention_weights": attn_for_ui,
            "spectrogram": spec_for_ui,
            "waveform": ui_wave,
            "model_used": model_used
        }

    except Exception as e:
        return {"success": False, "error": str(e)}


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/how-it-works")
def how_it_works():
    return render_template("how_it_works.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Handle results and optional audio files from the browser."""
    # Parse patient details
    patient_name = request.form.get('name', 'Anonymous')
    age_str = request.form.get('age')
    concern = request.form.get('concern', '')
    
    try:
        age = int(age_str) if age_str and age_str.isdigit() else None
    except:
        age = None

    # New: Collect local AI results from browser
    local_label = request.form.get('local_label')
    local_conf_healthy = float(request.form.get('local_conf_healthy', 0))
    local_conf_pd = float(request.form.get('local_conf_pd', 0))

    # Initialize results with local data
    result = {
        "success": True,
        "label": local_label or "healthy",
        "confidence_healthy": local_conf_healthy,
        "confidence_parkinsons": local_conf_pd,
        "spectrogram": [],
        "attention_weights": []
    }
    
    saved_fpath = None
    
    # Case: Audio file is provided (User gave consent)
    if 'audio' in request.files:
        file = request.files['audio']
        if file and file.filename != '' and allowed_file(file.filename):
            source = request.form.get('source', 'file')
            folder = app.config['UPLOAD_FOLDER_LIVE'] if source == 'live' else app.config['UPLOAD_FOLDER_FILES']
            os.makedirs(folder, exist_ok=True)
            
            filename = secure_filename(f"{uuid.uuid4().hex}_{file.filename}")
            saved_fpath = os.path.join(folder, filename)
            file.save(saved_fpath)

            # Optional: Re-run inference on server for verification/visualization
            # We overwrite the result dict with server-side findings if successful
            server_result = run_inference_on_file(saved_fpath)
            if server_result.get("success"):
                result = server_result
                # Important: Keep success=True even if server result has other flags
                result["success"] = True 

    # Save to database
    try:
        record = PatientRecord(
            patient_name=patient_name, 
            age=age, 
            concern=concern,
            prediction=result["label"], 
            confidence_pd=result["confidence_parkinsons"],
            confidence_healthy=result["confidence_healthy"], 
            audio_file=saved_fpath
        )
        
        db.session.add(record)
        db.session.commit()
        
        # Return the record ID so the UI can use it for later sync
        result["record_id"] = record.id
    except Exception as e:
        db.session.rollback()
        print("DB Error:", e)
    
    return jsonify(result)

@app.route("/api/sync_cloud/<int:record_id>", methods=["POST"])
def sync_cloud(record_id):
    """Trigger AWS S3 upload ONLY after user consent."""
    record = PatientRecord.query.get_or_404(record_id)
    if record.audio_file and os.path.exists(record.audio_file):
        try:
            from cloud_storage import upload_to_s3
            import threading
            threading.Thread(target=upload_to_s3, args=(record.audio_file,)).start()
            return jsonify({"success": True, "message": "Cloud sync initiated"})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500
    return jsonify({"success": False, "error": "No audio file found"}), 404


@app.route("/api/demo", methods=["GET"])
def demo():
    """Return a demo result using a synthetic spectrogram (no audio needed)."""
    import random
    rng = np.random.RandomState(42)
    label = random.randint(0, 1)

    spec = rng.randn(1, 64, 128).astype(np.float32)
    if label == 1:
        jitter = 0.5 * rng.randn(1, 64, 128).astype(np.float32)
        jitter[:, :10, :] *= 3
        spec += jitter

    spec_tensor = torch.tensor(spec).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, attn_weights = model(spec_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_class = int(probs.argmax())

    attn = attn_weights.squeeze(0).squeeze(-1).cpu().numpy().tolist()

    return jsonify({
        "success": True,
        "prediction": pred_class,
        "label": "healthy" if pred_class == 0 else "parkinsons",
        "confidence_healthy": float(probs[0]) * 100,
        "confidence_parkinsons": float(probs[1]) * 100,
        "duration": 2.91,
        "attention_weights": attn,
        "spectrogram": spec[0].tolist(),
        "demo": True,
    })


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    """Serve uploaded/recorded audio files for the admin dashboard."""
    return send_from_directory("uploads", filename)

@app.route("/admin/login", methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        pw = request.form.get('password')
        if pw == ADMIN_PASSWORD:
            session['admin_logged_in'] = True
            return redirect(url_for('admin_dashboard'))
        else:
            return render_template('login.html', error="Invalid PIN")
    return render_template('login.html')

@app.route("/admin/logout")
def admin_logout():
    session.pop('admin_logged_in', None)
    return redirect(url_for('admin_login'))

@app.route("/admin")
def admin_dashboard():
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))
    
    try:
        records = PatientRecord.query.order_by(PatientRecord.created_at.desc()).all()
    except Exception:
        records = []
    return render_template("admin.html", records=records)


@app.route("/admin/export")
def export_csv():
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))
    
    try:
        records = PatientRecord.query.all()
        data = []
        for r in records:
            data.append({
                "ID": r.id,
                "Date": r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else "",
                "Patient Name": r.patient_name,
                "Age": r.age,
                "Concern": r.concern,
                "Prediction": r.prediction,
                "Confidence PD (%)": r.confidence_pd,
                "Confidence Healthy (%)": r.confidence_healthy,
                "Audio File": r.audio_file
            })
        df = pd.DataFrame(data)
        output = io.StringIO()
        df.to_csv(output, index=False)
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-disposition": "attachment; filename=patient_records.csv"}
        )
    except Exception as e:
        return str(e), 500


@app.route("/admin/export/excel")
def export_excel():
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))
    
    try:
        records = PatientRecord.query.all()
        data = []
        for r in records:
            data.append({
                "ID": r.id,
                "Date": r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else "",
                "Patient Name": r.patient_name,
                "Age": r.age,
                "Concern": r.concern,
                "Prediction": r.prediction,
                "Confidence PD (%)": r.confidence_pd,
                "Confidence Healthy (%)": r.confidence_healthy,
                "Audio File": r.audio_file
            })
        df = pd.DataFrame(data)
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Patient Records')
        
        output.seek(0)
        return send_file(
            output,
            mimetype="application/octet-stream",
            as_attachment=True,
            download_name="records.xlsx"
        )
    except Exception as e:
        return str(e), 500


@app.route('/api/report/<int:record_id>')
def download_report(record_id):
    from report_generator import generate_patient_report
    record = PatientRecord.query.get_or_404(record_id)
    
    # Determine status for report
    status = 'GREEN'
    if record.confidence_pd > 60: status = 'RED'
    elif record.confidence_pd > 40: status = 'YELLOW'
    
    # Prepare summary text
    summary = "Stable patterns detected."
    if status == 'RED': summary = "Atypical rhythmic irregularities detected. High confidence in biomarkers associated with speech dysarthria."
    elif status == 'YELLOW': summary = "Mixed markers detected. Variations may be due to environmental noise or early-stage variations."
    
    report_data = {
        'name': record.patient_name or "Anonymous",
        'duration': "N/A",
        'status': status,
        'confidence_healthy': record.confidence_healthy,
        'confidence_parkinsons': record.confidence_pd,
        'summary': summary
    }
    
    report_filename = f"Report_{str(record.patient_name or 'Patient').replace(' ', '_')}_{record_id}.pdf"
    report_path = os.path.join("uploads", report_filename)
    
    generate_patient_report(report_data, report_path)
    return send_from_directory("uploads", report_filename, as_attachment=True)


@app.route('/set_reminder', methods=['POST'])
def set_reminder():
    try:
        data = request.json
        patient_email = data.get('email')
        reminder_day = data.get('day')

        if not patient_email or not reminder_day:
            return jsonify({'status': 'error', 'message': 'Missing data'}), 400

        # Check if credentials are set
        if not EMAIL_SENDER or not EMAIL_PASSWORD:
            print("[ERROR] Email credentials not found in .env")
            return jsonify({'status': 'error', 'message': 'Backend email configuration missing. Please check .env file.'}), 500

        # Construct Email
        msg = EmailMessage()
        msg.set_content(f"""
Hello,

This is a confirmation from your Parkinson's Screening Framework.

We have set your vocal checkup reminder for every {reminder_day} morning. 
Regular screening is a key step in managing neurological health.

If you did not request this, please ignore this email.

Best regards,
PD Diagnostic Framework Team
""")
        msg['Subject'] = "Vocal Checkup Reminder Set"
        msg['From'] = EMAIL_SENDER
        msg['To'] = patient_email

        # Send Email via Gmail SMTP
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
            smtp.send_message(msg)

        print(f"[SUCCESS] Confirmation email sent to {patient_email}")
        return jsonify({'status': 'success', 'message': 'Email sent successfully'})

    except Exception as e:
        print(f"[ERROR] SMTP Failed: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


if __name__ == "__main__":
    os.makedirs(app.config['UPLOAD_FOLDER_LIVE'], exist_ok=True)
    os.makedirs(app.config['UPLOAD_FOLDER_FILES'], exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)

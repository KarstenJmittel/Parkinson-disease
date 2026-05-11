from app import app, db, PatientRecord

with app.app_context():
    try:
        p = PatientRecord(patient_name="test", audio_file="test.wav")
        print("Success!")
    except Exception as e:
        print(f"Error: {e}")

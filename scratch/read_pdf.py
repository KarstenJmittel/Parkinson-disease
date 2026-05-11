import sys

try:
    import PyPDF2
except ImportError:
    pass

pdf_path = r"c:\Users\ADMIN\Downloads\pd_website_fixed_v2\Audio-Based_Neural_Network_to_Classify_Patients_With_Early_Parkinsons_Disease (1).pdf"
out_path = r"c:\Users\ADMIN\Downloads\pd_website_fixed_v2\pd_website_fixed\scratch\pdf_accuracy.txt"

with open(out_path, 'w', encoding='utf-8') as out_f:
    try:
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and "accuracy" in text.lower():
                    out_f.write(f"--- Page {i+1} ---\n")
                    lines = text.split('\n')
                    for idx, line in enumerate(lines):
                        if "accuracy" in line.lower() or "performance" in line.lower() or "%" in line:
                            start = max(0, idx - 1)
                            end = min(len(lines), idx + 2)
                            out_f.write("\n".join(lines[start:end]) + "\n")
                            out_f.write("-" * 20 + "\n")
    except Exception as e:
        out_f.write(f"Error: {e}\n")

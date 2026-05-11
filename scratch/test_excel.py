import pandas as pd
import io

data = [{"test": 1}]
df = pd.DataFrame(data)
output = io.BytesIO()
with pd.ExcelWriter(output, engine='openpyxl') as writer:
    df.to_excel(writer, index=False, sheet_name='Sheet1')

with open("test_export.xlsx", "wb") as f:
    f.write(output.getvalue())

print("File saved as test_export.xlsx")

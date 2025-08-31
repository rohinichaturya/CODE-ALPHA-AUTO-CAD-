import zipfile
import os

# Path to your zip file
zip_path = r"C:\Users\Yeturi Rohini\OneDrive\Desktop\PROJECTS ON CODE ALPA\AUTO CAD INTENSHIP OF CODE ALPA\task 4\v9.6.0 - YOLOv5 v6.0 release compatibility update for YOLOv3.zip"

# Path where you want to extract
extract_dir = r"C:\Users\Yeturi Rohini\OneDrive\Desktop\PROJECTS ON CODE ALPA\AUTO CAD INTENSHIP OF CODE ALPA\task 4\extracted_files"

# Create folder if not exists
os.makedirs(extract_dir, exist_ok=True)

# Extract files
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print("✅ Extraction complete! Files saved at:", extract_dir)

import sys
import subprocess

def install_and_import(package):
    try:
        __import__(package)
    except ImportError:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Ensure openpyxl and pandas are installed
install_and_import("openpyxl")
install_and_import("pandas")

import pandas as pd
import openpyxl

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(MODEL_DIR)
file_path = os.path.join(BASE_DIR, "Brigade Road - Store layoutc5f5d56.xlsx")
print(f"Reading file: {file_path}")

try:
    wb = openpyxl.load_workbook(file_path, data_only=True)
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        print(f"\n--- Saving Images from Sheet: {sheet_name} ---")
        print(f"Number of images: {len(ws._images)}")
        for idx, img in enumerate(ws._images):
            img_path = f"c:\\Users\\bhanu\\Downloads\\CCTV Footage-20260529T160731Z-3-00144614ea\\Model\\extracted_image_{sheet_name}_{idx}.png"
            img_data = img.ref.getvalue()
            with open(img_path, "wb") as f:
                f.write(img_data)
            print(f"Successfully saved Image {idx} to: {img_path} ({len(img_data)} bytes)")
except Exception as e:
    import traceback
    print("Error saving images:")
    traceback.print_exc()

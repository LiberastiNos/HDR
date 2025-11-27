import cv2
import numpy as np
import os

MODE = "Outdoor" # Change to "Indoor" or "Outdoor"
INPUT_DIR = f"Dataset_Jurnal_{MODE}"
OUTPUT_DIR = f"HDR_{MODE}"

NORMAL_IMG = f"{MODE}_Normal.jpg" 

def merge_mertens(img_paths, output_name):
    print(f"Processing {output_name}...")
    
    images = []
    for path in img_paths:
        full_path = os.path.join(INPUT_DIR, path)
        if not os.path.exists(full_path):
            print(f"Not found: {full_path}")
            return
        img = cv2.imread(full_path)
        images.append(img)
    
    merge_mertens = cv2.createMergeMertens()
    res_mertens = merge_mertens.process(images)
    
    res_8bit = np.clip(res_mertens * 255, 0, 255).astype('uint8')
    
    save_path = os.path.join(OUTPUT_DIR, output_name)
    cv2.imwrite(save_path, res_8bit)
    print(f"Saved to: {output_name}")

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    print(f"--- HDR GENERATION ({MODE}) ---\n")

    # 1. merge 3: gelap, normal, terang
    merge_mertens(
        [
            "Underexposed_Gelap.jpg",
            NORMAL_IMG,
            "Overexposed_Terang.jpg"
        ],
        "HDR_Metode_Standar_3Foto.jpg"
    )

    # 2. merge 5: gelap, remang, normal, cukupterang, terang
    merge_mertens(
        [
            "Gelap.jpg",
            "Remang.jpg",
            NORMAL_IMG,
            "CukupTerang.jpg",
            "Terang.jpg"
        ],
        "HDR_Metode_Detail_5Foto.jpg"
    )

    # 3. Analisis Range (Membandingkan Range Narrow vs Wide)
    # Range Narrow
    merge_mertens(
        [
            "Range_Narrow_Gelap.jpg",
            NORMAL_IMG,
            "Range_Narrow_Terang.jpg"
        ],
        "HDR_Range_Narrow.jpg"
    )

    # Range Wide
    merge_mertens(
        [
            "Range_Wide_Gelap.jpg",
            NORMAL_IMG,
            "Range_Wide_Terang.jpg"
        ],
        "HDR_Range_Wide.jpg"
    )

    print(f"Check '{OUTPUT_DIR}' for results.")
    
if __name__ == "__main__":
    main()

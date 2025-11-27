import cv2
import numpy as np
import os

MODE = "Outdoor"  # Change to "Indoor" or "Outdoor"
INPUT_FILE = "Indoor_Normal.jpg" if MODE == "Indoor" else "Outdoor_Normal.jpg"
OUTPUT_DIR = f"Dataset_Jurnal_{MODE}"

def simulate_exposure_physically_correct(img, ev_stop):
    img_norm = img.astype(np.float32) / 255.0
    img_linear = np.power(img_norm, 2.2)
    
    factor = np.power(2, ev_stop)
    img_linear_adjusted = img_linear * factor
    
    img_linear_clipped = np.clip(img_linear_adjusted, 0, 1.0)
    
    img_corrected = np.power(img_linear_clipped, 1/2.2)
    
    return (img_corrected * 255).astype('uint8')

def add_noise(img, intensity=0.0):
    if intensity == 0: return img
    h, w, c = img.shape
    noise = np.random.normal(0, intensity * 255, (h, w, c))
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype('uint8')

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"File '{INPUT_FILE}' not found!")
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    print(f"Processing {INPUT_FILE}...")
    original = cv2.imread(INPUT_FILE)
    
    cv2.imwrite(os.path.join(OUTPUT_DIR, INPUT_FILE), original)
    
    # 2. Low Quality
    lq = add_noise(original, intensity=0.15)
    lq = cv2.GaussianBlur(lq, (3, 3), 0)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "KualitasRendah.jpg"), lq)

    print("Generating Exposure Variations...")
    
    # --- 3 Tingkat (Standard) ---
    # Gelap Sekali (-2 EV)
    dark = simulate_exposure_physically_correct(original, -2.0)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Underexposed_Gelap.jpg"), dark)
    
    # Terang Sekali (+2 EV)
    bright = simulate_exposure_physically_correct(original, +2.0)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Overexposed_Terang.jpg"), bright)

    # --- 5 Tingkat (Detail) ---
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Gelap.jpg"), simulate_exposure_physically_correct(original, -3.0))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Remang.jpg"), simulate_exposure_physically_correct(original, -1.5))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "CukupTerang.jpg"), simulate_exposure_physically_correct(original, +1.5))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Terang.jpg"), simulate_exposure_physically_correct(original, +3.0))

    # --- Range Variations ---
    # Wide
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Range_Wide_Gelap.jpg"), simulate_exposure_physically_correct(original, -3.0))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Range_Wide_Terang.jpg"), simulate_exposure_physically_correct(original, +3.0))
    
    # Narrow
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Range_Narrow_Gelap.jpg"), simulate_exposure_physically_correct(original, -1.0))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "Range_Narrow_Terang.jpg"), simulate_exposure_physically_correct(original, +1.0))

    print(f"Saved to '{OUTPUT_DIR}'")
    print(f"Run merge.py for '{OUTPUT_DIR}'.")

if __name__ == "__main__":
    main()

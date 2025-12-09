import cv2
import numpy as np

# 1. INISIALISASI VIDEO CAPTURE DAN VARIABEL 

cap = cv2.VideoCapture(0)

# Periksa apakah kamera/video berhasil dibuka
if not cap.isOpened():
    print("Error: Gagal membuka sumber video. Pastikan kamera terpasang atau path file video benar.")
    exit()

# Batas Warna Api dalam ruang HSV
# Nilai ini menargetkan warna Merah-Jingga-Kuning (Hue rendah)
lower_fire = np.array([0, 100, 100], dtype=np.uint8)
upper_fire = np.array([20, 255, 255], dtype=np.uint8)

# 2. LOOP UTAMA UNTUK PEMROSESAN FRAME ---
while True:
    # 2.1. Baca Frame
    ret, frame = cap.read()
    
    if not ret:
        print("Selesai membaca video atau terjadi error.")
        break

    # 2.2. Konversi BGR ke HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    
    # 2.3. Buat Masking
    # Mengisolasi piksel yang berada dalam range warna api
    mask = cv2.inRange(hsv, lower_fire, upper_fire)
    
    # 2.4. Operasi Morfologi (Filter Noise)
    # Erosi dan Dilasi untuk membersihkan noise dan menyambungkan area api
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)
    
    # 2.5. Cari Kontur
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 2.6. Logika Deteksi Api dan Output
    fire_detected = False
    
    if len(contours) > 0:
        # Cari kontur terbesar (asumsi api yang paling signifikan)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Area minimum agar dianggap api (misal: > 500 pixel)
        if cv2.contourArea(largest_contour) > 500:
            fire_detected = True
            
            # Gambar kotak bounding (bounding box) di sekitar api
            (x, y, w, h) = cv2.boundingRect(largest_contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2) # Warna Merah (BGR)

    # 2.7. Output Sesuai Permintaan (Terminal dan Window)
    if fire_detected:
        # Output ke Terminal
        print("API TERDETEKSI!")
        
        # Output ke Window (teks di frame)
        # Warna teks Merah (0, 0, 255)
        cv2.putText(frame, "ADA API", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    else:
        # Output jika tidak ada api (opsional, menunjukkan program berjalan)
        cv2.putText(frame, "Aman", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    # 2.8. Tampilkan Frame
    cv2.imshow('Deteksi Api (Fire Detection)', frame)
    
    # Hentikan loop jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
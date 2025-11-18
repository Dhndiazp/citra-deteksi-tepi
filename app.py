import streamlit as st
import cv2
import numpy as np
from PIL import Image

def main():
    # Konfigurasi Halaman
    st.set_page_config(page_title="Deteksi Tepi Citra", layout="wide")
    
    st.title("🔍 Aplikasi Deteksi Tepi Citra")
    st.markdown("Unggah gambar dan atur parameter untuk melihat hasil deteksi tepi.")
    st.markdown("---")

    # --- Sidebar: Input User ---
    st.sidebar.header("Pengaturan")
    
    # 1. Upload File
    uploaded_file = st.sidebar.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

    # 2. Pilih Algoritma
    metode = st.sidebar.selectbox(
        "Pilih Metode Deteksi Tepi",
        ("Canny", "Sobel", "Laplacian")
    )

    # --- Logika Pemrosesan Gambar ---
    if uploaded_file is not None:
        # Membaca gambar menggunakan PIL dan konversi ke format array NumPy
        image = Image.open(uploaded_file)
        img_array = np.array(image)

        # Konversi ke Grayscale (Deteksi tepi bekerja lebih baik pada grayscale)
        # OpenCV membaca gambar sebagai BGR atau RGB tergantung loading, 
        # namun PIL membukanya sebagai RGB.
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        # Placeholder untuk hasil
        edges = None
        
        # --- Kontrol Parameter Berdasarkan Metode ---
        st.sidebar.subheader(f"Parameter: {metode}")

        if metode == "Canny":
            st.sidebar.markdown("Algoritma Canny menggunakan dua ambang batas (threshold).")
            t_lower = st.sidebar.slider("Threshold Bawah", 0, 255, 50)
            t_upper = st.sidebar.slider("Threshold Atas", 0, 255, 150)
            
            # Proses Canny
            edges = cv2.Canny(gray, t_lower, t_upper)

        elif metode == "Sobel":
            st.sidebar.markdown("Sobel menghitung gradien intensitas citra.")
            k_size = st.sidebar.slider("Ukuran Kernel (Ganjil)", 3, 7, 3, step=2)
            dx = st.sidebar.checkbox("Arah X (Horizontal)", value=True)
            dy = st.sidebar.checkbox("Arah Y (Vertikal)", value=True)
            
            x_val = 1 if dx else 0
            y_val = 1 if dy else 0
            
            # Pastikan minimal satu arah dipilih
            if not dx and not dy:
                st.warning("Pilih minimal satu arah (X atau Y).")
                edges = np.zeros_like(gray)
            else:
                # Proses Sobel
                sobel = cv2.Sobel(gray, cv2.CV_64F, x_val, y_val, ksize=k_size)
                # Konversi kembali ke uint8
                edges = cv2.convertScaleAbs(sobel)

        elif metode == "Laplacian":
            st.sidebar.markdown("Laplacian menghitung turunan kedua dari intensitas piksel.")
            k_size = st.sidebar.slider("Ukuran Kernel (Ganjil)", 3, 7, 3, step=2)
            
            # Proses Laplacian
            laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=k_size)
            edges = cv2.convertScaleAbs(laplacian)

        # --- Menampilkan Hasil ---
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Gambar Asli")
            st.image(image, caption="Original", use_column_width=True)

        with col2:
            st.subheader(f"Hasil Deteksi Tepi ({metode})")
            # Tampilkan hasil (edges sudah dalam format grayscale)
            st.image(edges, caption="Processed", clamp=True, channels='GRAY', use_column_width=True)

    else:
        st.info("Silakan unggah gambar melalui sidebar untuk memulai.")

if __name__ == "__main__":
    main()
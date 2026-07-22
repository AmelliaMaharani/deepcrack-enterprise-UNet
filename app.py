import streamlit as st
import torch
import cv2
import numpy as np
import io
import gc
import os
import tempfile
import pandas as pd
from datetime import datetime
from PIL import Image
from skimage.morphology import skeletonize
from model import UNet
from fpdf import FPDF

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="DeepCrack Enterprise - Unet",
    page_icon="",
    layout="wide"
)

# ==================================================
# CSS (UI STYLING)
# ==================================================
st.markdown("""
<style>
.block-container{ padding-top:3rem; padding-bottom:2rem; }
.header-box{
    background: linear-gradient(135deg,#111827,#1f2937,#0f172a);
    padding:28px 35px;
    border-radius:18px;
    border:1px solid #2d3748;
    margin-bottom:20px;
}
.main-title{ font-size:34px; font-weight:800; color:white; margin:0; }
.sub-title{ color:#cbd5e1; margin-top:5px; font-size:16px; }
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD MODEL
# ==================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "best_crack_model.pth"
MODEL_URL = "https://huggingface.co/AmelliaMaharani/deepcrack-unet/resolve/main/best_crack_model.pth"

def download_model_if_needed():
    if not os.path.exists(MODEL_PATH):
        import urllib.request
        with st.spinner("Mengunduh model (hanya sekali saat pertama kali dijalankan)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

@st.cache_resource
def load_model():
    download_model_if_needed()
    model = UNet()
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None

model = load_model()

# ==================================================
# HELPER FUNCTIONS
# ==================================================
def classify_status(max_width_mm):
    if max_width_mm < 0.2:
        return "Rusak Sangat Ringan", "Retak rambut di permukaan dinding (lebar retakan < 0,2 mm)"
    elif max_width_mm < 1.0:
        return "Rusak Ringan", "Retakan permukaan dinding terlihat jelas (lebar retakan kira-kira 0,2 mm – 1,0 mm)"
    elif max_width_mm < 2.0:
        return "Rusak Sedang", "Dinding retakan meluas (lebar retakan kira-kira 1–2 mm)"
    else:
        return "Rusak Berat", "Kerusakan berat pada elemen struktur, retakan melebar > 2 mm dan memerlukan penanganan perbaikan struktural"

def apply_clahe(img_np, clip_limit=3.0, tile_size=8):
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def letterbox_image(image, expected_size=(512, 512)):
    h, w = image.shape[:2]
    ew, eh = expected_size
    scale = min(ew/w, eh/h)
    new_w, new_h = int(w * scale), int(h * scale)
    image_resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((eh, ew, 3), dtype=np.uint8)
    y_offset = (eh - new_h) // 2
    x_offset = (ew - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = image_resized
    return canvas, (x_offset, y_offset, new_w, new_h)

def analyze_image(img_np, params):
    if params.get('use_clahe', False):
        img_np = apply_clahe(img_np, params.get('clahe_clip', 3.0), params.get('clahe_tile', 8))

    if params['use_letterbox']:
        img_input, pad_info = letterbox_image(img_np)
    else:
        img_input = cv2.resize(img_np, (512, 512))
        pad_info = (0, 0, 512, 512)

    img_norm = img_input / 255.0
    img_tensor = torch.tensor(np.transpose(img_norm, (2,0,1)), dtype=torch.float32).unsqueeze(0).to(device)
    
    with torch.no_grad():
        pred = torch.sigmoid(model(img_tensor))[0,0].cpu().numpy()

    x, y, w_pad, h_pad = pad_info
    if params['thresh_mode'] == "Otsu (Auto)":
        pred_uint8 = (pred * 255).astype(np.uint8)
        valid_area = pred_uint8[y:y+h_pad, x:x+w_pad]
        val, _ = cv2.threshold(valid_area, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        final_thresh = val / 255.0
    else:
        final_thresh = params['manual_val']

    binary = (pred > final_thresh).astype(np.uint8)
    mask = np.zeros_like(binary)
    mask[y:y+h_pad, x:x+w_pad] = 1
    binary = binary * mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    overlay = img_input.copy()
    
    crack_count = 0
    total_cm = 0
    max_width_mm = 0.0

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 30: continue
        
        component = (labels == i).astype(np.uint8)
        cnts, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue
        
        if params['use_solidity']:
            hull = cv2.convexHull(cnts[0])
            hull_area = cv2.contourArea(hull)
            solidity = float(stats[i, cv2.CC_STAT_AREA]) / hull_area if hull_area > 0 else 0
            if solidity > params['solidity_thresh']: continue

        crack_count += 1
        skel = skeletonize(component).astype(np.uint8)
        len_px = np.sum(skel)
        total_cm += len_px * params['cm_per_pixel']

        width_text = ""
        if params['use_width']:
            dist_transform = cv2.distanceTransform(component, cv2.DIST_L2, 5)
            w_mm = np.max(dist_transform * skel) * 2 * (params['cm_per_pixel'] * 10)
            if w_mm > max_width_mm: max_width_mm = w_mm
            width_text = f" ({w_mm:.1f}mm)"

        cv2.drawContours(overlay, cnts, -1, (255, 0, 0), 2)
        M = cv2.moments(cnts[0])
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(overlay, f"R{crack_count}{width_text}", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

    status_txt, deskripsi = classify_status(max_width_mm)
    
    return {
        "overlay": overlay,
        "img_input": img_input,
        "crack_count": crack_count,
        "total_cm": total_cm,
        "max_width_mm": max_width_mm,
        "status_txt": status_txt,
        "deskripsi": deskripsi
    }

# ==================================================
# PDF GENERATOR FUNCTION
# ==================================================
def generate_pdf_report(project_name, inspector_name, results_data):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(190, 10, txt="LAPORAN INSPEKSI KERETAKAN STRUKTUR", ln=True, align='C')
    pdf.ln(5)
    
    pdf.set_font("Arial", '', 12)
    pdf.cell(100, 8, txt=f"Nama Proyek   : {project_name if project_name else '-'}", ln=False)
    pdf.cell(90, 8, txt=f"Tanggal Cetak : {datetime.now().strftime('%d %B %Y')}", ln=True)
    pdf.cell(190, 8, txt=f"Inspektur         : {inspector_name if inspector_name else '-'}", ln=True)
    pdf.ln(10)
    
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(65, 10, 'Nama File', 1, 0, 'C')
    pdf.cell(25, 10, 'Retakan', 1, 0, 'C')
    pdf.cell(35, 10, 'Panjang (cm)', 1, 0, 'C')
    pdf.cell(35, 10, 'Lebar (mm)', 1, 0, 'C')
    pdf.cell(30, 10, 'Status', 1, 1, 'C')
    
    pdf.set_font("Arial", '', 10)
    for res in results_data:
        file_name = (res['Nama File'][:28] + '..') if len(res['Nama File']) > 30 else res['Nama File']
        pdf.cell(65, 10, file_name, 1)
        pdf.cell(25, 10, str(res['Jumlah Retakan']), 1, 0, 'C')
        pdf.cell(35, 10, str(res['Total Panjang (cm)']), 1, 0, 'C')
        pdf.cell(35, 10, str(res['Lebar Maksimum (mm)']), 1, 0, 'C')
        pdf.cell(30, 10, res['Status'], 1, 1, 'C')
        
    pdf.ln(10)
    pdf.set_font("Arial", 'I', 10)
    pdf.cell(190, 10, txt="*Laporan ini digenerate secara otomatis oleh DeepCrack System.", ln=True)
    
    pdf.add_page()
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(190, 10, txt="LAMPIRAN VISUAL HASIL DETEKSI", ln=True, align='C')
    pdf.ln(5)
    
    for res in results_data:
        pdf.set_font("Arial", 'B', 11)
        pdf.cell(190, 8, txt=f"File: {res['Nama File']} | Status: {res['Status']}", ln=True)
        
        combined_img = np.hstack((res['img_input'], res['overlay']))
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
            Image.fromarray(combined_img).save(tmp_file.name)
            tmp_path = tmp_file.name
        
        pdf.image(tmp_path, w=170)
        pdf.ln(5)
        os.remove(tmp_path)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
        pdf.output(tmp_pdf.name)
        tmp_pdf_path = tmp_pdf.name
        
    with open(tmp_pdf_path, "rb") as f:
        pdf_bytes = f.read()
        
    os.remove(tmp_pdf_path)
    return pdf_bytes

# ==================================================
# SESSION STATE INIT
# ==================================================
if 'saved_params' not in st.session_state:
    st.session_state.saved_params = {}  # {filename: params_dict}

# ==================================================
# HEADER
# ==================================================
st.markdown("""
<div class="header-box">
    <p class="main-title">DeepCrack Enterprise</p>
    <div class="sub-title">Sistem Deteksi Retakan dan Report Generator Otomatis</div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# SIDEBAR (CONTROL PANEL)
# ==================================================
with st.sidebar:
    st.header("Info Administrasi")
    project_name = st.text_input("Nama Proyek / Gedung", "Gedung Gunadarma F4")
    inspector_name = st.text_input("Nama Inspektur", "Amellia")
    
    st.divider()
    st.header("Data Input")
    uploaded_files = st.file_uploader("Upload Gambar (Bisa banyak sekaligus)", 
                                     type=["jpg","jpeg","png"], 
                                     accept_multiple_files=True)
    
    st.divider()
    st.header("Mode Aplikasi")
    app_mode = st.radio("Pilih Mode Operasi:", ["Preview & Tuning (1 Gambar)", "Jalankan Batch Processing"])
    
    st.divider()
    st.header("Parameter Tuning")
    params = {
        'use_letterbox': st.checkbox("Aktifkan Letterboxing", value=False),
        'use_solidity': st.checkbox("Filter Objek Padat", value=True),
        'solidity_thresh': st.slider("Sensitivitas Filter", 0.1, 0.9, 0.45) if st.session_state.get('use_solidity', True) else 0.45,
        'use_width': st.checkbox("Hitung Lebar (mm)", value=True),
        'use_clahe': st.checkbox("CLAHE (Tingkatkan Kontras)", value=False),
        'clahe_clip': st.slider("CLAHE Clip Limit", 1.0, 8.0, 3.0, 0.5) if st.session_state.get('use_clahe', False) else 3.0,
        'clahe_tile': st.select_slider("CLAHE Tile Size", options=[4, 8, 16], value=8) if st.session_state.get('use_clahe', False) else 8,
        'cm_per_pixel': st.number_input("Kalibrasi (cm/px)", value=0.0400, format="%.4f"),
        'thresh_mode': st.radio("Metode Threshold", ["Otsu (Auto)", "Manual"]),
        'manual_val': 0.5
    }
    
    if params['thresh_mode'] == "Manual":
        params['manual_val'] = st.slider("Nilai Threshold Manual", 0.0, 1.0, 0.5, 0.05)

# ==================================================
# MAIN LOGIC
# ==================================================
if uploaded_files and model:
    
    # ------------------------------------------------
    # MODE 1: PREVIEW & TUNING
    # ------------------------------------------------
    if app_mode == "Preview & Tuning (1 Gambar)":
        st.subheader("Mode Live Tuning")
        st.info("Atur parameter untuk setiap foto lalu klik **Simpan Parameter** sebelum pindah ke foto berikutnya. Batch Processing akan memakai parameter yang sudah disimpan per foto.")
        
        file_dict = {f.name: f for f in uploaded_files}
        selected_file_name = st.selectbox("Pilih Gambar untuk Preview:", list(file_dict.keys()))

        # Badge status simpan
        if selected_file_name in st.session_state.saved_params:
            st.success(f"Parameter untuk **{selected_file_name}** sudah disimpan.")
        else:
            st.warning(f"Parameter untuk **{selected_file_name}** belum disimpan.")

        img_np = np.array(Image.open(file_dict[selected_file_name]).convert("RGB"))
        
        with st.spinner("Merender Preview..."):
            res = analyze_image(img_np, params)
            c1, c2 = st.columns(2)
            with c1: st.image(res['img_input'], caption="Gambar Input", use_container_width=True)
            with c2: st.image(res['overlay'], caption="Hasil Deteksi Real-time", use_container_width=True)
            
            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Retakan", res['crack_count'])
            m2.metric("Panjang Total", f"{res['total_cm']:.2f} cm")
            m3.metric("Lebar Maks", f"{res['max_width_mm']:.2f} mm" if params['use_width'] else "N/A")
            m4.metric("Status", res['status_txt'])
            if res['deskripsi']:
                m4.caption(res['deskripsi'])

        st.divider()

        # ---- TOMBOL SIMPAN PARAMETER ----
        col_save, col_save_all, col_reset = st.columns(3)

        with col_save:
            if st.button("Simpan Parameter untuk Foto Ini", type="primary", use_container_width=True):
                st.session_state.saved_params[selected_file_name] = params.copy()
                st.success(f"Parameter untuk **{selected_file_name}** berhasil disimpan!")
                st.rerun()

        with col_save_all:
            if st.button("Simpan untuk Semua Foto", use_container_width=True):
                for fname in file_dict.keys():
                    st.session_state.saved_params[fname] = params.copy()
                st.success("Parameter saat ini diterapkan ke semua foto!")
                st.rerun()

        with col_reset:
            if st.button("Reset Semua Parameter Tersimpan", use_container_width=True):
                st.session_state.saved_params = {}
                st.warning("Semua parameter tersimpan telah dihapus.")
                st.rerun()

        # ---- TABEL STATUS SIMPAN ----
        st.subheader("Status Parameter Per Foto")
        status_rows = []
        for fname in file_dict.keys():
            if fname in st.session_state.saved_params:
                p = st.session_state.saved_params[fname]
                status_rows.append({
                    "Nama File": fname,
                    "Tersimpan": "Ya",
                    "CLAHE": "ON" if p.get('use_clahe') else "OFF",
                    "Threshold": p.get('thresh_mode', '-'),
                    "Sensitivitas": p.get('solidity_thresh', '-'),
                    "Kalibrasi (cm/px)": p.get('cm_per_pixel', '-'),
                })
            else:
                status_rows.append({
                    "Nama File": fname,
                    "Tersimpan": "Belum",
                    "CLAHE": "-",
                    "Threshold": "-",
                    "Sensitivitas": "-",
                    "Kalibrasi (cm/px)": "-",
                })
        st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    # ------------------------------------------------
    # MODE 2: BATCH PROCESSING & REPORT GENERATOR
    # ------------------------------------------------
    elif app_mode == "Jalankan Batch Processing":
        st.subheader("Rekapitulasi dan Pembuatan Laporan")

        # Cek foto yang belum punya parameter tersimpan
        file_dict = {f.name: f for f in uploaded_files}
        unsaved = [f for f in file_dict.keys() if f not in st.session_state.saved_params]
        if unsaved:
            st.warning(f"{len(unsaved)} foto belum punya parameter tersimpan: **{', '.join(unsaved)}**. Foto tersebut akan memakai parameter sidebar saat ini.")
        else:
            st.success("Semua foto sudah punya parameter tersimpan masing-masing!")
        
        if st.button("Mulai Proses Laporan", type="primary"):
            all_results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Memproses [{idx+1}/{len(uploaded_files)}]: {uploaded_file.name}")
                img_np = np.array(Image.open(uploaded_file).convert("RGB"))
                
                # Pakai parameter tersimpan per foto, fallback ke sidebar jika belum disimpan
                photo_params = st.session_state.saved_params.get(uploaded_file.name, params)
                res = analyze_image(img_np, photo_params)
                
                all_results.append({
                    "Nama File": uploaded_file.name,
                    "Jumlah Retakan": res['crack_count'],
                    "Total Panjang (cm)": round(res['total_cm'], 2),
                    "Lebar Maksimum (mm)": round(res['max_width_mm'], 2) if photo_params['use_width'] else "N/A",
                    "Status": res['status_txt'],
                    "img_input": res['img_input'],
                    "overlay": res['overlay']
                })
                
                progress_bar.progress((idx + 1) / len(uploaded_files))

            status_text.success("Semua gambar selesai diproses!")
            
            st.divider()
            df = pd.DataFrame([{k: v for k, v in d.items() if k not in ['img_input', 'overlay']} for d in all_results])
            st.dataframe(df, use_container_width=True)

            with st.spinner("Menyusun Dokumen PDF..."):
                pdf_bytes = generate_pdf_report(project_name, inspector_name, all_results)

            st.success("Laporan berhasil disusun!")
            
            c_csv, c_xls, c_pdf = st.columns(3)
            
            c_csv.download_button("Download Data (CSV)", df.to_csv(index=False).encode('utf-8'), "rekap.csv", "text/csv", use_container_width=True)
            
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                df.to_excel(writer, index=False)
            c_xls.download_button("Download Data (Excel)", buffer.getvalue(), "rekap.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
            
            c_pdf.download_button("Download Laporan PDF", pdf_bytes, f"Laporan_Inspeksi_{datetime.now().strftime('%Y%m%d')}.pdf", "application/pdf", use_container_width=True)

    if torch.cuda.is_available(): torch.cuda.empty_cache()
    gc.collect()

else:
    st.info("Silakan unggah satu atau beberapa gambar retakan di panel sebelah kiri untuk memulai.")
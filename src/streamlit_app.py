import io
import os
import tempfile
from collections import Counter

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Analyse Caryotype",
    page_icon="🔬",
    layout="centered"
)

st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    section[data-testid="stSidebar"] { display: none; }
</style>
""", unsafe_allow_html=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_models():
    yolo = YOLO("best_yolo.pt")
    vit  = timm.create_model(
        'vit_base_patch16_224',
        pretrained=False,
        num_classes=24
    )
    vit.load_state_dict(
        torch.load("best_vit.pth", map_location=DEVICE)
    )
    vit = vit.to(DEVICE)
    vit.eval()
    return yolo, vit

st.markdown("""
<div style='text-align:center; padding: 1rem 0'>
    <h1>🔬 Détection d'Anomalies Chromosomiques</h1>
    <p style='color:gray; font-size:1.1rem'>
        Uploadez une image de karyotype pour analyser les chromosomes
    </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

uploaded_file = st.file_uploader(
    "Choisir une image de karyotype",
    type=["jpg", "jpeg", "png", "bmp"],
    label_visibility="visible"
)

if uploaded_file is not None:
    img_bytes   = uploaded_file.getvalue()
    img_preview = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    col_prev, col_btn = st.columns([2, 1])
    with col_prev:
        st.image(img_preview, caption="✅ Image chargée", width=350)
    with col_btn:
        st.markdown("<br><br>", unsafe_allow_html=True)
        analyser = st.button(
            "🔬 Analyser le karyotype",
            type="primary",
            use_container_width=True
        )

    if analyser:
        with st.spinner("⏳ Chargement des modèles..."):
            yolo_model, vit_model = load_models()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(img_bytes)
            tmp_path = tmp.name

        img     = Image.open(tmp_path).convert("RGB")
        img_arr = np.array(img)

        # ── Détection YOLO ──
        with st.spinner("🔍 Détection YOLO en cours..."):
            results = yolo_model(tmp_path, conf=0.5, iou=0.6)[0]

        detections = []
        for box in results.boxes:
            cls_id   = int(box.cls.item())
            cls_name = yolo_model.names[cls_id]
            conf     = float(box.conf.item())
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "class_id": cls_id,
                "class"   : cls_name,
                "conf"    : conf,
                "bbox"    : (x1, y1, x2, y2)
            })

        st.info(f"✅ YOLO a détecté **{len(detections)}** chromosomes")

        # ── Classification ViT en BATCH ──
        with st.spinner(f"🧠 Classification de {len(detections)} chromosomes..."):
            crops = []
            for d in detections:
                x1,y1,x2,y2 = d['bbox']
                crop = img.crop((x1,y1,x2,y2)).resize((224,224))
                arr  = torch.tensor(
                    np.array(crop)
                ).permute(2,0,1).float() / 255.0
                crops.append(arr)

            if crops:
                batch = torch.stack(crops).to(DEVICE)
                with torch.no_grad():
                    outputs = vit_model(batch)
                    vit_ids = torch.argmax(outputs, dim=1).cpu().tolist()
                for d, vit_id in zip(detections, vit_ids):
                    d['vit_id'] = vit_id

        # ════════════════════════════════════════════════
        # ANALYSE — Algorithm 1 du paper IEEE Access 2020
        # Basée uniquement sur chr 13, 18, 21, X, Y
        # ════════════════════════════════════════════════
        class_counts = Counter(d['class'] for d in detections)
        total        = len(detections)

        # Compter seulement les chromosomes cibles
        nb_chr13 = class_counts.get('D13', 0)
        nb_chr18 = class_counts.get('E18', 0)
        nb_chr21 = class_counts.get('G21', 0)
        nb_chrX  = class_counts.get('X',   0)
        nb_chrY  = class_counts.get('Y',   0)

        sexe = "Masculin (XY)" if nb_chrY >= 1 else "Féminin (XX)"

        # Algorithme de décision exact du paper
        if total == 47 and nb_chr13 >= 3:
            diagnosis       = "Trisomie 13 — Syndrome de Patau"
            anomalie_detail = f"D13 : {nb_chr13} copies détectées (attendu 2)"
            is_normal       = False
            anomalie_chr    = 'D13'

        elif total == 47 and nb_chr18 >= 3:
            diagnosis       = "Trisomie 18 — Syndrome d'Edwards"
            anomalie_detail = f"E18 : {nb_chr18} copies détectées (attendu 2)"
            is_normal       = False
            anomalie_chr    = 'E18'

        elif total == 47 and nb_chr21 >= 3:
            diagnosis       = "Trisomie 21 — Syndrome de Down"
            anomalie_detail = f"G21 : {nb_chr21} copies détectées (attendu 2)"
            is_normal       = False
            anomalie_chr    = 'G21'

        elif total == 47 and nb_chrX >= 2 and nb_chrY >= 1:
            diagnosis       = "Trisomie XXY — Syndrome de Klinefelter"
            anomalie_detail = f"X : {nb_chrX} copies | Y : {nb_chrY} copie"
            is_normal       = False
            anomalie_chr    = 'X'

        elif total == 45 and nb_chrX == 1 and nb_chrY == 0:
            diagnosis       = "Monosomie X — Syndrome de Turner"
            anomalie_detail = f"X : {nb_chrX} copie détectée (attendu 2)"
            is_normal       = False
            anomalie_chr    = 'X'

        else:
            diagnosis       = "Normal"
            anomalie_detail = ""
            is_normal       = True
            anomalie_chr    = None

        # ── Visualisation — rouge seulement sur le chr anormal ──
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📷 Image originale")
            st.image(img, width=400)

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(img_arr)

        for d in detections:
            x1,y1,x2,y2 = d['bbox']
            cls          = d['class']
            # Rouge uniquement sur le chromosome anormal
            color = "red" if (cls == anomalie_chr) else "green"
            rect  = patches.Rectangle(
                (x1,y1), x2-x1, y2-y1,
                linewidth=1.5, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(x1, y1-3, cls, fontsize=6,
                    color=color, fontweight='bold')

        ax.axis('off')
        ax.set_title(
            f"{'🔴 ANORMAL' if not is_normal else '🟢 NORMAL'} "
            f"— {total} chromosomes détectés",
            fontsize=11, fontweight='bold'
        )

        with col2:
            st.subheader("🔍 Résultat détection")
            st.pyplot(fig)
        plt.close()

        st.markdown("---")

        # ── Résultat principal ──
        if is_normal:
            st.success("## 🟢 KARYOTYPE NORMAL")
        else:
            st.error("## 🔴 KARYOTYPE ANORMAL")
            st.markdown(f"### 🧬 Diagnostic : **{diagnosis}**")
            st.warning(f"⚠️ {anomalie_detail}")

        # ── Métriques ──
        col3, col4, col5 = st.columns(3)
        with col3:
            st.metric("Chromosomes détectés", total,
                      f"{total-46:+d} vs normal (46)")
        with col4:
            st.metric("Diagnostic", "Normal" if is_normal else "Anormal")
        with col5:
            st.metric("Sexe estimé", sexe)

        # ── Graphique chromosomes cibles uniquement ──
        st.markdown("### 📈 Chromosomes cibles (13, 18, 21, X, Y)")
        target_data   = {
            'D13 (Patau)'  : nb_chr13,
            'E18 (Edwards)': nb_chr18,
            'G21 (Down)'   : nb_chr21,
            'X'            : nb_chrX,
            'Y'            : nb_chrY,
        }
        expected_vals = [2, 2, 2, 2, 1]
        bar_colors    = [
            'red' if count != exp else '#1D9E75'
            for (cls, count), exp in zip(target_data.items(), expected_vals)
        ]

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        bars = ax2.bar(target_data.keys(), target_data.values(),
                       color=bar_colors, edgecolor='white')
        ax2.axhline(y=2, color='gray', linestyle='--',
                    linewidth=1, label='Normal (2 copies)')
        ax2.axhline(y=1, color='orange', linestyle=':',
                    linewidth=1, label='Y normal (1 copie)')
        for bar, val in zip(bars, target_data.values()):
            ax2.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.05,
                str(val), ha='center', fontsize=10, fontweight='bold'
            )
        ax2.set_ylabel("Nombre de copies")
        ax2.set_title("Comptage des chromosomes cibles")
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        os.unlink(tmp_path)

else:
    st.markdown("""
    <div style='text-align:center; padding: 2rem;
                background:#f8f9fa; border-radius:10px;
                border: 1px solid #dee2e6'>
        <h3>👆 Uploadez une image pour commencer</h3>
        <p style='color:gray'>Formats acceptés : JPG, PNG, BMP</p>
    </div>
    """, unsafe_allow_html=True)
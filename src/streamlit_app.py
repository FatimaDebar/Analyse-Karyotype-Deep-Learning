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

NORMAL_COUNT = {
    'A1':2,'A2':2,'A3':2,'B4':2,'B5':2,
    'C6':2,'C7':2,'C8':2,'C9':2,'C10':2,'C11':2,'C12':2,
    'D13':2,'D14':2,'D15':2,
    'E16':2,'E17':2,'E18':2,
    'F19':2,'F20':2,
    'G21':2,'G22':2,
    'X':2,'Y':0
}

# Mapping ViT ID → Nom classe YOLO
VIT_TO_YOLO = {
    0 : 'A1',   # Class_1
    1 : 'C10',  # Class_10
    2 : 'C11',  # Class_11
    3 : 'C12',  # Class_12
    4 : 'D13',  # Class_13
    5 : 'D14',  # Class_14
    6 : 'D15',  # Class_15
    7 : 'E16',  # Class_16
    8 : 'E17',  # Class_17
    9 : 'E18',  # Class_18
    10: 'F19',  # Class_19
    11: 'A2',   # Class_2
    12: 'F20',  # Class_20
    13: 'G21',  # Class_21
    14: 'G22',  # Class_22
    15: 'A3',   # Class_3
    16: 'B4',   # Class_4
    17: 'B5',   # Class_5
    18: 'C6',   # Class_6
    19: 'C7',   # Class_7
    20: 'C8',   # Class_8
    21: 'C9',   # Class_9
    22: 'X',    # Class_X
    23: 'Y',    # Class_Y
}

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
                    d['vit_id']    = vit_id
                    d['vit_class'] = VIT_TO_YOLO[vit_id]

        # ── Analyse basée sur YOLO uniquement ──
# YOLO est entraîné sur karyotypes complets → plus fiable que ViT ici
class_counts = Counter(d['class'] for d in detections)
nb_Y         = class_counts.get('Y', 0)
sexe         = "Masculin (XY)" if nb_Y >= 1 else "Féminin (XX)"

anomalies = []
for cls, expected in NORMAL_COUNT.items():
    detected = class_counts.get(cls, 0)
    if cls == 'Y' and nb_Y == 1: continue
    if cls == 'X' and nb_Y == 1 and detected == 1: continue
    if detected > expected + 1:
        # Tolérance ±1 pour éviter faux positifs
        anomalies.append(
            f"**{cls}** : TRISOMIE ({detected} détectés, attendu {expected})"
        )
    elif detected == 0:
        anomalies.append(f"**{cls}** : ABSENT")
    elif detected < expected - 1:
        # Tolérance ±1
        anomalies.append(
            f"**{cls}** : MONOSOMIE ({detected} détecté, attendu {expected})"
        )

        # ── Anomalies ──
        anomalies = []
        for cls, expected in NORMAL_COUNT.items():
            detected = vit_counts.get(cls, 0)
            if cls == 'Y' and nb_Y == 1: continue
            if cls == 'X' and nb_Y == 1 and detected == 1: continue
            if detected > expected:
                anomalies.append(
                    f"**{cls}** : TRISOMIE ({detected} détectés, attendu {expected})"
                )
            elif detected == 0:
                anomalies.append(f"**{cls}** : ABSENT (0 détecté)")
            elif detected < expected:
                anomalies.append(
                    f"**{cls}** : MONOSOMIE ({detected} détecté, attendu {expected})"
                )

        # ── Visualisation ──
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📷 Image originale")
            st.image(img, width=400)

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(img_arr, cmap='gray')
        for d in detections:
            x1,y1,x2,y2 = d['bbox']
            vit_cls  = d.get('vit_class', d['class'])
            detected = vit_counts.get(vit_cls, 0)
            expected = NORMAL_COUNT.get(vit_cls, 2)
            color    = "red" if detected != expected else "green"
            rect = patches.Rectangle(
                (x1,y1), x2-x1, y2-y1,
                linewidth=1.5, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(x1, y1-3, vit_cls, fontsize=6,
                    color=color, fontweight='bold')
        ax.axis('off')
        ax.set_title(
            f"{'🔴 ANORMAL' if anomalies else '🟢 NORMAL'} "
            f"— {len(detections)} chromosomes",
            fontsize=11, fontweight='bold'
        )
        with col2:
            st.subheader("🔍 Résultat YOLO + ViT")
            st.pyplot(fig)
        plt.close()

        st.markdown("---")

        if anomalies:
            st.error("## 🔴 KARYOTYPE ANORMAL")
            st.markdown("### ⚠️ Anomalies :")
            for a in anomalies:
                st.warning(a)
        else:
            st.success("## 🟢 KARYOTYPE NORMAL")

        col3, col4, col5 = st.columns(3)
        with col3:
            st.metric("Chromosomes détectés", len(detections),
                      f"{len(detections)-46:+d} vs normal")
        with col4:
            st.metric("Anomalies", len(anomalies))
        with col5:
            st.metric("Sexe estimé", sexe)

        st.markdown("### 📈 Distribution (ViT)")
        if vit_counts:
            fig2, ax2 = plt.subplots(figsize=(14, 4))
            cls_names = sorted(vit_counts.keys())
            counts    = [vit_counts[c] for c in cls_names]
            colors    = [
                'red' if vit_counts[c] != NORMAL_COUNT.get(c, 2)
                else '#1D9E75' for c in cls_names
            ]
            bars = ax2.bar(cls_names, counts, color=colors, edgecolor='white')
            ax2.axhline(y=2, color='gray', linestyle='--',
                        linewidth=1, label='Normal (2)')
            for bar, val in zip(bars, counts):
                ax2.text(
                    bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.05,
                    str(val), ha='center', fontsize=8
                )
            ax2.set_ylabel("Nombre de copies")
            ax2.legend()
            ax2.tick_params(axis='x', rotation=45)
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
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
    page_title="🔬 Analyse Caryotype",
    page_icon="🔬",
    layout="wide"
)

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

# ── Header ──
st.title("🔬 Détection d'Anomalies Chromosomiques")
st.markdown("Uploadez une image de karyotype puis cliquez sur **Analyser**.")
st.markdown("---")

# ── Sidebar ──
with st.sidebar:
    st.header("⚙️ Paramètres")
    conf_threshold = st.slider("Seuil confiance YOLO", 0.1, 0.9, 0.4, 0.05)
    st.markdown("---")
    st.markdown("**Modèles :**")
    st.markdown("- 🔍 YOLOv8 — Détection")
    st.markdown("- 🧠 ViT-B/16 — Classification")
    st.markdown("---")
    st.markdown("**Anomalies détectables :**")
    st.markdown("- Trisomie (3 copies)")
    st.markdown("- Monosomie (1 copie)")
    st.markdown("- Chromosome absent")

# ── Upload ──
uploaded_file = st.file_uploader(
    "📤 Choisir une image de karyotype",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded_file is not None:
    img_bytes    = uploaded_file.getvalue()
    img_preview  = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    st.image(img_preview, caption="✅ Image chargée", width=350)

    if st.button("🔬 Analyser le karyotype", type="primary", use_container_width=True):

        # ── Chargement modèles ──
        with st.spinner("⏳ Chargement des modèles..."):
            yolo_model, vit_model = load_models()

        # Sauvegarder temporairement
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(img_bytes)
            tmp_path = tmp.name

        img     = Image.open(tmp_path).convert("RGB")
        img_arr = np.array(img)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📷 Image originale")
            st.image(img, width=400)

        # ── Détection YOLO ──
        with st.spinner("🔍 Détection YOLO en cours..."):
            results = yolo_model(tmp_path, conf=conf_threshold, iou=0.4)[0]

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
        with st.spinner(f"🧠 Classification ViT ({len(detections)} chromosomes)..."):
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

        # ── Analyse anomalies ──
        class_counts = Counter(d['class'] for d in detections)
        nb_Y         = class_counts.get('Y', 0)
        sexe         = "Masculin (XY)" if nb_Y >= 1 else "Féminin (XX)"

        anomalies = []
        for cls, expected in NORMAL_COUNT.items():
            detected = class_counts.get(cls, 0)
            if cls == 'Y' and nb_Y == 1: continue
            if cls == 'X' and nb_Y == 1 and detected == 1: continue
            if detected > expected:
                anomalies.append(
                    f"**{cls}** : TRISOMIE "
                    f"({detected} détectés, attendu {expected})"
                )
            elif detected == 0:
                anomalies.append(f"**{cls}** : ABSENT (0 détecté)")
            elif detected < expected:
                anomalies.append(
                    f"**{cls}** : MONOSOMIE "
                    f"({detected} détecté, attendu {expected})"
                )

        # ── Visualisation bounding boxes ──
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(img_arr, cmap='gray')
        for d in detections:
            x1,y1,x2,y2 = d['bbox']
            cls          = d['class']
            detected     = class_counts[cls]
            expected     = NORMAL_COUNT.get(cls, 2)
            color        = "red" if detected != expected else "green"
            rect = patches.Rectangle(
                (x1,y1), x2-x1, y2-y1,
                linewidth=1.5, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(x1, y1-3, cls, fontsize=6,
                    color=color, fontweight='bold')
        ax.axis('off')
        ax.set_title(
            f"{'🔴 ANORMAL' if anomalies else '🟢 NORMAL'} "
            f"— {len(detections)} chromosomes détectés",
            fontsize=12, fontweight='bold'
        )

        with col2:
            st.subheader("🔍 Résultat détection")
            st.pyplot(fig)
        plt.close()

        st.markdown("---")

        # ── Résultat principal ──
        if anomalies:
            st.error("## 🔴 KARYOTYPE ANORMAL")
            st.markdown("### ⚠️ Anomalies détectées :")
            for a in anomalies:
                st.warning(a)
        else:
            st.success("## 🟢 KARYOTYPE NORMAL — Aucune anomalie détectée")

        # ── Métriques ──
        col3, col4, col5 = st.columns(3)
        with col3:
            delta = len(detections) - 46
            st.metric(
                "Chromosomes détectés",
                len(detections),
                f"{delta:+d} vs normal (46)"
            )
        with col4:
            st.metric("Anomalies détectées", len(anomalies))
        with col5:
            st.metric("Sexe estimé", sexe)

        # ── Graphique distribution ──
        st.markdown("### 📈 Distribution des chromosomes")
        if class_counts:
            fig2, ax2 = plt.subplots(figsize=(14, 4))
            cls_names = sorted(class_counts.keys())
            counts    = [class_counts[c] for c in cls_names]
            colors    = [
                'red' if class_counts[c] != NORMAL_COUNT.get(c, 2)
                else '#1D9E75'
                for c in cls_names
            ]
            bars = ax2.bar(cls_names, counts,
                           color=colors, edgecolor='white')
            ax2.axhline(y=2, color='gray', linestyle='--',
                        linewidth=1, label='Normal (2 copies)')
            for bar, val in zip(bars, counts):
                ax2.text(
                    bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.05,
                    str(val), ha='center', fontsize=8
                )
            ax2.set_title("Nombre de copies par chromosome")
            ax2.set_ylabel("Nombre de copies")
            ax2.legend()
            ax2.tick_params(axis='x', rotation=45)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

        os.unlink(tmp_path)

else:
    st.info("👆 Uploadez une image de karyotype pour commencer !")
    st.markdown("""
    ### Comment ça marche :
    1. 📤 **Upload** une image de karyotype
    2. 🔬 **Cliquez** sur Analyser
    3. 🔍 **YOLO** détecte chaque chromosome
    4. 🧠 **ViT** classifie chaque chromosome
    5. 📊 **Résultat** : Normal ✅ ou Anormal ⚠️
    """)
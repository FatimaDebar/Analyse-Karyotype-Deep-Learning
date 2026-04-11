import streamlit as st
import torch
import timm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from ultralytics import YOLO
import tempfile
import os
from collections import Counter

st.set_page_config(
    page_title="🔬 Analyse Caryotype",
    page_icon="🔬",
    layout="wide"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORMAL_COUNT = {
    0:2, 1:2, 2:2, 3:2, 4:2, 5:2, 6:2, 7:2,
    8:2, 9:2, 10:2, 11:2, 12:2, 13:2, 14:2,
    15:2, 16:2, 17:2, 18:2, 19:2, 20:2, 21:2,
    22:2, 23:0
}

# ── Chargement des modèles ──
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
st.markdown("Uploadez une image de karyotype pour analyser les chromosomes.")
st.markdown("---")

# ── Sidebar ──
with st.sidebar:
    st.header("⚙️ Paramètres")
    conf_threshold = st.slider(
        "Seuil confiance YOLO",
        0.1, 0.9, 0.4, 0.05
    )
    st.markdown("---")
    st.markdown("**Modèles :**")
    st.markdown("- 🔍 YOLOv8 — Détection")
    st.markdown("- 🧠 ViT-B/16 — Classification")

# ── Upload ──
uploaded_file = st.file_uploader(
    "Choisir une image de karyotype",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded_file:
    # Charger modèles
    with st.spinner("⏳ Chargement des modèles..."):
        yolo_model, vit_model = load_models()

    # Sauvegarder temporairement
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    img     = Image.open(tmp_path).convert("RGB")
    img_arr = np.array(img)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📷 Image originale")
        st.image(img, use_column_width=True)

    # ── Détection YOLO ──
    with st.spinner("🔍 Détection en cours..."):
        results    = yolo_model(tmp_path, conf=conf_threshold, iou=0.4)[0]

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

    # ── Classification ViT ──
    with st.spinner("🧠 Classification ViT en cours..."):
        for d in detections:
            x1,y1,x2,y2 = d['bbox']
            pad  = 5
            x1   = max(0, x1-pad)
            y1   = max(0, y1-pad)
            x2   = min(img_arr.shape[1], x2+pad)
            y2   = min(img_arr.shape[0], y2+pad)
            crop = img.crop((x1, y1, x2, y2)).resize((224, 224))
            arr  = torch.tensor(
                np.array(crop)
            ).permute(2,0,1).unsqueeze(0).float() / 255.0
            arr  = arr.to(DEVICE)
            with torch.no_grad():
                out    = vit_model(arr)
                vit_id = int(torch.argmax(out, dim=1).item())
            d['vit_class_id'] = vit_id

    # ── Analyse anomalies ──
    class_counts = Counter(d['class_id'] for d in detections)
    nb_Y         = class_counts.get(23, 0)
    sexe         = "Masculin (XY)" if nb_Y >= 1 else "Féminin (XX)"

    anomalies = []
    for cls_id, expected in NORMAL_COUNT.items():
        detected = class_counts.get(cls_id, 0)
        cls_name = yolo_model.names[cls_id]
        if cls_id == 23 and nb_Y == 1: continue
        if cls_id == 22 and nb_Y == 1 and detected == 1: continue
        if detected > expected:
            anomalies.append(f"**{cls_name}** : TRISOMIE ({detected} détectés, attendu {expected})")
        elif detected < expected and detected == 0:
            anomalies.append(f"**{cls_name}** : ABSENT (0 détecté)")
        elif detected < expected:
            anomalies.append(f"**{cls_name}** : MONOSOMIE ({detected} détecté, attendu {expected})")

    # ── Visualisation ──
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img_arr, cmap='gray')
    for d in detections:
        x1,y1,x2,y2 = d['bbox']
        cls_id       = d['class_id']
        detected     = class_counts[cls_id]
        expected     = NORMAL_COUNT.get(cls_id, 2)
        color        = "red" if detected != expected else "green"
        rect = patches.Rectangle(
            (x1,y1), x2-x1, y2-y1,
            linewidth=1.5, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(x1, y1-3, d['class'], fontsize=6,
                color=color, fontweight='bold')
    ax.axis('off')
    ax.set_title(
        f"{'🔴 ANORMAL' if anomalies else '🟢 NORMAL'} — {len(detections)} chromosomes",
        fontsize=12, fontweight='bold'
    )

    with col2:
        st.subheader("🔍 Détection YOLO + ViT")
        st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Résultat ──
    if anomalies:
        st.error("## 🔴 KARYOTYPE ANORMAL")
        st.markdown("### ⚠️ Anomalies détectées :")
        for a in anomalies:
            st.warning(a)
    else:
        st.success("## 🟢 KARYOTYPE NORMAL")

    # ── Métriques ──
    col3, col4, col5 = st.columns(3)
    with col3:
        st.metric("Chromosomes détectés", len(detections),
                  f"{len(detections)-46:+d} vs normal")
    with col4:
        st.metric("Anomalies", len(anomalies))
    with col5:
        st.metric("Sexe estimé", sexe)

    # ── Graphique distribution ──
    st.markdown("### 📈 Distribution des chromosomes")
    fig2, ax2 = plt.subplots(figsize=(14, 4))
    cls_names = [yolo_model.names[i] for i in sorted(class_counts.keys())]
    counts    = [class_counts[i] for i in sorted(class_counts.keys())]
    colors    = [
        'red' if class_counts[i] != NORMAL_COUNT.get(i, 2) else '#1D9E75'
        for i in sorted(class_counts.keys())
    ]
    ax2.bar(cls_names, counts, color=colors, edgecolor='white')
    ax2.axhline(y=2, color='gray', linestyle='--', linewidth=1, label='Normal (2)')
    ax2.set_title("Copies par chromosome")
    ax2.set_ylabel("Nombre de copies")
    ax2.legend()
    ax2.tick_params(axis='x', rotation=45)
    st.pyplot(fig2)
    plt.close()

    os.unlink(tmp_path)

else:
    st.info("👆 Uploadez une image de karyotype pour commencer !")
    st.markdown("""
    ### Comment ça marche :
    1. **Upload** une image de karyotype
    2. **YOLO** détecte chaque chromosome
    3. **ViT** classifie chaque chromosome
    4. **Analyse** automatique des anomalies
    """)
import streamlit as st
import torch
import timm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from ultralytics import YOLO
from collections import Counter
import tempfile
import os

# ── Configuration page ──
st.set_page_config(
    page_title=" Détection Anomalies Chromosomiques",
    page_icon="🔬",
    layout="wide"
)

# ── CSS personnalisé ──
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        color: #1D9E75;
        padding: 1rem 0;
    }
    .result-normal {
        background-color: #d4edda;
        border: 2px solid #1D9E75;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        color: #155724;
    }
    .result-abnormal {
        background-color: #f8d7da;
        border: 2px solid #D85A30;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

# ── Constantes ──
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

ANOMALY_DESCRIPTIONS = {
    'G21': 'Trisomie 21 → Syndrome de Down',
    'E18': 'Trisomie 18 → Syndrome d\'Edwards',
    'D13': 'Trisomie 13 → Syndrome de Patau',
    'X'  : 'Anomalie chromosome X → Syndrome de Turner/Klinefelter',
}

# ── Chargement des modèles ──
@st.cache_resource
def load_models():
    with st.spinner(" Chargement des modèles..."):
        # YOLO
        yolo = YOLO("models/best_yolo.pt")

        # ViT
        vit = timm.create_model(
            'vit_base_patch16_224',
            pretrained=False,
            num_classes=24
        )
        vit.load_state_dict(
            torch.load("models/best_vit.pth", map_location=DEVICE)
        )
        vit = vit.to(DEVICE)
        vit.eval()
    return yolo, vit

# ── Header ──
st.markdown('<div class="main-header"> Détection d\'Anomalies Chromosomiques</div>',
            unsafe_allow_html=True)
st.markdown("---")

# ── Sidebar ──
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/8/88/Human_karyotype_with_bands_and_sub-bands.png/440px-Human_karyotype_with_bands_and_sub-bands.png",
             caption="Karyotype humain normal")
    st.markdown("---")
    st.header(" Paramètres")
    conf_threshold = st.slider(
        "Seuil de confiance YOLO",
        min_value=0.1, max_value=0.9,
        value=0.4, step=0.05
    )
    st.markdown("---")
    st.markdown("###  Modèles utilisés")
    st.markdown("-  **YOLOv8n** — Détection chromosomes")
    st.markdown("-  **ViT-B/16** — Classification (93.67%)")
    st.markdown("---")
    st.markdown("###  Anomalies détectables")
    st.markdown("- **Trisomie** : 3 copies d'un chromosome")
    st.markdown("- **Monosomie** : 1 seule copie")
    st.markdown("- **Absent** : chromosome manquant")

# ── Upload image ──
st.markdown("###  Uploader une image de karyotype")
uploaded_file = st.file_uploader(
    "Formats acceptés : JPG, PNG, BMP",
    type=['jpg', 'jpeg', 'png', 'bmp']
)

if uploaded_file is not None:

    # Charger les modèles
    model_yolo, model_vit = load_models()

    # Sauvegarder temporairement
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    img     = Image.open(tmp_path).convert("RGB")
    img_arr = np.array(img)

    # ── Afficher image originale ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📷 Image originale")
        st.image(img, use_column_width=True)

    # ── Détection YOLO ──
    with st.spinner(" Analyse en cours..."):
        results     = model_yolo(tmp_path, conf=conf_threshold, iou=0.4)[0]

    detections = []
    for box in results.boxes:
        cls_id   = int(box.cls.item())
        cls_name = model_yolo.names[cls_id]
        conf     = float(box.conf.item())
        x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
        detections.append({
            "class": cls_name,
            "conf" : conf,
            "bbox" : (x1, y1, x2, y2)
        })

    # ── Analyse anomalies ──
    class_counts = Counter(d['class'] for d in detections)
    nb_X  = class_counts.get('X', 0)
    nb_Y  = class_counts.get('Y', 0)
    sexe  = "Masculin (XY)" if nb_Y >= 1 else "Féminin (XX)"

    anomalies = []
    for cls, expected in NORMAL_COUNT.items():
        detected = class_counts.get(cls, 0)
        if cls == 'Y' and nb_Y == 1: continue
        if cls == 'X' and nb_Y == 1 and detected == 1: continue
        if detected == 0:
            anomalies.append({
                "chr": cls, "type": "ABSENT",
                "detected": detected, "expected": expected
            })
        elif detected > expected:
            anomalies.append({
                "chr": cls, "type": "TRISOMIE",
                "detected": detected, "expected": expected
            })
        elif detected < expected:
            anomalies.append({
                "chr": cls, "type": "MONOSOMIE",
                "detected": detected, "expected": expected
            })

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
            (x1, y1), x2-x1, y2-y1,
            linewidth=1.5, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(x1, y1-3, cls, fontsize=6,
                color=color, fontweight='bold')
    ax.axis('off')
    status_title = " ANORMAL" if anomalies else " NORMAL"
    ax.set_title(
        f"{status_title} — {len(detections)} chromosomes détectés",
        fontsize=12, fontweight='bold'
    )

    with col2:
        st.markdown("####  Détection YOLO")
        st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Résultat principal ──
    if anomalies:
        st.markdown(
            '<div class="result-abnormal"> KARYOTYPE ANORMAL</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="result-normal"> KARYOTYPE NORMAL</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")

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

    # ── Détails anomalies ──
    if anomalies:
        st.markdown("###  Détails des anomalies")
        for a in anomalies:
            description = ANOMALY_DESCRIPTIONS.get(a['chr'], "")
            msg = f"**{a['chr']}** : {a['type']} — {a['detected']} détecté(s), attendu {a['expected']}"
            if description:
                msg += f" → _{description}_"
            st.warning(msg)

    # ── Comptage chromosomes ──
    st.markdown("###  Comptage par chromosome")
    cols = st.columns(6)
    for i, cls in enumerate(sorted(NORMAL_COUNT.keys())):
        count    = class_counts.get(cls, 0)
        expected = NORMAL_COUNT.get(cls, 2)
        status   = "OK" if count == expected else "NON"
        if cls == 'Y' and nb_Y == 1: status = "Yes"
        if cls == 'X' and nb_Y == 1 and count == 1: status = "Yes"
        with cols[i % 6]:
            color = "normal" if status == "Yes" else "off"
            st.metric(label=cls, value=f"{count}x", delta=status,
                      delta_color=color)

    # ── Graphique distribution ──
    st.markdown("###  Distribution des chromosomes détectés")
    fig2, ax2 = plt.subplots(figsize=(14, 4))
    cls_names = sorted(class_counts.keys())
    counts    = [class_counts[c] for c in cls_names]
    colors    = ['red' if class_counts[c] != NORMAL_COUNT.get(c, 2)
                 else '#1D9E75' for c in cls_names]
    bars = ax2.bar(cls_names, counts, color=colors, edgecolor='white')
    ax2.axhline(y=2, color='gray', linestyle='--',
                linewidth=1, label='Normal (2 copies)')
    ax2.set_title("Nombre de copies par chromosome")
    ax2.set_ylabel("Nombre de copies")
    ax2.legend()
    ax2.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, counts):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.05,
                 str(val), ha='center', fontsize=8)
    st.pyplot(fig2)
    plt.close()

    # Nettoyage
    os.unlink(tmp_path)

else:
    # ── Page d'accueil ──
    st.markdown("---")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("""
        ###  Étape 1 — Upload
        Uploadez une image de karyotype
        au format JPG, PNG ou BMP
        """)
    with col_b:
        st.markdown("""
        ###  Étape 2 — Analyse
        YOLOv8 détecte chaque chromosome
        ViT-B/16 les classifie
        """)
    with col_c:
        st.markdown("""
        ###  Étape 3 — Résultat
        Normal ou Anormal 
        avec détails des anomalies
        """)
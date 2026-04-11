import streamlit as st
import torch
import timm
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import os
from collections import Counter

st.set_page_config(page_title="Analyse Caryotype", layout="wide")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Chargement des modèles ──
@st.cache_resource
def load_models():
    yolo = YOLO("best_yolo.pt")   # modèle YOLO à la racine
    vit = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=24)
    vit.load_state_dict(torch.load("best_vit.pth", map_location=DEVICE))
    vit = vit.to(DEVICE)
    vit.eval()
    return yolo, vit

yolo_model, vit_model = load_models()

# ── Fonction pour prédire avec ViT ──
def classify_vit(img_crop):
    crop = img_crop.resize((224,224))
    crop_tensor = torch.tensor(np.array(crop)).permute(2,0,1).unsqueeze(0).float()/255.0
    crop_tensor = crop_tensor.to(DEVICE)
    with torch.no_grad():
        pred = vit_model(crop_tensor)
        cls_id = int(torch.argmax(pred, dim=1).item())
    return cls_id

# ── Upload image ──
uploaded_file = st.file_uploader("Uploader une image de caryotype", type=["jpg","png","jpeg"])
if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    img = Image.open(tmp_path).convert("RGB")
    st.image(img, caption="Image originale", use_column_width=True)

    # ── Détection YOLO ──
    results = yolo_model(tmp_path)[0]
    st.markdown("### Résultats YOLO")
    st.image(results.plot(), caption="Bounding boxes YOLO")

    # ── Classification ViT sur chaque crop ──
    st.markdown("### Résultats combinés YOLO + ViT")
    vit_classes = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        crop = img.crop((x1, y1, x2, y2))
        vit_cls = classify_vit(crop)
        vit_classes.append(vit_cls)

        st.write(f"YOLO: {yolo_model.names[int(box.cls.item())]} | ViT: {vit_cls}")

    # ── Analyse des anomalies numériques ──
    st.markdown("### Diagnostic automatique")
    counts = Counter(vit_classes)
    anomalies = []
    for cls, count in counts.items():
        if count > 2:
            anomalies.append(f"Trisomie détectée sur chromosome {cls} (3 copies)")
        elif count < 2:
            anomalies.append(f"Monosomie ou absence détectée sur chromosome {cls} ({count} copie)")

    if not anomalies and sum(counts.values()) == 46:
        st.success(" Caryotype normal (46 chromosomes)")
    else:
        st.error("Caryotype anormal")
        for a in anomalies:
            st.write("- " + a)

    os.unlink(tmp_path)

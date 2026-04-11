import streamlit as st
import torch
import timm
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import os

# ── Config Streamlit ──
st.set_page_config(page_title="Analyse Caryotype", layout="wide")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Chargement des modèles ──
@st.cache_resource
def load_models():
    yolo = YOLO("models/best_yolo.pt")
    vit = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=24)
    vit.load_state_dict(torch.load("models/best_vit.pth", map_location=DEVICE))
    vit = vit.to(DEVICE)
    vit.eval()
    return yolo, vit

yolo_model, vit_model = load_models()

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
    st.markdown("### Résultats ViT")
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        crop = img.crop((x1, y1, x2, y2)).resize((224,224))
        crop_tensor = torch.tensor(np.array(crop)).permute(2,0,1).unsqueeze(0).float()/255.0
        crop_tensor = crop_tensor.to(DEVICE)

        with torch.no_grad():
            pred = vit_model(crop_tensor)
            cls_id = int(torch.argmax(pred, dim=1).item())

        st.write(f"Chromosome détecté par YOLO: {yolo_model.names[int(box.cls.item())]} | Classe ViT prédite: {cls_id}")

    os.unlink(tmp_path)

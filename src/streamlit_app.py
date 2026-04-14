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

    .badge-syndrome {
        display: inline-block;
        background: #dc3545;
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 0.5rem;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #495057;
        margin-top: 1rem;
        margin-bottom: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Nombre normal attendu pour chaque classe de chromosome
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
st.markdown("""
<div style='text-align:center; padding: 1rem 0'>
    <h1>🔬 Détection d'Anomalies Chromosomiques</h1>
    <p style='color:gray; font-size:1.1rem'>
        Uploadez une image de karyotype pour analyser les chromosomes
    </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Upload ──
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

        # ── Détection YOLO (paramètres améliorés) ──
        with st.spinner("🔍 Détection YOLO en cours..."):
            results = yolo_model(
                tmp_path,
                conf=0.25,      # plus sensible qu'avant (0.4)
                iou=0.4,        # sépare mieux les chromosomes proches
                imgsz=1280,     # meilleure résolution
                augment=True    # Test-Time Augmentation
            )[0]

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

        # ════════════════════════════════════════════════════════════════
        # ── ALGO 1 — Algorithm IEEE : détection syndromes spécifiques ──
        # ════════════════════════════════════════════════════════════════
        class_counts = Counter(d['class'] for d in detections)
        total        = len(detections)
        nb_chr13     = class_counts.get('D13', 0)
        nb_chr18     = class_counts.get('E18', 0)
        nb_chr21     = class_counts.get('G21', 0)
        nb_chrX      = class_counts.get('X', 0)
        nb_chrY      = class_counts.get('Y', 0)
        sexe         = "Masculin (XY)" if nb_chrY >= 1 else "Féminin (XX)"

        if total == 47 and nb_chr13 >= 3:
            syndrome        = "Trisomie 13 — Syndrome de Patau"
            syndrome_detail = f"D13 : {nb_chr13} copies détectées (attendu 2)"
            has_syndrome    = True

        elif total == 47 and nb_chr18 >= 3:
            syndrome        = "Trisomie 18 — Syndrome d'Edwards"
            syndrome_detail = f"E18 : {nb_chr18} copies détectées (attendu 2)"
            has_syndrome    = True

        elif total == 47 and nb_chr21 >= 3:
            syndrome        = "Trisomie 21 — Syndrome de Down"
            syndrome_detail = f"G21 : {nb_chr21} copies détectées (attendu 2)"
            has_syndrome    = True

        elif total == 47 and nb_chrX >= 2 and nb_chrY >= 1:
            syndrome        = "Trisomie XXY — Syndrome de Klinefelter"
            syndrome_detail = f"X : {nb_chrX} copies | Y : {nb_chrY} copie"
            has_syndrome    = True

        elif total == 45 and nb_chrX == 1 and nb_chrY == 0:
            syndrome        = "Monosomie X — Syndrome de Turner"
            syndrome_detail = f"X : {nb_chrX} copie détectée (attendu 2)"
            has_syndrome    = True

        elif total != 46:
            diff            = total - 46
            signe           = f"+{diff}" if diff > 0 else str(diff)
            syndrome        = f"Anomalie numérique ({signe} chromosomes)"
            syndrome_detail = (
                f"Total détecté : {total} (normal = 46, écart = {signe}). "
                "Possible anomalie structurelle ou erreur de détection."
            )
            has_syndrome    = True

        else:
            syndrome        = ""
            syndrome_detail = ""
            has_syndrome    = False

        # ════════════════════════════════════════════════════════════════
        # ── ALGO 2 — Analyse chromosome par chromosome (NORMAL_COUNT) ──
        # ════════════════════════════════════════════════════════════════
        #
        # Règles sexuelles correctes :
        #   Femme (XX) : nb_chrY == 0  → X attendu = 2, Y attendu = 0 (absent = NORMAL)
        #   Homme (XY) : nb_chrY >= 1  → X attendu = 1, Y attendu = 1
        #
        est_masculin = (nb_chrY >= 1)

        # Valeurs attendues selon le sexe détecté
        expected_X = 1 if est_masculin else 2
        expected_Y = 1 if est_masculin else 0   # Y absent chez femme = NORMAL

        anomalies = []
        for cls, expected in NORMAL_COUNT.items():
            detected = class_counts.get(cls, 0)

            # Remplacer les valeurs attendues par défaut pour X et Y
            if cls == 'X':
                expected = expected_X
            elif cls == 'Y':
                expected = expected_Y

            # Y absent chez une femme (expected_Y == 0 et detected == 0) → NORMAL, ignorer
            if cls == 'Y' and expected == 0 and detected == 0:
                continue

            if detected > expected:
                anomalies.append({
                    "chr"  : cls,
                    "type" : "TRISOMIE",
                    "msg"  : f"**{cls}** : TRISOMIE — {detected} détectés (attendu {expected})",
                })
            elif detected == 0 and expected > 0:
                anomalies.append({
                    "chr"  : cls,
                    "type" : "ABSENT",
                    "msg"  : f"**{cls}** : ABSENT — 0 détecté (attendu {expected})",
                })
            elif 0 < detected < expected:
                anomalies.append({
                    "chr"  : cls,
                    "type" : "MONOSOMIE",
                    "msg"  : f"**{cls}** : MONOSOMIE — {detected} détecté (attendu {expected})",
                })

        # Résultat global : anormal si l'un ou l'autre algo détecte quelque chose
        is_normal = (not has_syndrome) and (len(anomalies) == 0)

        # ── Visualisation bounding boxes ──
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📷 Image originale")
            st.image(img, width=400)

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(img_arr)
        for d in detections:
            x1,y1,x2,y2 = d['bbox']
            cls      = d['class']
            detected = class_counts[cls]

            # Valeurs attendues selon le sexe détecté
            if cls == 'X':
                expected = expected_X
            elif cls == 'Y':
                expected = expected_Y
            else:
                expected = NORMAL_COUNT.get(cls, 2)

            color = "green" if detected == expected else "red"

            rect = patches.Rectangle(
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

        # ════════════════════════════════════════════════
        # ── Affichage résultats combinés des 2 algos ──
        # ════════════════════════════════════════════════
        if is_normal:
            st.success("## 🟢 KARYOTYPE NORMAL")
        else:
            st.error("## 🔴 KARYOTYPE ANORMAL")

            # Résultat ALGO 1 — IEEE (syndrome global)
            if has_syndrome:
                st.markdown(
                    "<p class='section-title'>🧬 Algo IEEE — Diagnostic syndromique</p>",
                    unsafe_allow_html=True
                )
                st.markdown(
                    f"<span class='badge-syndrome'>🔴 {syndrome}</span>",
                    unsafe_allow_html=True
                )
                st.warning(f"⚠️ {syndrome_detail}")

            # Résultat ALGO 2 — détail par chromosome
            if anomalies:
                st.markdown(
                    "<p class='section-title'>🔬 Analyse détaillée par chromosome</p>",
                    unsafe_allow_html=True
                )
                for a in anomalies:
                    if a["type"] == "ABSENT":
                        st.warning(a["msg"])
                    else:
                        st.error(a["msg"])

        # ── Métriques ──
        col3, col4, col5, col6 = st.columns(4)
        diff_val = total - 46
        with col3:
            st.metric(
                "Chromosomes détectés", total,
                f"{diff_val:+d} vs normal (46)",
                delta_color="off" if diff_val == 0 else "inverse"
            )
        with col4:
            st.metric("Syndrome IEEE", syndrome if has_syndrome else "Aucun")
        with col5:
            st.metric("Anomalies (détail)", len(anomalies))
        with col6:
            st.metric("Sexe estimé", sexe)

        # ── Graphique distribution complète ──
        st.markdown("### 📈 Distribution des chromosomes")
        if class_counts:
            fig2, ax2 = plt.subplots(figsize=(14, 4))
            cls_names = sorted(class_counts.keys())
            counts    = [class_counts[c] for c in cls_names]

            bar_colors = []
            for c in cls_names:
                detected = class_counts[c]
                if c == 'X':
                    expected = expected_X
                elif c == 'Y':
                    expected = expected_Y
                else:
                    expected = NORMAL_COUNT.get(c, 2)
                bar_colors.append('#1D9E75' if detected == expected else 'red')

            bars = ax2.bar(cls_names, counts, color=bar_colors, edgecolor='white')
            ax2.axhline(y=2, color='gray', linestyle='--',
                        linewidth=1, label='Normal (2 copies)')
            ax2.axhline(y=1, color='orange', linestyle=':',
                        linewidth=1, label='Y normal (1 copie)')
            for bar, val in zip(bars, counts):
                ax2.text(
                    bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.05,
                    str(val), ha='center', fontsize=8, fontweight='bold'
                )
            ax2.set_ylabel("Nombre de copies")
            ax2.set_title(f"Distribution des {total} chromosomes détectés")
            ax2.legend()
            ax2.tick_params(axis='x', rotation=45)
            ax2.grid(True, alpha=0.2, axis='y')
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
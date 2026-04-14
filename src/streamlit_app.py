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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }
    .block-container { padding-top: 2rem; max-width: 900px; }
    section[data-testid="stSidebar"] { display: none; }

    /* Header */
    .main-header {
        text-align: center;
        padding: 2rem 1rem 1rem;
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { font-size: 2rem; font-weight: 700; margin: 0; }
    .main-header p  { color: #a0c4d8; font-size: 1rem; margin-top: 0.4rem; }

    /* Cards résultats */
    .result-normal {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border-left: 5px solid #28a745;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
    }
    .result-anormal {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border-left: 5px solid #dc3545;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
    }
    .result-title { font-size: 1.6rem; font-weight: 700; margin: 0; }
    .result-subtitle { font-size: 1rem; margin-top: 0.3rem; color: #333; }

    /* Metrics */
    [data-testid="metric-container"] {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 10px;
        padding: 0.8rem;
    }

    /* Debug section */
    .debug-box {
        background: #fff8e1;
        border: 1px solid #ffc107;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_models():
    yolo = YOLO("best_yolo.pt")
    vit = timm.create_model(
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
<div class='main-header'>
    <h1>🔬 Détection d'Anomalies Chromosomiques</h1>
    <p>Uploadez une image de karyotype pour analyser les chromosomes</p>
</div>
""", unsafe_allow_html=True)

# ── Paramètres YOLO dans la sidebar (cachée → expandeur) ──
with st.expander("⚙️ Paramètres avancés de détection (YOLO)", expanded=False):
    st.markdown("<div class='debug-box'>", unsafe_allow_html=True)
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        conf_threshold = st.slider(
            "Seuil de confiance", 0.10, 0.70, 0.25, 0.05,
            help="Plus bas = détecte plus de chromosomes (recommandé : 0.25)"
        )
    with col_p2:
        iou_threshold = st.slider(
            "Seuil IOU", 0.20, 0.70, 0.40, 0.05,
            help="Plus bas = sépare mieux les chromosomes proches (recommandé : 0.40)"
        )
    with col_p3:
        img_size = st.select_slider(
            "Résolution YOLO",
            options=[640, 960, 1280],
            value=1280,
            help="Plus haute = meilleure détection des petits objets"
        )
    use_augment = st.checkbox(
        "🔁 Test-Time Augmentation (TTA)",
        value=True,
        help="Améliore la précision en testant plusieurs orientations de l'image"
    )
    debug_mode = st.checkbox(
        "🔧 Mode diagnostic (courbe des seuils)",
        value=False,
        help="Affiche combien de chromosomes sont détectés selon différents seuils"
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")

# ── Upload ──
uploaded_file = st.file_uploader(
    "📂 Choisir une image de karyotype",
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

        # ══════════════════════════════════════════════════
        # ── MODE DIAGNOSTIC : courbe seuils de confiance ──
        # ══════════════════════════════════════════════════
        if debug_mode:
            st.markdown("### 🔧 Diagnostic — Nombre de chromosomes selon le seuil")
            confs_test = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
            debug_results = []
            prog = st.progress(0)
            for i, c in enumerate(confs_test):
                r = yolo_model(tmp_path, conf=c, iou=iou_threshold, imgsz=img_size)[0]
                debug_results.append((c, len(r.boxes)))
                prog.progress((i + 1) / len(confs_test))

            fig_dbg, ax_dbg = plt.subplots(figsize=(9, 3.5))
            seuils, counts = zip(*debug_results)
            ax_dbg.plot(seuils, counts, marker='o', color='#2c5364',
                        linewidth=2, markersize=7, label="Détectés")
            ax_dbg.axhline(y=46, color='#28a745', linestyle='--',
                           linewidth=1.5, label='Normal (46)')
            ax_dbg.axhline(y=47, color='#ffc107', linestyle=':',
                           linewidth=1.5, label='Trisomie (47)')
            ax_dbg.axhline(y=45, color='#dc3545', linestyle=':',
                           linewidth=1.5, label='Monosomie (45)')
            for sx, cy in zip(seuils, counts):
                ax_dbg.text(sx, cy + 0.3, str(cy), ha='center', fontsize=8)
            ax_dbg.set_xlabel("Seuil de confiance (conf)")
            ax_dbg.set_ylabel("Nb chromosomes détectés")
            ax_dbg.set_title("Impact du seuil de confiance sur la détection")
            ax_dbg.legend(fontsize=8)
            ax_dbg.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_dbg)
            plt.close()

            # Recommandation automatique
            best_conf, best_count = min(
                debug_results, key=lambda x: abs(x[1] - 46)
            )
            st.info(
                f"💡 Seuil optimal suggéré : **{best_conf}** "
                f"→ {best_count} chromosomes détectés "
                f"(le plus proche de 46)"
            )

        # ══════════════════════════════════════
        # ── Détection YOLO — paramètres améliorés ──
        # ══════════════════════════════════════
        with st.spinner(
            f"🔍 Détection YOLO (conf={conf_threshold}, "
            f"iou={iou_threshold}, imgsz={img_size}, "
            f"TTA={'✓' if use_augment else '✗'})..."
        ):
            results = yolo_model(
                tmp_path,
                conf=conf_threshold,   # ← 0.25 au lieu de 0.50
                iou=iou_threshold,     # ← 0.40 au lieu de 0.60
                imgsz=img_size,        # ← 1280 au lieu de 640
                augment=use_augment    # ← TTA activé
            )[0]

        detections = []
        for box in results.boxes:
            cls_id   = int(box.cls.item())
            cls_name = yolo_model.names[cls_id]
            conf     = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "class_id": cls_id,
                "class"   : cls_name,
                "conf"    : conf,
                "bbox"    : (x1, y1, x2, y2)
            })

        st.info(f"✅ YOLO a détecté **{len(detections)}** chromosomes")

        # ── Classification ViT en BATCH ──
        with st.spinner(f"🧠 Classification ViT de {len(detections)} chromosomes..."):
            crops = []
            for d in detections:
                x1, y1, x2, y2 = d['bbox']
                crop = img.crop((x1, y1, x2, y2)).resize((224, 224))
                arr  = torch.tensor(
                    np.array(crop)
                ).permute(2, 0, 1).float() / 255.0
                crops.append(arr)

            if crops:
                batch = torch.stack(crops).to(DEVICE)
                with torch.no_grad():
                    outputs = vit_model(batch)
                    vit_ids = torch.argmax(outputs, dim=1).cpu().tolist()
                for d, vit_id in zip(detections, vit_ids):
                    d['vit_id'] = vit_id

        # ══════════════════════════════════════════════════════
        # ── Analyse anomalies — corrigée + cas total != 46 ──
        # ══════════════════════════════════════════════════════
        class_counts = Counter(d['class'] for d in detections)
        total        = len(detections)
        nb_chr13     = class_counts.get('D13', 0)
        nb_chr18     = class_counts.get('E18', 0)
        nb_chr21     = class_counts.get('G21', 0)
        nb_chrX      = class_counts.get('X', 0)
        nb_chrY      = class_counts.get('Y', 0)
        sexe         = "Masculin (XY)" if nb_chrY >= 1 else "Féminin (XX)"

        if total == 47 and nb_chr13 >= 3:
            diagnosis       = "Trisomie 13 — Syndrome de Patau"
            anomalie_detail = f"D13 : {nb_chr13} copies détectées (attendu 2)"
            is_normal       = False

        elif total == 47 and nb_chr18 >= 3:
            diagnosis       = "Trisomie 18 — Syndrome d'Edwards"
            anomalie_detail = f"E18 : {nb_chr18} copies détectées (attendu 2)"
            is_normal       = False

        elif total == 47 and nb_chr21 >= 3:
            diagnosis       = "Trisomie 21 — Syndrome de Down"
            anomalie_detail = f"G21 : {nb_chr21} copies détectées (attendu 2)"
            is_normal       = False

        elif total == 47 and nb_chrX >= 2 and nb_chrY >= 1:
            diagnosis       = "Trisomie XXY — Syndrome de Klinefelter"
            anomalie_detail = f"X : {nb_chrX} copies | Y : {nb_chrY} copie"
            is_normal       = False

        elif total == 45 and nb_chrX == 1 and nb_chrY == 0:
            diagnosis       = "Monosomie X — Syndrome de Turner"
            anomalie_detail = f"X : {nb_chrX} copie détectée (attendu 2)"
            is_normal       = False

        # ─────────────────────────────────────────────────────────────
        # CORRECTION BUG : total != 46 sans anomalie spécifique connue
        # ─────────────────────────────────────────────────────────────
        elif total != 46:
            diff            = total - 46
            signe           = f"+{diff}" if diff > 0 else str(diff)
            diagnosis       = f"Anomalie chromosomique numérique ({signe} chromosomes)"
            anomalie_detail = (
                f"Nombre total détecté : {total} chromosome(s) "
                f"(normal = 46, écart = {signe}). "
                f"Possible anomalie structurelle ou erreur de détection — "
                f"essayez d'ajuster le seuil de confiance."
            )
            is_normal       = False
        # ─────────────────────────────────────────────────────────────

        else:
            diagnosis       = "Normal"
            anomalie_detail = ""
            is_normal       = True

        # ── Visualisation bounding boxes ──
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📷 Image originale")
            st.image(img, width=400)

        TARGET_CLASSES = {'D13', 'E18', 'G21', 'X', 'Y'}

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(img_arr)
        for d in detections:
            x1, y1, x2, y2 = d['bbox']
            cls   = d['class']
            color = "red" if (cls in TARGET_CLASSES and not is_normal) else "green"
            rect  = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.5, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(x1, y1 - 3, cls, fontsize=6,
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
            st.markdown("""
            <div class='result-normal'>
                <p class='result-title'>🟢 KARYOTYPE NORMAL</p>
                <p class='result-subtitle'>Aucune anomalie chromosomique détectée.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result-anormal'>
                <p class='result-title'>🔴 KARYOTYPE ANORMAL</p>
                <p class='result-subtitle'>🧬 Diagnostic : <strong>{diagnosis}</strong></p>
                <p class='result-subtitle'>⚠️ {anomalie_detail}</p>
            </div>
            """, unsafe_allow_html=True)

        # ── Métriques ──
        col3, col4, col5 = st.columns(3)
        diff_val = total - 46
        with col3:
            st.metric(
                "Chromosomes détectés", total,
                f"{diff_val:+d} vs normal (46)",
                delta_color="off" if diff_val == 0 else "inverse"
            )
        with col4:
            st.metric("Diagnostic", "Normal" if is_normal else "Anormal")
        with col5:
            st.metric("Sexe estimé", sexe)

        # ── Paramètres utilisés ──
        st.caption(
            f"⚙️ Paramètres YOLO utilisés : "
            f"conf={conf_threshold} | iou={iou_threshold} | "
            f"imgsz={img_size} | TTA={'✓' if use_augment else '✗'}"
        )

        # ── Distribution chromosomes cibles ──
        st.markdown("### 📈 Chromosomes cibles (13, 18, 21, X, Y)")
        target_data = {
            'D13 (Patau)'  : nb_chr13,
            'E18 (Edwards)': nb_chr18,
            'G21 (Down)'   : nb_chr21,
            'X'            : nb_chrX,
            'Y'            : nb_chrY,
        }
        expected_vals = [2, 2, 2, 2, 1]
        bar_colors = [
            'red' if count != exp else '#1D9E75'
            for (cls, count), exp in zip(target_data.items(), expected_vals)
        ]

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        bars = ax2.bar(
            target_data.keys(), target_data.values(),
            color=bar_colors, edgecolor='white', linewidth=1.2
        )
        ax2.axhline(y=2, color='gray', linestyle='--',
                    linewidth=1, label='Normal (2 copies)')
        ax2.axhline(y=1, color='orange', linestyle=':',
                    linewidth=1, label='Y normal (1 copie)')
        for bar, val in zip(bars, target_data.values()):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                str(val), ha='center', fontsize=10, fontweight='bold'
            )
        ax2.set_ylabel("Nombre de copies")
        ax2.set_title("Comptage des chromosomes cibles")
        ax2.legend()
        ax2.grid(True, alpha=0.2, axis='y')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        # ── Tableau de distribution complète ──
        with st.expander("📊 Distribution complète de tous les chromosomes"):
            if class_counts:
                sorted_classes = sorted(class_counts.items(),
                                        key=lambda x: x[0])
                labels, vals = zip(*sorted_classes)
                fig3, ax3 = plt.subplots(figsize=(12, 3.5))
                ax3.bar(labels, vals, color='#2c5364', edgecolor='white')
                ax3.axhline(y=2, color='red', linestyle='--',
                            linewidth=1, label='Attendu (2)')
                ax3.set_ylabel("Copies")
                ax3.set_title(f"Distribution des {total} chromosomes détectés")
                ax3.legend()
                ax3.grid(True, alpha=0.2, axis='y')
                plt.xticks(rotation=45, ha='right', fontsize=8)
                plt.tight_layout()
                st.pyplot(fig3)
                plt.close()

        os.unlink(tmp_path)

else:
    st.markdown("""
    <div style='text-align:center; padding: 2.5rem;
                background: linear-gradient(135deg, #f8f9fa, #e9ecef);
                border-radius: 14px; border: 1px solid #dee2e6'>
        <h3 style='color:#495057'>👆 Uploadez une image pour commencer</h3>
        <p style='color:gray'>Formats acceptés : JPG, PNG, BMP</p>
        <p style='color:#adb5bd; font-size:0.85rem'>
            Le modèle détecte automatiquement les chromosomes et identifie<br>
            les anomalies (Trisomie 13, 18, 21, Turner, Klinefelter, etc.)
        </p>
    </div>
    """, unsafe_allow_html=True)
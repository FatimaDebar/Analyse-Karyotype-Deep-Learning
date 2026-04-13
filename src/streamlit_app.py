# ── Analyse basée sur YOLO ──
class_counts = Counter(d['class'] for d in detections)
nb_Y = class_counts.get('Y', 0)
sexe = "Masculin (XY)" if nb_Y >= 1 else "Féminin (XX)"

# ── Comptage ViT ──
vit_counts = Counter(d.get('vit_class') for d in detections if 'vit_class' in d)

# ── Détection anomalies (basée sur YOLO) ──
anomalies = []
for cls, expected in NORMAL_COUNT.items():
    detected = class_counts.get(cls, 0)

    if cls == 'Y' and nb_Y == 1:
        continue
    if cls == 'X' and nb_Y == 1 and detected == 1:
        continue

    if detected > expected + 1:
        anomalies.append(
            f"**{cls}** : TRISOMIE ({detected} détectés, attendu {expected})"
        )
    elif detected == 0:
        anomalies.append(f"**{cls}** : ABSENT")
    elif detected < expected - 1:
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
ax.imshow(img_arr)

for d in detections:
    x1, y1, x2, y2 = d['bbox']
    vit_cls = d.get('vit_class', d['class'])

    detected = vit_counts.get(vit_cls, 0)
    expected = NORMAL_COUNT.get(vit_cls, 2)

    color = "red" if detected != expected else "green"

    rect = patches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1,
        linewidth=1.5,
        edgecolor=color,
        facecolor='none'
    )
    ax.add_patch(rect)
    ax.text(x1, y1 - 3, vit_cls, fontsize=6,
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

# ── Résultats ──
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

# ── Distribution ViT ──
st.markdown("### 📈 Distribution (ViT)")

if vit_counts:
    fig2, ax2 = plt.subplots(figsize=(14, 4))

    cls_names = sorted(vit_counts.keys())
    counts = [vit_counts[c] for c in cls_names]

    colors = [
        'red' if vit_counts[c] != NORMAL_COUNT.get(c, 2)
        else '#1D9E75'
        for c in cls_names
    ]

    bars = ax2.bar(cls_names, counts, color=colors)

    ax2.axhline(y=2, linestyle='--')

    for bar, val in zip(bars, counts):
        ax2.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.05,
            str(val), ha='center', fontsize=8
        )

    ax2.set_ylabel("Nombre de copies")
    ax2.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()
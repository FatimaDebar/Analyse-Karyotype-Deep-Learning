# ── Analyse anomalies — Algorithm 1 du paper IEEE ──
class_counts = Counter(d['class'] for d in detections)
total         = len(detections)
nb_chr13      = class_counts.get('D13', 0)
nb_chr18      = class_counts.get('E18', 0)
nb_chr21      = class_counts.get('G21', 0)
nb_chrX       = class_counts.get('X', 0)
nb_chrY       = class_counts.get('Y', 0)

sexe = "Masculin (XY)" if nb_chrY >= 1 else "Féminin (XX)"

# Un seul diagnostic par karyotype
if total == 47 and nb_chr13 >= 3:
    diagnosis = "Trisomie 13 — Syndrome de Patau"
    anomalie_detail = f"D13 : {nb_chr13} copies détectées (attendu 2)"
    is_normal = False

elif total == 47 and nb_chr18 >= 3:
    diagnosis = "Trisomie 18 — Syndrome d'Edwards"
    anomalie_detail = f"E18 : {nb_chr18} copies détectées (attendu 2)"
    is_normal = False

elif total == 47 and nb_chr21 >= 3:
    diagnosis = "Trisomie 21 — Syndrome de Down"
    anomalie_detail = f"G21 : {nb_chr21} copies détectées (attendu 2)"
    is_normal = False

elif total == 47 and nb_chrX >= 2 and nb_chrY >= 1:
    diagnosis = "Trisomie XXY — Syndrome de Klinefelter"
    anomalie_detail = f"X : {nb_chrX} copies | Y : {nb_chrY} copie"
    is_normal = False

elif total == 45 and nb_chrX == 1 and nb_chrY == 0:
    diagnosis = "Monosomie X — Syndrome de Turner"
    anomalie_detail = f"X : {nb_chrX} copie détectée (attendu 2)"
    is_normal = False

else:
    diagnosis = "Normal"
    anomalie_detail = ""
    is_normal = True

# ── Visualisation bounding boxes ──
st.markdown("---")
col1, col2 = st.columns(2)

with col1:
    st.subheader("📷 Image originale")
    st.image(img, width=400)

fig, ax = plt.subplots(figsize=(8, 7))
ax.imshow(img_arr)

# Chromosomes cibles à surveiller selon le paper
TARGET_CLASSES = {'D13', 'E18', 'G21', 'X', 'Y'}

for d in detections:
    x1, y1, x2, y2 = d['bbox']
    cls   = d['class']
    color = "red" if (cls in TARGET_CLASSES and not is_normal) else "green"
    rect  = patches.Rectangle(
        (x1, y1), x2-x1, y2-y1,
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
    st.error(f"## 🔴 KARYOTYPE ANORMAL")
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

# ── Distribution des chromosomes cibles ──
st.markdown("### 📈 Chromosomes cibles (13, 18, 21, X, Y)")
target_data = {
    'D13 (Patau)'  : nb_chr13,
    'E18 (Edwards)': nb_chr18,
    'G21 (Down)'   : nb_chr21,
    'X'            : nb_chrX,
    'Y'            : nb_chrY,
}
fig2, ax2 = plt.subplots(figsize=(8, 4))
expected_vals = [2, 2, 2, 2, 1]
bar_colors = []
for i, (cls, count) in enumerate(target_data.items()):
    exp = expected_vals[i]
    bar_colors.append('red' if count != exp else '#1D9E75')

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
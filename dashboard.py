import streamlit as st
import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide", page_icon="💳")

st.markdown("""
<style>
    .stMetric { background: #1e2130; border-radius: 10px; padding: 10px; }
    .insight-box { 
        background: #1e2130; 
        border-left: 4px solid #3498db;
        padding: 15px; 
        border-radius: 8px; 
        margin: 10px 0;
        color: #ffffff !important;
        font-size: 15px !important;
        line-height: 1.6 !important;
    }
    .insight-box b {
        color: #3498db !important;
        font-size: 16px !important;
    }
    [data-testid="stMetricLabel"] {
        color: #ffffff !important;
        font-size: 15px !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 32px !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricDelta"] {
        color: #2ecc71 !important;
    }
    h1, h2, h3 {
        color: #1a1a2e !important;
    }
</style>
""", unsafe_allow_html=True)

# ── DATEN LADEN ─────────────────────────────────────────────
@st.cache_data
def load_data():
    con = duckdb.connect()
    df_raw = con.execute("SELECT * FROM read_csv_auto('creditcard.csv')").df()
    df_clean = con.execute("SELECT * FROM read_csv_auto('creditcard_cleaned.csv')").df()
    return df_raw, df_clean

with st.spinner("🔄 Lade Datensatz..."):
    df_raw, df_clean = load_data()

# ── SIDEBAR ─────────────────────────────────────────────────
st.sidebar.title("🎛️ Globale Filter")

modus = st.sidebar.radio("📊 Datenmodus",
    ["Raw (vor Bereinigung)", "Cleaned (nach Bereinigung)"],
    help="Wechsle zwischen Original- und bereinigtem Datensatz")
df = df_raw if modus == "Raw (vor Bereinigung)" else df_clean

klasse_filter = st.sidebar.multiselect("Transaktionstyp",
    ["Normal", "Betrug"], default=["Normal", "Betrug"])
klassen_map = {"Normal": 0, "Betrug": 1}
klassen = [klassen_map[k] for k in klasse_filter]

iqr_faktor = st.sidebar.slider("IQR-Faktor für Ausreißer", 1.0, 3.0, 1.5, 0.1,
    help="Standard = 1.5 | Höher = weniger Ausreißer")

feature_auswahl = st.sidebar.selectbox("🔢 Feature auswählen (V1–V28)",
    [f"V{i}" for i in range(1, 29)])

st.sidebar.markdown("---")

Q1 = df_raw['Amount'].quantile(0.25)
Q3 = df_raw['Amount'].quantile(0.75)
IQR = Q3 - Q1
obere_grenze = Q3 + iqr_faktor * IQR
ausreisser = df_raw[df_raw['Amount'] > obere_grenze]

df_filtered = df[df['Class'].isin(klassen)]

st.sidebar.markdown(f"**Modus:** {'🔴 Raw' if modus.startswith('Raw') else '🟢 Cleaned'}")
st.sidebar.markdown(f"**Ausreißer-Grenze:** {obere_grenze:.2f}€")
st.sidebar.markdown(f"**Ausreißer:** {len(ausreisser):,} ({len(ausreisser)/len(df_raw)*100:.1f}%)")

# ── HEADER ──────────────────────────────────────────────────
st.markdown("# 💳 Credit Card Fraud Detection")
st.markdown(f"### {'🔴 Raw Data – vor Bereinigung' if modus.startswith('Raw') else '🟢 Cleaned Data – nach Bereinigung'}")
st.markdown("---")

# ── KPI KARTEN ──────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("📋 Transaktionen", f"{len(df_raw):,}")
col2.metric("🚨 Betrugsfälle", f"{int(df_raw['Class'].sum()):,}")
col3.metric("⚠️ Fraud-Quote", f"{df_raw['Class'].mean()*100:.2f}%")
col4.metric("🔍 Ausreißer", f"{len(ausreisser):,}")
col5.metric("❌ Missing Values", "0")

st.markdown("---")

# ── TABS ────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Klassenverteilung",
    "🔍 Missing Values",
    "📦 Ausreißer & Before/After",
    "⏱️ Zeit & Scatter",
    "🔢 Feature Explorer",
    "🔥 Korrelation & SQL"
])

# ── TAB 1: KLASSENVERTEILUNG ─────────────────────────────────
with tab1:
    st.subheader("Klassenverteilung – Fraud vs. Non-Fraud")
    col_a, col_b, col_c = st.columns([1, 1, 1])

    with col_a:
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        fig1.patch.set_facecolor('#0e1117')
        ax1.set_facecolor('#1e2130')
        klassen_count = df_raw['Class'].value_counts().sort_index()
        bars = ax1.bar(['Normal', 'Betrug'], klassen_count.values,
                       color=['#2ecc71', '#e74c3c'], edgecolor='none', alpha=0.85)
        ax1.set_title('Absolute Anzahl', color='white', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Anzahl Transaktionen', color='white', fontsize=11)
        ax1.tick_params(colors='white', labelsize=10)
        for spine in ax1.spines.values(): spine.set_edgecolor('#3d4466')
        for bar, val in zip(bars, klassen_count.values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                     f'{val:,}', ha='center', color='white', fontsize=10, fontweight='bold')
        st.pyplot(fig1)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig2.patch.set_facecolor('#0e1117')
        ax2.set_facecolor('#1e2130')
        bars2 = ax2.bar(['Normal', 'Betrug'], klassen_count.values,
                        color=['#2ecc71', '#e74c3c'], edgecolor='none', alpha=0.85)
        ax2.set_yscale('log')
        ax2.set_title('Log-Skala (Unterschied sichtbar)', color='white', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Anzahl (log)', color='white', fontsize=11)
        ax2.tick_params(colors='white', labelsize=10)
        for spine in ax2.spines.values(): spine.set_edgecolor('#3d4466')
        for bar, val in zip(bars2, klassen_count.values):
            ax2.text(bar.get_x() + bar.get_width()/2, val * 1.1,
                     f'{val:,}', ha='center', color='white', fontsize=10, fontweight='bold')
        st.pyplot(fig2)

    with col_c:
        st.markdown("### 💡 Insight")
        st.markdown("""
        <div class='insight-box'>
        <b>Extreme Klassenunwucht:</b><br><br>
        Von 284.807 Transaktionen sind nur <b>492 (0,17%)</b> Betrug.<br><br>
        Ein Modell das immer „Normal" vorhersagt wäre zu <b>99,83% korrekt</b>
        – aber völlig nutzlos.<br><br>
        ⚠️ <b>Wichtig für Cleaning:</b> Ausreißer dürfen nicht einfach
        gelöscht werden – sie könnten echte Betrugsfälle sein.
        </div>
        """, unsafe_allow_html=True)
        st.metric("Normal", f"{klassen_count[0]:,}", f"{klassen_count[0]/len(df_raw)*100:.2f}%")
        st.metric("Betrug", f"{klassen_count[1]:,}", f"{klassen_count[1]/len(df_raw)*100:.2f}%")

# ── TAB 2: MISSING VALUES ───────────────────────────────────
with tab2:
    st.subheader("Missing Value Analyse")
    missing = df_raw.isnull().sum()
    missing_pct = (missing / len(df_raw) * 100).round(4)
    missing_df = pd.DataFrame({
        'Variable': missing.index,
        'Fehlende Werte (absolut)': missing.values,
        'Fehlende Werte (%)': missing_pct.values,
        'Status': ['✅ Vollständig' if v == 0 else '❌ Fehlend' for v in missing.values]
    })

    col_mv1, col_mv2 = st.columns([2, 1])

    with col_mv1:
        fig_mv, ax_mv = plt.subplots(figsize=(12, 5))
        fig_mv.patch.set_facecolor('#0e1117')
        ax_mv.set_facecolor('#1e2130')
        farben_mv = ['#e74c3c' if v > 0 else '#2ecc71' for v in missing.values]
        ax_mv.bar(missing.index, missing.values, color=farben_mv, edgecolor='none', alpha=0.85)
        ax_mv.set_title('Fehlende Werte pro Variable', color='white', fontsize=13, fontweight='bold')
        ax_mv.set_xlabel('Variable', color='white', fontsize=11)
        ax_mv.set_ylabel('Anzahl fehlender Werte', color='white', fontsize=11)
        ax_mv.tick_params(colors='white', labelsize=8)
        plt.xticks(rotation=45)
        for spine in ax_mv.spines.values(): spine.set_edgecolor('#3d4466')
        st.pyplot(fig_mv)

    with col_mv2:
        st.markdown("### 💡 Insight")
        st.markdown("""
        <div class='insight-box'>
        <b>Ergebnis: Keine fehlenden Werte!</b><br><br>
        Der Datensatz ist vollständig –
        alle 284.807 Zeilen und 31 Spalten
        sind befüllt.<br><br>
        <b>Warum?</b> Die V1–V28 Spalten wurden
        bereits mit PCA vorverarbeitet.
        PCA funktioniert nur mit vollständigen Daten.<br><br>
        ✅ <b>Kein Handlungsbedarf</b> bei
        Missing Values.
        </div>
        """, unsafe_allow_html=True)

    st.dataframe(missing_df, use_container_width=True, hide_index=True)

# ── TAB 3: AUSREISSER & BEFORE/AFTER ────────────────────────
with tab3:
    st.subheader("Ausreißer-Analyse & Before/After Bereinigung")

    ansicht = st.radio("Ansicht wählen:",
        ["⬅️ Vor Bereinigung (Raw)", "➡️ Nach Bereinigung (Log-transformiert)", "↔️ Vergleich nebeneinander"],
        horizontal=True)

    if ansicht == "⬅️ Vor Bereinigung (Raw)":
        fig_ba, axes_ba = plt.subplots(1, 2, figsize=(12, 4))
        fig_ba.patch.set_facecolor('#0e1117')
        for ax in axes_ba:
            ax.set_facecolor('#1e2130')
            ax.tick_params(colors='white', labelsize=10)
            for spine in ax.spines.values(): spine.set_edgecolor('#3d4466')

        axes_ba[0].hist(df_raw[df_raw['Class']==0]['Amount'], bins=60,
                        color='#2ecc71', edgecolor='none', alpha=0.85)
        axes_ba[0].axvline(obere_grenze, color='#e74c3c', linestyle='--', linewidth=2,
                           label=f'Grenze: {obere_grenze:.0f}€')
        axes_ba[0].set_title('Normal – RAW', color='white', fontsize=13, fontweight='bold')
        axes_ba[0].set_xlabel('Amount (€)', color='white', fontsize=11)
        axes_ba[0].set_ylabel('Anzahl (log)', color='white', fontsize=11)
        axes_ba[0].set_yscale('log')
        axes_ba[0].legend(facecolor='#1e2130', labelcolor='white')

        axes_ba[1].hist(df_raw[df_raw['Class']==1]['Amount'], bins=60,
                        color='#e74c3c', edgecolor='none', alpha=0.85)
        axes_ba[1].axvline(obere_grenze, color='#f39c12', linestyle='--', linewidth=2,
                           label=f'Grenze: {obere_grenze:.0f}€')
        axes_ba[1].set_title('Betrug – RAW', color='white', fontsize=13, fontweight='bold')
        axes_ba[1].set_xlabel('Amount (€)', color='white', fontsize=11)
        axes_ba[1].set_ylabel('Anzahl (log)', color='white', fontsize=11)
        axes_ba[1].set_yscale('log')
        axes_ba[1].legend(facecolor='#1e2130', labelcolor='white')
        plt.tight_layout()
        st.pyplot(fig_ba)
        st.warning(f"⚠️ {len(ausreisser):,} Ausreißer über {obere_grenze:.0f}€ – stark rechtsschiefe Verteilung")

    elif ansicht == "➡️ Nach Bereinigung (Log-transformiert)":
        fig_ba2, axes_ba2 = plt.subplots(1, 2, figsize=(12, 4))
        fig_ba2.patch.set_facecolor('#0e1117')
        for ax in axes_ba2:
            ax.set_facecolor('#1e2130')
            ax.tick_params(colors='white', labelsize=10)
            for spine in ax.spines.values(): spine.set_edgecolor('#3d4466')

        axes_ba2[0].hist(df_clean[df_clean['Class']==0]['Amount_cleaned'], bins=60,
                         color='#2ecc71', edgecolor='none', alpha=0.85)
        axes_ba2[0].set_title('Normal – CLEANED (log)', color='white', fontsize=13, fontweight='bold')
        axes_ba2[0].set_xlabel('log(Amount + 1)', color='white', fontsize=11)
        axes_ba2[0].set_ylabel('Anzahl', color='white', fontsize=11)

        axes_ba2[1].hist(df_clean[df_clean['Class']==1]['Amount_cleaned'], bins=60,
                         color='#e74c3c', edgecolor='none', alpha=0.85)
        axes_ba2[1].set_title('Betrug – CLEANED (log)', color='white', fontsize=13, fontweight='bold')
        axes_ba2[1].set_xlabel('log(Amount + 1)', color='white', fontsize=11)
        axes_ba2[1].set_ylabel('Anzahl', color='white', fontsize=11)
        plt.tight_layout()
        st.pyplot(fig_ba2)
        st.success("✅ Log-Transformation: Verteilung ist jetzt deutlich symmetrischer")

    else:
        fig_ba3, axes_ba3 = plt.subplots(2, 2, figsize=(12, 7))
        fig_ba3.patch.set_facecolor('#0e1117')
        for ax in axes_ba3.flat:
            ax.set_facecolor('#1e2130')
            ax.tick_params(colors='white', labelsize=9)
            for spine in ax.spines.values(): spine.set_edgecolor('#3d4466')

        axes_ba3[0,0].hist(df_raw[df_raw['Class']==0]['Amount'], bins=60,
                           color='#e67e22', edgecolor='none', alpha=0.85)
        axes_ba3[0,0].set_title('Normal – RAW', color='white', fontsize=11, fontweight='bold')
        axes_ba3[0,0].set_xlabel('Amount (€)', color='white')
        axes_ba3[0,0].set_yscale('log')

        axes_ba3[0,1].hist(df_clean[df_clean['Class']==0]['Amount_cleaned'], bins=60,
                           color='#2ecc71', edgecolor='none', alpha=0.85)
        axes_ba3[0,1].set_title('Normal – CLEANED', color='white', fontsize=11, fontweight='bold')
        axes_ba3[0,1].set_xlabel('log(Amount + 1)', color='white')

        axes_ba3[1,0].hist(df_raw[df_raw['Class']==1]['Amount'], bins=60,
                           color='#e67e22', edgecolor='none', alpha=0.85)
        axes_ba3[1,0].set_title('Betrug – RAW', color='white', fontsize=11, fontweight='bold')
        axes_ba3[1,0].set_xlabel('Amount (€)', color='white')
        axes_ba3[1,0].set_yscale('log')

        axes_ba3[1,1].hist(df_clean[df_clean['Class']==1]['Amount_cleaned'], bins=60,
                           color='#e74c3c', edgecolor='none', alpha=0.85)
        axes_ba3[1,1].set_title('Betrug – CLEANED', color='white', fontsize=11, fontweight='bold')
        axes_ba3[1,1].set_xlabel('log(Amount + 1)', color='white')

        plt.suptitle('Before / After Bereinigung', color='white', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig_ba3)

    st.markdown("---")
    st.subheader("📋 Kennzahlen Tabelle")
    normal = df_raw[df_raw['Class']==0]['Amount']
    betrug = df_raw[df_raw['Class']==1]['Amount']
    ausreisser_betrug = ausreisser[ausreisser['Class']==1]

    tabelle = pd.DataFrame({
        'Kennzahl': ['Anzahl', 'Ø Betrag', 'Median', 'Max',
                     f'Ausreißer > {obere_grenze:.0f}€', 'Betrugsanteil'],
        'Normal': [f"{len(normal):,}", f"{normal.mean():.2f}€", f"{normal.median():.2f}€",
                   f"{normal.max():.2f}€",
                   f"{len(ausreisser[ausreisser['Class']==0]):,}",
                   f"{len(normal)/len(df_raw)*100:.2f}%"],
        'Betrug': [f"{len(betrug):,}", f"{betrug.mean():.2f}€", f"{betrug.median():.2f}€",
                   f"{betrug.max():.2f}€", f"{len(ausreisser_betrug):,}",
                   f"{len(betrug)/len(df_raw)*100:.2f}%"]
    })
    st.dataframe(tabelle, use_container_width=True, hide_index=True)

    st.info(f"""
    💡 **Entscheidung: Flag statt Löschen**
    Ausreißer wurden mit `Amount_Outlier_Flag = 1` markiert – nicht entfernt.
    Grund: {len(ausreisser_betrug)} Betrugsfälle liegen in der Ausreißer-Zone.
    Löschen würde echte Betrugsfälle vernichten.
    """)

# ── TAB 4: ZEIT & SCATTER ────────────────────────────────────
with tab4:
    st.subheader("⏱️ Zeit- und Scatter-Analyse")
    col_t1, col_t2 = st.columns(2)

    with col_t1:
        df_raw['Stunde'] = (df_raw['Time'] // 3600).astype(int)
        betrug_zeit = df_raw.groupby('Stunde')['Class'].agg(['sum', 'count'])
        betrug_zeit['Rate'] = betrug_zeit['sum'] / betrug_zeit['count'] * 100

        fig_t, axes_t = plt.subplots(2, 1, figsize=(6, 6))
        fig_t.patch.set_facecolor('#0e1117')
        for ax in axes_t:
            ax.set_facecolor('#1e2130')
            ax.tick_params(colors='white', labelsize=9)
            for spine in ax.spines.values(): spine.set_edgecolor('#3d4466')

        axes_t[0].plot(betrug_zeit.index, betrug_zeit['count'], color='#3498db', linewidth=1.5)
        axes_t[0].set_title('Transaktionen pro Stunde', color='white', fontsize=11, fontweight='bold')
        axes_t[0].set_ylabel('Anzahl', color='white')

        axes_t[1].plot(betrug_zeit.index, betrug_zeit['Rate'], color='#e74c3c', linewidth=1.5)
        axes_t[1].set_title('Betrugsrate pro Stunde (%)', color='white', fontsize=11, fontweight='bold')
        axes_t[1].set_xlabel('Stunde', color='white')
        axes_t[1].set_ylabel('Rate (%)', color='white')

        plt.tight_layout()
        st.pyplot(fig_t)

    with col_t2:
        st.markdown("### 🔵 Scatter: Time vs. Amount")
        stichprobe_n = st.slider("Stichprobengröße", 500, 5000, 2000, 500)

        sample_normal = df_raw[df_raw['Class']==0].sample(
            min(stichprobe_n, len(df_raw[df_raw['Class']==0])), random_state=42)
        sample_betrug = df_raw[df_raw['Class']==1]

        fig_sc, ax_sc = plt.subplots(figsize=(6, 6))
        fig_sc.patch.set_facecolor('#0e1117')
        ax_sc.set_facecolor('#1e2130')
        ax_sc.scatter(sample_normal['Time']/3600, sample_normal['Amount'],
                      color='#3498db', alpha=0.2, s=5, label='Normal')
        ax_sc.scatter(sample_betrug['Time']/3600, sample_betrug['Amount'],
                      color='#e74c3c', alpha=0.7, s=15, label='Betrug')
        ax_sc.axhline(y=obere_grenze, color='#f39c12', linestyle='--', linewidth=1.5,
                      label=f'Ausreißer-Grenze: {obere_grenze:.0f}€')
        ax_sc.set_xlabel('Zeit (Stunden)', color='white', fontsize=11)
        ax_sc.set_ylabel('Betrag (€)', color='white', fontsize=11)
        ax_sc.set_title('Time vs. Amount', color='white', fontsize=13, fontweight='bold')
        ax_sc.tick_params(colors='white', labelsize=9)
        ax_sc.legend(facecolor='#1e2130', labelcolor='white', fontsize=9)
        for spine in ax_sc.spines.values(): spine.set_edgecolor('#3d4466')
        st.pyplot(fig_sc)

# ── TAB 5: FEATURE EXPLORER ──────────────────────────────────
with tab5:
    st.subheader(f"🔢 Feature Explorer: {feature_auswahl}")
    st.markdown(f"Verteilung von **{feature_auswahl}** getrennt nach Normal und Betrug")

    col_f1, col_f2 = st.columns([2, 1])

    with col_f1:
        fig_f, axes_f = plt.subplots(1, 2, figsize=(10, 4))
        fig_f.patch.set_facecolor('#0e1117')
        for ax in axes_f:
            ax.set_facecolor('#1e2130')
            ax.tick_params(colors='white', labelsize=9)
            for spine in ax.spines.values(): spine.set_edgecolor('#3d4466')

        axes_f[0].hist(df_raw[df_raw['Class']==0][feature_auswahl], bins=50,
                       color='#2ecc71', edgecolor='none', alpha=0.85)
        axes_f[0].set_title(f'{feature_auswahl} – Normal', color='white', fontsize=12, fontweight='bold')
        axes_f[0].set_xlabel('Wert', color='white')
        axes_f[0].set_ylabel('Anzahl', color='white')

        axes_f[1].hist(df_raw[df_raw['Class']==1][feature_auswahl], bins=50,
                       color='#e74c3c', edgecolor='none', alpha=0.85)
        axes_f[1].set_title(f'{feature_auswahl} – Betrug', color='white', fontsize=12, fontweight='bold')
        axes_f[1].set_xlabel('Wert', color='white')
        axes_f[1].set_ylabel('Anzahl', color='white')

        plt.tight_layout()
        st.pyplot(fig_f)

    with col_f2:
        st.markdown("### 📊 Statistiken")
        feat_normal = df_raw[df_raw['Class']==0][feature_auswahl]
        feat_betrug = df_raw[df_raw['Class']==1][feature_auswahl]

        stats_df = pd.DataFrame({
            'Kennzahl': ['Mittelwert', 'Median', 'Std', 'Min', 'Max'],
            'Normal': [f"{feat_normal.mean():.3f}", f"{feat_normal.median():.3f}",
                       f"{feat_normal.std():.3f}", f"{feat_normal.min():.3f}",
                       f"{feat_normal.max():.3f}"],
            'Betrug': [f"{feat_betrug.mean():.3f}", f"{feat_betrug.median():.3f}",
                       f"{feat_betrug.std():.3f}", f"{feat_betrug.min():.3f}",
                       f"{feat_betrug.max():.3f}"]
        })
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

        differenz = abs(feat_normal.mean() - feat_betrug.mean())
        if differenz > 1:
            st.error(f"🚨 Große Differenz: {differenz:.3f} → gutes Unterscheidungsmerkmal!")
        elif differenz > 0.3:
            st.warning(f"⚠️ Mittlere Differenz: {differenz:.3f}")
        else:
            st.info(f"ℹ️ Geringe Differenz: {differenz:.3f} → schwaches Merkmal")

# ── TAB 6: KORRELATION & SQL ─────────────────────────────────
with tab6:
    st.subheader("🔥 Korrelation & DuckDB SQL")
    col_k1, col_k2 = st.columns([1, 1])

    with col_k1:
        st.markdown("### Korrelation mit Betrug")
        korr = df_raw.corr(numeric_only=True)['Class'].drop('Class').sort_values()
        fig_k, ax_k = plt.subplots(figsize=(5, 8))
        fig_k.patch.set_facecolor('#0e1117')
        ax_k.set_facecolor('#1e2130')
        farben_k = ['#e74c3c' if v < 0 else '#2ecc71' for v in korr.values]
        ax_k.barh(korr.index, korr.values, color=farben_k, edgecolor='none', alpha=0.85)
        ax_k.axvline(0, color='white', linewidth=0.8)
        ax_k.set_xlabel('Korrelation', color='white', fontsize=11)
        ax_k.tick_params(colors='white', labelsize=9)
        for spine in ax_k.spines.values(): spine.set_edgecolor('#3d4466')
        st.pyplot(fig_k)

    with col_k2:
        st.markdown("### 🔍 Live DuckDB SQL")
        con2 = duckdb.connect()
        con2.register("transaktionen", df_raw)

        beispiele = {
            "Ausreißer-Übersicht": f"""SELECT 
    CASE WHEN Amount > {obere_grenze:.2f} THEN 'Ausreißer' ELSE 'Normal' END AS Kategorie,
    COUNT(*) AS Anzahl,
    ROUND(AVG(Amount), 2) AS Durchschnittsbetrag,
    SUM(Class) AS Betrugsfaelle,
    ROUND(SUM(Class) * 100.0 / COUNT(*), 2) AS Betrugsanteil_Prozent
FROM transaktionen
GROUP BY Kategorie""",
            "Top 10 höchste Beträge": "SELECT Amount, Class FROM transaktionen ORDER BY Amount DESC LIMIT 10",
            "Betrug nach Stunde": "SELECT CAST(Time/3600 AS INT) AS Stunde, COUNT(*) AS Betrugsfaelle FROM transaktionen WHERE Class = 1 GROUP BY Stunde ORDER BY Stunde",
            "Fehlende Werte": "SELECT COUNT(*) - COUNT(Amount) AS fehlend_Amount, COUNT(*) - COUNT(Time) AS fehlend_Time FROM transaktionen"
        }

        auswahl = st.selectbox("Beispielabfragen:", list(beispiele.keys()))
        query = st.text_area("SQL bearbeiten:", value=beispiele[auswahl], height=150)

        if st.button("▶️ Ausführen"):
            try:
                ergebnis = con2.execute(query).df()
                st.dataframe(ergebnis, use_container_width=True)
                st.success(f"✅ {len(ergebnis)} Zeilen")
            except Exception as e:
                st.error(f"SQL-Fehler: {e}")

                
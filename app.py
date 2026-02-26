import streamlit as st
import pandas as pd
import requests
from datetime import date, timedelta
import base64
import altair as alt
from pathlib import Path

# ================= CONFIG =================
st.set_page_config(
    page_title="Estimation de l'Énergie Solaire en Guinée",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🔌"
)

# ================= FOND D'ÉCRAN =================
def apply_background(file_path: str):
    path = Path(file_path)
    if path.exists():
        try:
            with open(path, "rb") as f:
                bg_b64 = base64.b64encode(f.read()).decode()
            ext = path.suffix.lstrip(".").lower()
            mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
            st.markdown(
                f"""
                <style>
                [data-testid="stAppViewContainer"] > .main {{
                    background-image: url("data:{mime};base64,{bg_b64}");
                    background-size: cover;
                    background-position: center;
                    background-repeat: no-repeat;
                    background-attachment: fixed;
                }}
                </style>
                """,
                unsafe_allow_html=True,
            )
        except Exception:
            pass  # Background is optional — never crash

apply_background("background.jpg")

# ================= TITRE =================
st.title("☀️ Estimation de l'Énergie Solaire")
st.sidebar.markdown("Created by **Ousmane Diallo**")

# ================= CONSTANTES =================
# NASA POWER parameters used
NASA_PARAMS = "ALLSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DNI,ALLSKY_SFC_PAR_TOT,T2M,RH2M,WS10M,PRECTOTCORR,PS"

# Irradiation parameters labels
IRRAD_LABELS = {
    "GHI — Irradiation horizontale globale (kWh/m²/j)": "ALLSKY_SFC_SW_DWN",
    "DNI — Irradiation directe normale (kWh/m²/j)":     "ALLSKY_SFC_SW_DNI",
    "PAR — Rayonnement photosynthétique actif (W/m²)":   "ALLSKY_SFC_PAR_TOT",
}

# Weather parameters labels (display in metrics)
WEATHER_LABELS = {
    "Température moyenne (°C)": "T2M",
    "Humidité relative (%)":    "RH2M",
    "Vent moyen 10m (m/s)":     "WS10M",
    "Précipitations (mm)":      "PRECTOTCORR",
    "Pression de surface (hPa)":"PS",
}

WEATHER_EMOJIS = {
    "Température moyenne (°C)": "🌡️",
    "Humidité relative (%)":    "💦",
    "Vent moyen 10m (m/s)":     "🌬️",
    "Précipitations (mm)":      "🌧️",
    "Pression de surface (hPa)":"📈",
}

NO_DATA = {-999.0, -9999.0, -999, -9999}

# ================= FONCTIONS UTILITAIRES =================
def safe_val(value):
    """Return float or None for missing sentinel values."""
    try:
        v = float(value)
        return None if v in NO_DATA else v
    except (TypeError, ValueError):
        return None

def fmt(value, decimals=2):
    v = safe_val(value)
    return f"{v:.{decimals}f}" if v is not None else "N/A"

# ================= NASA POWER API =================
@st.cache_data(show_spinner=False, ttl=3600)
def get_nasa_data(lat: float, lon: float, start: date, end: date) -> dict:
    """Fetch daily NASA POWER data for a date range."""
    start_str = start.strftime("%Y%m%d")
    end_str   = end.strftime("%Y%m%d")
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters={NASA_PARAMS}"
        f"&community=RE"
        f"&latitude={lat}&longitude={lon}"
        f"&start={start_str}&end={end_str}"
        f"&format=JSON"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()

# ================= GÉOCODAGE =================
@st.cache_data(show_spinner=False)
def geocode_city(city: str) -> tuple[float, float]:
    """Return (lat, lon) for a city name using Nominatim."""
    url = f"https://nominatim.openstreetmap.org/search?q={city}&format=json&limit=1"
    headers = {"User-Agent": "SolarEnergyApp/1.0"}
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if not data:
        raise ValueError(f"Ville '{city}' introuvable.")
    return float(data[0]["lat"]), float(data[0]["lon"])

# ================= CALCUL SOLAIRE =================
def compute_energy(
    ghi_series: pd.Series,       # kWh/m²/j per day
    panel_area_m2: float,
    efficiency_pct: float,       # nominal panel efficiency %
    temp_series: pd.Series,      # °C
    tilt_deg: float,             # panel tilt from horizontal
    azimuth_deg: float,          # 0=South, ±90=East/West, 180=North
    dust_loss_pct: float,        # soiling loss %
    wiring_loss_pct: float,      # wiring/cable loss %
    inverter_eff_pct: float,     # inverter efficiency %
) -> pd.DataFrame:
    """
    Full technical energy calculation with:
    - Tilt & orientation correction (transposition factor)
    - Temperature derating (silicon: -0.4 %/°C above 25°C)
    - Dust/soiling loss
    - Wiring loss
    - Inverter efficiency

    Returns a DataFrame with daily breakdown.
    """
    df = pd.DataFrame({
        "Date": ghi_series.index,
        "GHI (kWh/m²/j)": ghi_series.values,
        "T_ambiante (°C)": temp_series.reindex(ghi_series.index).values,
    })

    # --- 1. Tilt & Orientation correction ---
    # Simplified transposition: cos(tilt)*GHI + sin(tilt)*DHI
    # For simplicity we use an isotropic model with tilt factor:
    # POA ≈ GHI × [cos²(tilt/2) + albedo × sin²(tilt/2)]
    # A common practical shortcut: POA ≈ GHI × cos(tilt) for ground-mounted
    import math
    tilt_r = math.radians(tilt_deg)
    # Azimuth penalty: South=1.0, East/West≈0.85, North≈0.7 (Guinea latitude ~11°N)
    azimuth_factor = max(0.65, 1.0 - abs(azimuth_deg) / 180 * 0.35)
    tilt_factor    = math.cos(tilt_r) + 0.5 * math.sin(tilt_r)  # ground + diffuse
    orientation_factor = tilt_factor * azimuth_factor

    df["Facteur orientation"] = round(orientation_factor, 4)
    df["POA (kWh/m²/j)"] = df["GHI (kWh/m²/j)"] * orientation_factor

    # --- 2. Temperature derating ---
    # Cell temp ≈ T_ambient + 25°C (NOCT approximation)
    TEMP_COEFF = -0.004   # -0.4 %/°C (standard silicon)
    STCO_TEMP  = 25.0
    NOCT_RISE  = 25.0
    df["T_cellule (°C)"] = df["T_ambiante (°C)"].fillna(28) + NOCT_RISE
    df["Facteur température"] = 1 + TEMP_COEFF * (df["T_cellule (°C)"] - STCO_TEMP)
    df["Facteur température"] = df["Facteur température"].clip(lower=0.5, upper=1.05)

    # --- 3. Combine all losses ---
    dust_factor    = 1 - dust_loss_pct    / 100
    wiring_factor  = 1 - wiring_loss_pct  / 100
    inverter_factor = inverter_eff_pct    / 100
    nominal_eff    = efficiency_pct       / 100

    df["PR (Performance Ratio)"] = (
        df["Facteur température"] * dust_factor * wiring_factor * inverter_factor
    ).round(4)

    # --- 4. Energy output ---
    # E = POA × Area × η_nominal × PR
    df["Énergie brute (kWh)"] = df["POA (kWh/m²/j)"] * panel_area_m2 * nominal_eff
    df["Énergie nette (kWh)"] = (df["Énergie brute (kWh)"] * df["PR (Performance Ratio)"]).round(4)
    df["Énergie nette (kWh)"] = df["Énergie nette (kWh)"].clip(lower=0)

    return df

# ================= MAIN =================
def main():
    # ── Sidebar inputs ──────────────────────────────────────────────────────
    st.sidebar.title("🔍 Paramètres")

    city = st.sidebar.text_input("🏙️ Ville", "Conakry")

    max_date = date.today() - timedelta(days=7)
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("📅 Début", value=date(2024, 1, 1),
                                   min_value=date(1990, 1, 1), max_value=max_date)
    with col2:
        end_date = st.date_input("📅 Fin", value=min(date(2024, 1, 31), max_date),
                                 min_value=date(1990, 1, 1), max_value=max_date)

    if start_date > end_date:
        st.sidebar.error("La date de début doit être antérieure à la date de fin.")
        return

    st.sidebar.markdown("---")
    st.sidebar.subheader("🔆 Configuration du système solaire")

    num_panels   = st.sidebar.number_input("Nombre de panneaux", min_value=1, step=1, value=10)
    panel_length = st.sidebar.number_input("Longueur d'un panneau (m)", min_value=0.1, step=0.05, value=1.65)
    panel_width  = st.sidebar.number_input("Largeur d'un panneau (m)",  min_value=0.1, step=0.05, value=1.00)
    efficiency   = st.sidebar.slider("⚡ Efficacité nominale des panneaux (%)",
                                     min_value=5, max_value=30, value=18, step=1,
                                     help="Rendement nominal du panneau (typique: 15–22%)")
    total_area   = num_panels * panel_length * panel_width

    st.sidebar.markdown("---")
    st.sidebar.subheader("📐 Orientation & Inclinaison")
    tilt_deg    = st.sidebar.slider("Inclinaison (°) — 0=horizontal, 90=vertical",
                                    0, 90, 15, help="Optimal ~latitude pour maximiser l'énergie annuelle")
    azimuth_deg = st.sidebar.slider("Azimut (°) — 0=Sud, +90=Ouest, -90=Est",
                                    -180, 180, 0)

    st.sidebar.markdown("---")
    st.sidebar.subheader("📉 Pertes système")
    dust_loss    = st.sidebar.slider("Pertes poussière/salissure (%)", 0, 20, 5)
    wiring_loss  = st.sidebar.slider("Pertes câblage/connexions (%)",  0, 10, 2)
    inverter_eff = st.sidebar.slider("Efficacité onduleur (%)",        80, 100, 96)

    # ── Géocodage ───────────────────────────────────────────────────────────
    with st.spinner(f"Recherche des coordonnées de {city}…"):
        try:
            lat, lon = geocode_city(city)
        except Exception as e:
            st.error(f"❌ Géocodage échoué : {e}")
            return

    # ── Chargement NASA POWER ───────────────────────────────────────────────
    with st.spinner("Chargement des données NASA POWER…"):
        try:
            raw = get_nasa_data(lat, lon, start_date, end_date)
        except requests.exceptions.RequestException as e:
            st.error(f"❌ Erreur réseau NASA POWER : {e}")
            return
        except Exception as e:
            st.error(f"❌ Erreur inattendue : {e}")
            return

    params = raw.get("properties", {}).get("parameter", {})
    if not params:
        st.error("Aucune donnée reçue de NASA POWER.")
        return

    # ── Construire les séries temporelles ───────────────────────────────────
    def param_series(code: str) -> pd.Series:
        raw_dict = params.get(code, {})
        s = pd.Series(
            {pd.to_datetime(k, format="%Y%m%d"): safe_val(v) for k, v in raw_dict.items()}
        ).sort_index()
        return s

    ghi_series  = param_series("ALLSKY_SFC_SW_DWN")
    dni_series  = param_series("ALLSKY_SFC_SW_DNI")
    par_series  = param_series("ALLSKY_SFC_PAR_TOT")
    temp_series = param_series("T2M")

    # Drop days with no GHI data
    ghi_series = ghi_series.dropna()

    if ghi_series.empty:
        st.warning("⚠️ Aucune donnée d'irradiation disponible pour la période choisie.")
        return

    # ── Calcul énergétique ──────────────────────────────────────────────────
    energy_df = compute_energy(
        ghi_series    = ghi_series,
        panel_area_m2 = total_area,
        efficiency_pct= efficiency,
        temp_series   = temp_series,
        tilt_deg      = tilt_deg,
        azimuth_deg   = azimuth_deg,
        dust_loss_pct = dust_loss,
        wiring_loss_pct = wiring_loss,
        inverter_eff_pct= inverter_eff,
    )
    energy_df["Date"] = pd.to_datetime(energy_df["Date"])

    # ── KPI résumé ──────────────────────────────────────────────────────────
    st.subheader(f"📍 {city.title()}  —  {start_date.strftime('%d/%m/%Y')} → {end_date.strftime('%d/%m/%Y')}")
    st.caption(f"Coordonnées : lat={lat:.4f}, lon={lon:.4f} | Surface totale : {total_area:.2f} m² ({num_panels} panneaux)")

    total_energy   = energy_df["Énergie nette (kWh)"].sum()
    avg_daily      = energy_df["Énergie nette (kWh)"].mean()
    avg_ghi        = ghi_series.mean()
    avg_pr         = energy_df["PR (Performance Ratio)"].mean()
    peak_power_kwp = total_area * efficiency / 100  # kWp

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("⚡ Énergie totale",          f"{total_energy:.1f} kWh")
    k2.metric("📅 Énergie moyenne/jour",    f"{avg_daily:.2f} kWh/j")
    k3.metric("🔆 GHI moyen",               f"{avg_ghi:.2f} kWh/m²/j")
    k4.metric("📊 Performance Ratio moyen", f"{avg_pr*100:.1f} %")
    k5.metric("🏭 Puissance crête",         f"{peak_power_kwp:.2f} kWc")

    st.markdown("---")

    # ── Onglets ─────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "☀️ Irradiation", "⚡ Énergie produite", "🌡️ Météo", "📋 Données brutes"
    ])

    # ── Tab 1 : Irradiation ─────────────────────────────────────────────────
    with tab1:
        st.subheader("Irradiation journalière")

        irrad_df = pd.DataFrame({
            "Date": ghi_series.index,
            "GHI (kWh/m²/j)": ghi_series.values,
            "DNI (kWh/m²/j)": dni_series.reindex(ghi_series.index).values,
            "PAR (W/m²)":      par_series.reindex(ghi_series.index).values,
        }).dropna(subset=["GHI (kWh/m²/j)"])

        irrad_melted = irrad_df.melt("Date", var_name="Type", value_name="Valeur")
        irrad_chart = (
            alt.Chart(irrad_melted)
            .mark_line(point=True)
            .encode(
                x=alt.X("Date:T", title="Date"),
                y=alt.Y("Valeur:Q", title="Valeur"),
                color=alt.Color("Type:N"),
                tooltip=["Date:T", "Type:N", alt.Tooltip("Valeur:Q", format=".3f")],
            )
            .properties(height=350, title="GHI / DNI / PAR journaliers")
            .interactive()
        )
        st.altair_chart(irrad_chart, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("GHI moyen",    f"{irrad_df['GHI (kWh/m²/j)'].mean():.3f} kWh/m²/j")
        c2.metric("DNI moyen",    f"{irrad_df['DNI (kWh/m²/j)'].mean():.3f} kWh/m²/j")
        c3.metric("PAR moyen",    f"{irrad_df['PAR (W/m²)'].mean():.1f} W/m²")

    # ── Tab 2 : Énergie produite ────────────────────────────────────────────
    with tab2:
        st.subheader("Énergie nette produite")

        energy_chart = (
            alt.Chart(energy_df)
            .mark_bar(color="#F4A300")
            .encode(
                x=alt.X("Date:T", title="Date"),
                y=alt.Y("Énergie nette (kWh):Q", title="Énergie (kWh)"),
                tooltip=[
                    "Date:T",
                    alt.Tooltip("Énergie nette (kWh):Q", format=".3f"),
                    alt.Tooltip("PR (Performance Ratio):Q", format=".3f"),
                    alt.Tooltip("GHI (kWh/m²/j):Q", format=".3f"),
                ],
            )
            .properties(height=300, title="Production quotidienne d'énergie nette")
            .interactive()
        )
        st.altair_chart(energy_chart, use_container_width=True)

        # Breakdown des pertes
        st.subheader("🔎 Décomposition des pertes journalières")
        loss_df = energy_df[["Date", "Énergie brute (kWh)", "Énergie nette (kWh)"]].copy()
        loss_df["Pertes totales (kWh)"] = (loss_df["Énergie brute (kWh)"] - loss_df["Énergie nette (kWh)"]).clip(lower=0)

        loss_melted = loss_df.melt("Date", var_name="Catégorie", value_name="kWh")
        loss_chart = (
            alt.Chart(loss_melted)
            .mark_bar()
            .encode(
                x=alt.X("Date:T"),
                y=alt.Y("kWh:Q"),
                color=alt.Color("Catégorie:N",
                    scale=alt.Scale(
                        domain=["Énergie brute (kWh)", "Énergie nette (kWh)", "Pertes totales (kWh)"],
                        range=["#FDD835", "#43A047", "#E53935"]
                    )
                ),
                tooltip=["Date:T", "Catégorie:N", alt.Tooltip("kWh:Q", format=".3f")],
            )
            .properties(height=280)
            .interactive()
        )
        st.altair_chart(loss_chart, use_container_width=True)

        # Tableau récap des pertes
        total_brut = energy_df["Énergie brute (kWh)"].sum()
        temp_loss  = total_brut * (1 - energy_df["Facteur température"].mean())
        dust_loss_kwh    = total_brut * dust_loss / 100
        wiring_loss_kwh  = total_brut * wiring_loss / 100
        inverter_loss_kwh= total_brut * (1 - inverter_eff / 100)

        recap = pd.DataFrame({
            "Source de perte": ["Température cellule", "Poussière/Salissure", "Câblage", "Onduleur"],
            "Perte estimée (kWh)": [
                round(temp_loss, 2),
                round(dust_loss_kwh, 2),
                round(wiring_loss_kwh, 2),
                round(inverter_loss_kwh, 2),
            ],
            "Perte (%)": [
                round(temp_loss / total_brut * 100, 1) if total_brut else 0,
                round(dust_loss, 1),
                round(wiring_loss, 1),
                round(100 - inverter_eff, 1),
            ]
        })
        st.dataframe(recap, use_container_width=True, hide_index=True)

    # ── Tab 3 : Météo ───────────────────────────────────────────────────────
    with tab3:
        st.subheader("Paramètres météorologiques")
        met_df = pd.DataFrame({
            "Date":                     temp_series.index,
            "Température (°C)":         temp_series.values,
            "Humidité relative (%)":    param_series("RH2M").reindex(temp_series.index).values,
            "Vent 10m (m/s)":           param_series("WS10M").reindex(temp_series.index).values,
            "Précipitations (mm)":      param_series("PRECTOTCORR").reindex(temp_series.index).values,
        }).dropna()

        for col, color in [("Température (°C)", "#E53935"), ("Humidité relative (%)", "#1E88E5"),
                           ("Vent 10m (m/s)", "#43A047"), ("Précipitations (mm)", "#8E24AA")]:
            ch = (
                alt.Chart(met_df)
                .mark_line()
                .encode(
                    x=alt.X("Date:T"),
                    y=alt.Y(f"{col}:Q", title=col),
                    tooltip=["Date:T", alt.Tooltip(f"{col}:Q", format=".2f")],
                    color=alt.value(color)
                )
                .properties(height=180, title=col)
                .interactive()
            )
            st.altair_chart(ch, use_container_width=True)

    # ── Tab 4 : Données brutes ──────────────────────────────────────────────
    with tab4:
        st.subheader("Tableau complet des données")
        full_df = energy_df.merge(
            pd.DataFrame({
                "Date": ghi_series.index,
                "DNI (kWh/m²/j)": dni_series.reindex(ghi_series.index).values,
                "PAR (W/m²)":     par_series.reindex(ghi_series.index).values,
            }),
            on="Date", how="left"
        )
        full_df["Date"] = full_df["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(full_df, use_container_width=True, hide_index=True)

        csv_data = full_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Télécharger toutes les données (CSV)",
            data=csv_data,
            file_name=f"{city.lower()}_{start_date}_{end_date}_solar.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.info(
        "ℹ️ Les valeurs N/A ou manquantes correspondent aux jours sans données NASA POWER disponibles. "
        "NASA POWER a un délai de ~7 jours par rapport à la date actuelle."
    )

# ================= RUN =================
if __name__ == "__main__":
    main()

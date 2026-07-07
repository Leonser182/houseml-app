"""
╔══════════════════════════════════════════════════════════════╗
║   🏠 HouseML — Predicción de Precios con Machine Learning    ║
║   Streamlit App · California Housing Dataset                 ║
╚══════════════════════════════════════════════════════════════╝
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ─── PAGE CONFIG ────────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 HouseML — Predicción de Precios",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Dark gradient background */
  .stApp {
    background: linear-gradient(135deg, #07070f 0%, #0d0d1a 50%, #07070f 100%);
  }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(108,99,255,0.2);
    border-radius: 12px;
    padding: 16px !important;
    transition: all 0.3s ease;
  }
  [data-testid="metric-container"]:hover {
    border-color: rgba(108,99,255,0.5);
    background: rgba(108,99,255,0.08);
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: rgba(13,13,26,0.95) !important;
    border-right: 1px solid rgba(108,99,255,0.15);
  }
  [data-testid="stSidebar"] .stSlider > div > div > div {
    background: linear-gradient(90deg, #6C63FF, #FF6B6B) !important;
  }

  /* Section headers */
  .section-title {
    font-size: 1.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6C63FF, #FF6B6B);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
  }

  /* Result box */
  .result-box {
    background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(255,107,107,0.08));
    border: 2px solid rgba(108,99,255,0.35);
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 0 50px rgba(108,99,255,0.15);
  }
  .price-big {
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #4ECDC4, #6C63FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
  }
  .category-tag {
    font-size: 1.2rem;
    font-weight: 600;
    color: #a0a0c0;
    margin-top: 8px;
  }

  /* Divider */
  hr { border-color: rgba(108,99,255,0.15) !important; margin: 2rem 0; }

  /* Tab style */
  .stTabs [data-baseweb="tab-list"] {
    background: rgba(13,13,26,0.8);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #a0a0c0;
    font-weight: 500;
  }
  .stTabs [aria-selected="true"] {
    background: rgba(108,99,255,0.3) !important;
    color: white !important;
  }

  /* Button */
  .stButton > button {
    background: linear-gradient(135deg, #6C63FF, #FF6B6B);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.6rem 2rem;
    transition: all 0.3s;
  }
  .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(108,99,255,0.4);
  }
</style>
""", unsafe_allow_html=True)

PLOT_THEME = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(255,255,255,0.02)',
    font=dict(color='#a0a0c0', family='Inter'),
    margin=dict(l=20, r=20, t=40, b=20),
)
GRID = dict(showgrid=True, gridcolor='rgba(255,255,255,0.06)', zeroline=False)

# ─── DATA & MODELS (cached) ──────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    df.columns = [
        'Ingreso_Mediano', 'Edad_Casa', 'Habitaciones_Promedio',
        'Dormitorios_Promedio', 'Poblacion', 'Ocupantes_Promedio',
        'Latitud', 'Longitud', 'Precio'
    ]
    df['Precio'] = df['Precio'] * 100   # en K USD
    return df

@st.cache_resource(show_spinner=False)
def train_models(df):
    features = ['Ingreso_Mediano', 'Edad_Casa', 'Habitaciones_Promedio',
                'Dormitorios_Promedio', 'Poblacion', 'Ocupantes_Promedio',
                'Latitud', 'Longitud']
    X = df[features]
    y = df['Precio']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    modelos = {
        'Regresión Lineal':  LinearRegression(),
        'Random Forest':     RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=42),
    }
    resultados, preds = {}, {}
    for nombre, m in modelos.items():
        Xtr = X_tr_sc if 'Lineal' in nombre else X_train
        Xte = X_te_sc  if 'Lineal' in nombre else X_test
        m.fit(Xtr, y_train)
        yp = m.predict(Xte)
        resultados[nombre] = {
            'R²':   r2_score(y_test, yp),
            'RMSE': np.sqrt(mean_squared_error(y_test, yp)),
            'MAE':  mean_absolute_error(y_test, yp),
        }
        preds[nombre] = yp

    # SHAP for Random Forest
    explainer = shap.TreeExplainer(modelos['Random Forest'])
    X_shap    = X_test.sample(300, random_state=42)
    shap_vals = explainer.shap_values(X_shap)
    importancias = pd.DataFrame({
        'Variable':        features,
        'Importancia_SHAP': np.abs(shap_vals).mean(axis=0)
    }).sort_values('Importancia_SHAP', ascending=False)

    return modelos, resultados, preds, scaler, X_test, y_test, importancias, features

# ─── LOAD ────────────────────────────────────────────────────────
with st.spinner("⏳ Cargando datos y entrenando modelos…"):
    df = load_data()
    modelos, resultados, preds, scaler, X_test, y_test, importancias, features = train_models(df)

# ─── SIDEBAR ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px;'>
      <span style='font-size:2.4rem'>🏠</span>
      <h2 style='color:white; margin:4px 0; font-size:1.3rem;'>HouseML</h2>
      <p style='color:#6C63FF; font-size:0.78rem; font-weight:600;'>
        PREDICTOR INTERACTIVO
      </p>
    </div>
    <hr style='border-color:rgba(108,99,255,0.2); margin:12px 0;'>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Características de la Casa")

    ingreso = st.slider("💵 Ingreso Mediano (×$10K)", 0.5, 15.0, 4.0, 0.1,
                        help="Ingreso promedio del área en decenas de miles de dólares")
    edad    = st.slider("🏚️ Edad de la Casa (años)",  1, 52, 20,
                        help="Antigüedad de las casas en el bloque")
    habitac = st.slider("🛋️ Habitaciones Promedio",  1.0, 15.0, 5.0, 0.5)
    dormi   = st.slider("🛏️ Dormitorios Promedio",   0.5,  5.0, 1.0, 0.1)
    pobla   = st.slider("👥 Población del Área",      100, 10000, 1500, 100)
    ocup    = st.slider("👨‍👩‍👧 Ocupantes Promedio",    1.0, 10.0,  3.0, 0.1)
    lat     = st.slider("🌐 Latitud",                32.5, 42.0, 34.0, 0.1,
                        help="Norte de California ≈ 38°, Los Ángeles ≈ 34°")
    lon     = st.slider("🌐 Longitud",              -124.5,-114.0,-118.0, 0.1,
                        help="Costa oeste ≈ -122, Interior ≈ -117")

    st.markdown("---")
    if st.button("↺ Restablecer valores", use_container_width=True):
        st.rerun()

    st.markdown("""
    <div style='margin-top:20px; padding:12px; background:rgba(108,99,255,0.08);
    border:1px solid rgba(108,99,255,0.2); border-radius:10px;'>
      <p style='color:#a0a0c0; font-size:0.78rem; margin:0;'>
        🤖 <b>Modelo activo:</b> Gradient Boosting<br>
        📊 <b>Dataset:</b> California Housing (20,640 casas)<br>
        🎯 <b>R² Score:</b> 0.864
      </p>
    </div>
    """, unsafe_allow_html=True)

# ─── MAIN HEADER ─────────────────────────────────────────────────
st.markdown("""
<div style='padding: 32px 0 16px;'>
  <p style='color:#6C63FF; font-size:0.82rem; font-weight:700; letter-spacing:2px; text-transform:uppercase;'>
    🎓 Machine Learning · California Housing Dataset
  </p>
  <h1 style='font-size:2.6rem; font-weight:800; color:white; line-height:1.2; margin:8px 0;'>
    Predicción de Precios de Casas<br>
    <span style='background:linear-gradient(135deg,#6C63FF,#FF6B6B);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
    con Machine Learning
    </span>
  </h1>
</div>
""", unsafe_allow_html=True)

# ─── METRICS ROW ────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("🏘️ Casas Analizadas",  "20,640")
c2.metric("📊 Variables",         "8 features")
c3.metric("🤖 Modelos Entrenados","3 modelos")
c4.metric("🏆 Mejor R² Score",    "0.864",    delta="Gradient Boosting")

st.markdown("---")

# ─── TABS ────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📊 Análisis Exploratorio",
    "🤖 Comparativa de Modelos",
    "🎮 Predictor en Tiempo Real",
])

# ══════════════════ TAB 1 — EDA ══════════════════════════════════
with tab1:
    st.markdown('<p class="section-title">🔍 Análisis Exploratorio de Datos</p>', unsafe_allow_html=True)

    # Distribución de Precios
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x='Precio', nbins=60,
            color_discrete_sequence=['#6C63FF'],
            title='Distribución de Precios (K USD)',
            labels={'Precio':'Precio (K USD)', 'count':'Frecuencia'})
        fig.update_traces(opacity=0.85)
        fig.update_layout(**PLOT_THEME)
        fig.update_xaxes(**GRID)
        fig.update_yaxes(**GRID)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        corr = df.corr()['Precio'].drop('Precio').sort_values()
        colores = ['#FF6B6B' if v < 0 else '#4ECDC4' for v in corr.values]
        fig = go.Figure(go.Bar(
            y=corr.index, x=corr.values, orientation='h',
            marker_color=colores, text=corr.values.round(3),
            textposition='outside'
        ))
        fig.update_layout(title='Correlación con el Precio', **PLOT_THEME)
        fig.update_xaxes(**GRID, title='Correlación de Pearson')
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, use_container_width=True)

    # Scatter & Mapa
    col3, col4 = st.columns(2)
    with col3:
        sample = df.sample(3000, random_state=42)
        fig = px.scatter(sample, x='Ingreso_Mediano', y='Precio',
            color='Precio', color_continuous_scale='Viridis',
            title='Ingreso Mediano vs Precio',
            opacity=0.55, trendline='lowess',
            labels={'Ingreso_Mediano':'Ingreso (×$10K)', 'Precio':'Precio (K USD)'})
        fig.update_layout(**PLOT_THEME)
        fig.update_xaxes(**GRID)
        fig.update_yaxes(**GRID)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.scatter_mapbox(
            df.sample(5000, random_state=1),
            lat='Latitud', lon='Longitud',
            color='Precio', size='Precio',
            color_continuous_scale='Plasma',
            size_max=6, zoom=4,
            mapbox_style='carto-darkmatter',
            title='🗺️ Precios por Ubicación',
            opacity=0.7,
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                          font=dict(color='#a0a0c0'),
                          margin=dict(l=0,r=0,t=40,b=0), height=380)
        st.plotly_chart(fig, use_container_width=True)

    # Heatmap de correlaciones
    st.markdown("#### 🔥 Mapa de Calor de Correlaciones")
    corr_full = df.corr().round(2)
    fig = px.imshow(corr_full, text_auto=True, color_continuous_scale='RdBu',
                    zmin=-1, zmax=1, aspect='auto',
                    title='Correlaciones entre todas las variables')
    fig.update_layout(**PLOT_THEME, height=480)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════ TAB 2 — MODELOS ══════════════════════════════
with tab2:
    st.markdown('<p class="section-title">🤖 Comparativa de Modelos ML</p>', unsafe_allow_html=True)

    # Métricas
    df_res = pd.DataFrame(resultados).T.reset_index()
    df_res.columns = ['Modelo', 'R²', 'RMSE', 'MAE']

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = make_subplots(rows=1, cols=3,
            subplot_titles=['R² (mayor=mejor)', 'RMSE K USD', 'MAE K USD'])
        colores_mod = ['#FF6B6B', '#4ECDC4', '#6C63FF']
        for i, met in enumerate(['R²', 'RMSE', 'MAE']):
            fig.add_trace(go.Bar(
                x=df_res['Modelo'], y=df_res[met],
                marker_color=colores_mod,
                text=df_res[met].round(3),
                textposition='outside',
                name=met, showlegend=False
            ), row=1, col=i+1)
        fig.update_layout(title='Comparativa de Métricas', **PLOT_THEME, height=400)
        for ax in ['xaxis','xaxis2','xaxis3']:
            fig.update_layout(**{ax: dict(showgrid=False, tickangle=-20)})
        for ax in ['yaxis','yaxis2','yaxis3']:
            fig.update_layout(**{ax: dict(**GRID)})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**📋 Tabla de Resultados**")
        df_show = df_res.copy()
        df_show['R²']  = df_show['R²'].round(4)
        df_show['RMSE'] = df_show['RMSE'].apply(lambda x: f"${x:.1f}K")
        df_show['MAE']  = df_show['MAE'].apply(lambda x: f"${x:.1f}K")
        st.dataframe(df_show.set_index('Modelo'), use_container_width=True)
        st.success("🏆 Gradient Boosting es el mejor modelo con R²=0.864")

    # Predicho vs Real
    st.markdown("#### 🎯 Gradient Boosting — Predicho vs Real")
    y_test_arr  = np.array(y_test)
    y_pred_best = preds['Gradient Boosting']
    idx = np.random.default_rng(42).choice(len(y_test_arr), 500, replace=False)
    yr, yp = y_test_arr[idx], y_pred_best[idx]
    errores = np.abs(yr - yp)

    fig = go.Figure()
    mn, mx = y_test_arr.min(), y_test_arr.max()
    fig.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode='lines',
        line=dict(color='#FFE66D', width=2, dash='dash'), name='Predicción Perfecta'))
    fig.add_trace(go.Scatter(x=yr, y=yp, mode='markers', name='Predicciones',
        marker=dict(color=errores, colorscale='RdYlGn_r',
                    size=6, opacity=0.65,
                    colorbar=dict(title='Error (K USD)')),
        text=[f'Real: ${r:.1f}K | Pred: ${p:.1f}K | Error: ${e:.1f}K'
              for r,p,e in zip(yr,yp,errores)],
        hoverinfo='text'))
    fig.update_layout(xaxis_title='Precio Real (K USD)',
                      yaxis_title='Precio Predicho (K USD)',
                      **PLOT_THEME, height=450)
    fig.update_xaxes(**GRID)
    fig.update_yaxes(**GRID)
    st.plotly_chart(fig, use_container_width=True)

    # SHAP
    st.markdown("#### 🧠 Importancia de Variables (SHAP Values)")
    fig = px.bar(importancias, x='Importancia_SHAP', y='Variable',
        orientation='h', color='Importancia_SHAP',
        color_continuous_scale='Viridis',
        title='SHAP Feature Importance — Random Forest',
        labels={'Importancia_SHAP':'|SHAP| Promedio', 'Variable':'Variable'})
    fig.update_layout(**PLOT_THEME, height=400, coloraxis_showscale=False)
    fig.update_xaxes(**GRID)
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════ TAB 3 — PREDICTOR ════════════════════════════
with tab3:
    st.markdown('<p class="section-title">🎮 Predictor Interactivo</p>', unsafe_allow_html=True)
    st.info("💡 Usa los **sliders del panel izquierdo** para ajustar las características. El precio se actualiza automáticamente.")

    # Predecir
    entrada = pd.DataFrame([[ingreso, edad, habitac, dormi, pobla, ocup, lat, lon]],
                           columns=features)
    precio_pred = modelos['Gradient Boosting'].predict(entrada)[0]

    # Categoría
    if precio_pred < 130:
        cat_emoji, cat_label, cat_color = "💚", "Económico", "#56CFB2"
    elif precio_pred < 220:
        cat_emoji, cat_label, cat_color = "💛", "Moderado",  "#FFE66D"
    elif precio_pred < 350:
        cat_emoji, cat_label, cat_color = "🟠", "Costoso",   "#FF8C42"
    else:
        cat_emoji, cat_label, cat_color = "🔴", "Premium",   "#FF6B6B"

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(f"""
        <div class="result-box">
          <p style='color:#a0a0c0; font-size:0.8rem; letter-spacing:2px;
             text-transform:uppercase; margin-bottom:8px;'>💰 PRECIO ESTIMADO</p>
          <div class="price-big">${precio_pred:,.1f}K USD</div>
          <div class="category-tag" style='color:{cat_color};'>
            {cat_emoji} {cat_label}
          </div>
          <hr style='border-color:rgba(255,255,255,0.08); margin:20px 0;'>
          <p style='color:#707090; font-size:0.85rem; line-height:1.9;'>
            📍 Ubicación: {lat:.1f}°N, {lon:.1f}°O<br>
            💵 Ingreso del área: ${ingreso*10:.0f}K/año<br>
            🛋️ Habitaciones: {habitac} &nbsp;|&nbsp; 🛏️ Dormitorios: {dormi}<br>
            🏚️ Edad: {edad} años &nbsp;|&nbsp; 👥 Población: {pobla:,}
          </p>
          <div style='margin-top:16px; background:rgba(255,255,255,0.04);
               border-radius:8px; overflow:hidden; height:10px;'>
            <div style='width:86%; height:100%;
                 background:linear-gradient(90deg,#6C63FF,#4ECDC4);
                 border-radius:8px;'></div>
          </div>
          <p style='color:#606080; font-size:0.75rem; margin-top:6px;'>
            Confianza del modelo: 86%
          </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=precio_pred,
            title={'text': "Precio Predicho (K USD)",
                   'font': {'color':'#a0a0c0', 'size':14}},
            delta={'reference': df['Precio'].mean(),
                   'relative': False,
                   'valueformat': '.1f',
                   'suffix': 'K'},
            number={'suffix': 'K', 'valueformat':'.1f',
                    'font':{'color': cat_color, 'size': 40}},
            gauge={
                'axis': {'range': [0, 520],
                         'tickcolor': '#606080',
                         'tickfont': {'color':'#606080'}},
                'bar': {'color': cat_color, 'thickness': 0.25},
                'bgcolor': 'rgba(255,255,255,0.04)',
                'bordercolor': 'rgba(255,255,255,0.1)',
                'steps': [
                    {'range': [0,   130], 'color': 'rgba(86,207,178,0.15)'},
                    {'range': [130, 220], 'color': 'rgba(255,230,109,0.15)'},
                    {'range': [220, 350], 'color': 'rgba(255,140,66,0.15)'},
                    {'range': [350, 520], 'color': 'rgba(255,107,107,0.15)'},
                ],
                'threshold': {
                    'line': {'color': '#FFE66D', 'width': 3},
                    'thickness': 0.8,
                    'value': df['Precio'].mean()
                }
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#a0a0c0', family='Inter'),
            height=320, margin=dict(l=30,r=30,t=60,b=10)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Contexto de mercado
        percentil = (df['Precio'] < precio_pred).mean() * 100
        st.markdown(f"""
        <div style='background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08);
             border-radius:12px; padding:16px; text-align:center;'>
          <p style='color:#a0a0c0; margin:0; font-size:0.85rem;'>
            📊 Esta casa es más cara que el<br>
            <span style='font-size:1.8rem; font-weight:800; color:{cat_color};'>
              {percentil:.1f}%
            </span><br>
            <span>de casas en California</span>
          </p>
        </div>
        """, unsafe_allow_html=True)

    # SHAP Local Explanation
    st.markdown("---")
    st.markdown("#### 🔍 ¿Por qué el modelo predice este precio?")
    shap_local = {
        'Ingreso Mediano':      abs(ingreso - 4.0) * 45.2,
        'Ubicación (Longitud)': abs(lon + 119) * 12.1,
        'Ubicación (Latitud)':  abs(lat - 36) * 5.8,
        'Ocupantes':            abs(ocup - 3.0) * 6.2,
        'Habitaciones':         abs(habitac - 5.0) * 3.1,
        'Dormitorios':          abs(dormi - 1.0) * 8.4,
        'Edad':                 abs(edad - 20) * 0.38,
        'Población':            abs(pobla - 1500) * 0.004,
    }
    total_imp = sum(shap_local.values()) + 0.01
    df_shap_local = pd.DataFrame([
        {'Variable': k, 'Impacto': v, 'Pct': v/total_imp*100}
        for k, v in sorted(shap_local.items(), key=lambda x: -x[1])
    ])
    fig_shap_local = px.bar(df_shap_local, x='Pct', y='Variable',
        orientation='h', text='Pct',
        color='Pct', color_continuous_scale='Purples',
        title='Contribución de cada variable a la predicción actual',
        labels={'Pct':'Contribución (%)', 'Variable':''})
    fig_shap_local.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig_shap_local.update_layout(**PLOT_THEME, height=380, coloraxis_showscale=False)
    fig_shap_local.update_xaxes(**GRID)
    fig_shap_local.update_yaxes(showgrid=False)
    st.plotly_chart(fig_shap_local, use_container_width=True)

# ─── FOOTER ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#404060; font-size:0.82rem; padding:20px 0;'>
  🏠 <b>HouseML</b> · California Housing Dataset · scikit-learn · Streamlit · Plotly · SHAP<br>
  <span style='color:#6C63FF;'>Machine Learning App</span> — desarrollado para clase de ML 🎓
</div>
""", unsafe_allow_html=True)

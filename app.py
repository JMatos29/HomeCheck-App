import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from config_utils import NOMES_CLASSES, preprocessar_imagem_rgb

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="HomeCheck | Inspeção Técnica de Edifícios",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- CSS PARA WEBSITE REALISTA (COM CONTRASTE 100% LEGÍVEL) ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Fundo geral claro */
    .stApp {
        background-color: #F4F6F9 !important;
        color: #1E293B !important;
    }

    /* Forçar texto escuro em todos os widgets nativos (Radio, Uploader, Sliders) */
    .stRadio label, .stRadio p, .stFileUploader label, .stFileUploader p,
    .stSlider label, .stSlider p, div[data-testid="stMarkdownContainer"] p {
        color: #1E293B !important;
    }

    /* Estilizar a caixa do File Uploader para tema claro */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 1.5px dashed #CBD5E1 !important;
        color: #334155 !important;
    }
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small {
        color: #475569 !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background-color: #0F172A !important;
        color: #FFFFFF !important;
        border: none !important;
    }

    /* Estilizar os containers nativos com borda como cartões brancos */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        padding: 0.75rem 1rem !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
        margin-bottom: 1rem !important;
    }

    /* Esconder menus padrão do Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Barra de navegação superior (Navbar) */
    .navbar {
        background-color: #FFFFFF;
        border-bottom: 1px solid #E2E8F0;
        padding: 1rem 2rem;
        margin: -3rem -4rem 1.75rem -4rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    .nav-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .nav-logo {
        background-color: #0F172A;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.95rem;
        padding: 6px 10px;
        border-radius: 6px;
        letter-spacing: 0.5px;
    }
    .nav-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
    }
    .nav-subtitle {
        font-size: 0.85rem;
        color: #64748B;
        border-left: 1px solid #CBD5E1;
        padding-left: 12px;
    }
    .nav-badge {
        background-color: #F1F5F9;
        color: #334155;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 20px;
        border: 1px solid #E2E8F0;
    }

    .card-header {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #475569;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid #F1F5F9;
        padding-bottom: 0.45rem;
    }

    /* Caixa de resultado principal */
    .result-box {
        background-color: #F8FAFC;
        border-left: 4px solid #0284C7;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 1.15rem;
        margin-bottom: 0.9rem;
    }
    .result-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.2rem 0;
    }
    .result-meta {
        font-size: 0.85rem;
        color: #475569;
    }
    .tech-note {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.9rem 1rem;
        font-size: 0.88rem;
        color: #334155;
        line-height: 1.5;
    }

    /* Rodapé */
    .web-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
        font-size: 0.8rem;
        color: #64748B;
        display: flex;
        justify-content: space-between;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DESCRICOES_TECNICAS = {
    0: "Perda de aderência do revestimento ou reboco. Recomenda-se sondagem acústica, remoção do material solto e regularização com argamassa compatível.",
    1: "Oxidação de elementos metálicos ou armaduras expostas. Requer limpeza mecânica até ao metal são, aplicação de inibidor de corrosão e proteção.",
    2: "Fendilhação com abertura significativa na alvenaria ou revestimento. Aconselha-se monitorização da evolução e selagem flexível ou agrafagem.",
    3: "Cavidade ou perfuração localizada no suporte. Necessário preenchimento estrutural e refechamento do acabamento superficial.",
    4: "Mancha de humidade por infiltração, ascensão capilar ou condensação. Identificar e eliminar a origem da água antes da reabilitação do acabamento.",
    5: "Microfissuração superficial associada a retração do reboco ou pintura. Tratamento com limpeza da superfície e esquema de pintura elastomérica.",
}


@st.cache_resource
def carregar_modelo():
    modelo = tf.keras.models.load_model("modelo_edificios_final.keras")
    try:
        with open("artefactos_modelo.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        meta = {}
    return modelo, meta


modelo, meta = carregar_modelo()

if "historico" not in st.session_state:
    st.session_state.historico = []

# --- BARRA DE NAVEGAÇÃO SUPERIOR ---
st.markdown(
    """
    <div class="navbar">
        <div class="nav-brand">
            <span class="nav-logo">HC</span>
            <span class="nav-title">HomeCheck</span>
            <span class="nav-subtitle">Plataforma de Inspeção e Diagnóstico de Edifícios</span>
        </div>
        <div class="nav-badge">Motor: MobileNetV2 · 128×128 px</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- SECÇÃO 1: AQUISIÇÃO DE IMAGEM ---
with st.container(border=True):
    st.markdown('<div class="card-header">1. Aquisição de Imagem da Superfície</div>', unsafe_allow_html=True)

    modo_entrada = st.radio(
        "Método de aquisição:",
        ["Carregar fotografia do dispositivo", "Capturar em tempo real com câmara"],
        horizontal=True,
        label_visibility="collapsed",
    )

    imagem_original = None
    nome_origem = "Imagem"

    if modo_entrada == "Carregar fotografia do dispositivo":
        ficheiro = st.file_uploader(
            "Selecione um ficheiro de imagem (JPG, PNG, BMP)",
            type=["jpg", "jpeg", "png", "bmp"],
        )
        if ficheiro is not None:
            imagem_original = Image.open(ficheiro).convert("RGB")
            nome_origem = ficheiro.name
    else:
        foto_camara = st.camera_input("Enquadre a zona a inspecionar e efetue a captura")
        if foto_camara is not None:
            imagem_original = Image.open(foto_camara).convert("RGB")
            nome_origem = "Captura_Camara"

# --- ÁREA DE ANÁLISE ---
if imagem_original is not None:
    largura, altura = imagem_original.size

    # SECÇÃO 2: ZOOM E ENQUADRAMENTO
    with st.container(border=True):
        st.markdown('<div class="card-header">2. Enquadramento e Região de Interesse (Zoom)</div>', unsafe_allow_html=True)

        c_z1, c_z2, c_z3 = st.columns(3)
        with c_z1:
            zoom = st.slider(
                "Ampliação (Zoom)",
                min_value=1.0,
                max_value=3.0,
                value=1.0,
                step=0.1,
                help="Aumente o zoom para focar diretamente no defeito e excluir parede envolvente.",
            )
        with c_z2:
            pan_x = st.slider(
                "Ajuste Horizontal (%)",
                min_value=-50,
                max_value=50,
                value=0,
                step=5,
                disabled=(zoom == 1.0),
            )
        with c_z3:
            pan_y = st.slider(
                "Ajuste Vertical (%)",
                min_value=-50,
                max_value=50,
                value=0,
                step=5,
                disabled=(zoom == 1.0),
            )

    # Recorte da imagem consoante o Zoom
    if zoom > 1.0:
        nova_larg = int(largura / zoom)
        nova_alt = int(altura / zoom)
        max_desl_x = (largura - nova_larg) // 2
        max_desl_y = (altura - nova_alt) // 2

        centro_x = (largura // 2) + int((pan_x / 50.0) * max_desl_x)
        centro_y = (altura // 2) + int((pan_y / 50.0) * max_desl_y)

        left = max(0, centro_x - nova_larg // 2)
        top = max(0, centro_y - nova_alt // 2)
        right = min(largura, left + nova_larg)
        bottom = min(altura, top + nova_alt)

        imagem_analisar = imagem_original.crop((left, top, right, bottom))
    else:
        imagem_analisar = imagem_original

    # Inferência
    img_np = np.array(imagem_analisar)
    img_proc = preprocessar_imagem_rgb(img_np)
    batch_input = np.expand_dims(img_proc, axis=0)

    probs = modelo.predict(batch_input, verbose=0)[0]
    idx_pred = int(np.argmax(probs))
    confianca = float(probs[idx_pred]) * 100.0
    classe_pred = NOMES_CLASSES[idx_pred]

    # SECÇÕES 3 E 4 LADO A LADO
    col_esq, col_dir = st.columns([1, 1.15], gap="medium")

    with col_esq:
        with st.container(border=True):
            st.markdown('<div class="card-header">3. Registo Visual</div>', unsafe_allow_html=True)
            if zoom > 1.0:
                v1, v2 = st.columns(2)
                with v1:
                    st.image(imagem_original, caption=f"Original ({largura}×{altura} px)", use_container_width=True)
                with v2:
                    st.image(imagem_analisar, caption=f"Área Analisada (Zoom {zoom:.1f}×)", use_container_width=True)
            else:
                st.image(imagem_original, caption=f"Imagem submetida ({largura}×{altura} px)", use_container_width=True)

    with col_dir:
        with st.container(border=True):
            st.markdown('<div class="card-header">4. Resultado da Classificação</div>', unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-meta">Patologia Detetada (Classe C{idx_pred})</div>
                    <div class="result-title">{classe_pred}</div>
                    <div class="result-meta">Nível de confiança: <strong>{confianca:.2f}%</strong> · Ampliação: {zoom:.1f}×</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="tech-note">
                    <strong>Parecer técnico preliminar:</strong><br>
                    {DESCRICOES_TECNICAS[idx_pred]}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Distribuição de probabilidades por classe:**")

            df_probs = pd.DataFrame(
                {
                    "Classe": [f"C{i} · {NOMES_CLASSES[i]}" for i in range(len(probs))],
                    "Probabilidade (%)": [round(float(p) * 100, 2) for p in probs],
                }
            ).sort_values("Probabilidade (%)", ascending=True)

            st.bar_chart(df_probs.set_index("Classe"), horizontal=True, color="#0284C7")

    # Histórico da sessão
    registo = {
        "Ficheiro": nome_origem,
        "Zoom": f"{zoom:.1f}×",
        "Classe Prevista": f"C{idx_pred} · {classe_pred}",
        "Confiança": f"{confianca:.2f}%",
    }
    if not st.session_state.historico or st.session_state.historico[0] != registo:
        st.session_state.historico.insert(0, registo)
        st.session_state.historico = st.session_state.historico[:6]

    if st.session_state.historico:
        with st.container(border=True):
            st.markdown('<div class="card-header">Histórico de Inspeções na Sessão</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(st.session_state.historico), use_container_width=True, hide_index=True)

else:
    with st.container(border=True):
        st.markdown(
            """
            <div style="text-align: center; padding: 2.5rem 1rem;">
                <p style="font-size: 1rem; font-weight: 600; color: #1E293B; margin-bottom: 0.3rem;">
                    Nenhuma imagem selecionada para análise
                </p>
                <p style="font-size: 0.88rem; color: #64748B; margin: 0;">
                    Carregue uma fotografia de uma superfície ou utilize a câmara acima para iniciar a classificação.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --- RODAPÉ ---
st.markdown(
    """
    <div class="web-footer">
        <span>HomeCheck · Sistema de Apoio à Inspeção de Edifícios</span>
        <span>Inteligência Computacional · ISEC / IPC (2026/2027)</span>
    </div>
    """,
    unsafe_allow_html=True,
)

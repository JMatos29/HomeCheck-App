import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from config_utils import NOMES_CLASSES, preprocessar_imagem_rgb

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="HomeCheck AI | Inspeção e Identificação de Falhas Estruturais em Edifícios",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- ESTILO VISUAL PERSONALIZADO (CSS) ---
st.markdown(
    """
    <style>
    /* Fundo e tipografia geral */
    .stApp {
        background-color: #0E1117;
        color: #F0F2F6;
    }
    /* Banner Principal */
    .hero-banner {
        background: linear-gradient(135deg, #1E2530 0%, #141923 100%);
        border-left: 6px solid #FF6B00;
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #A3B1C6;
        margin-top: 0.3rem;
    }
    /* Cartão de Diagnóstico */
    .diag-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-top: 4px solid #FF6B00;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .diag-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #8B949E;
        margin-bottom: 0.2rem;
    }
    .diag-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #FF8C33;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- RECOMENDAÇÕES TÉCNICAS POR CLASSE (VALOR ACRESCENTADO NA DEFESA) ---
DESCRICOES_TECNICAS = {
    0: "Perda de aderência do revestimento/reboco. Recomenda-se picagem da zona solta e regularização com argamassa compatível.",
    1: "Oxidação de elementos metálicos ou armaduras expostas. Requer limpeza mecânica, aplicação de conversor/inibidor de corrosão e proteção.",
    2: "Fendilhação estrutural ou de alvenaria com abertura significativa. Aconselha-se monitorização e selagem com mastique elástico ou agrafagem.",
    3: "Cavidade ou perfuração localizada na alvenaria. Necessário preenchimento estrutural e refechamento do acabamento superficial.",
    4: "Presença de infiltração ou humidade ascendente/condensação. Identificar a origem da água antes de aplicar revestimento respirável.",
    5: "Microfissuração superficial (retração do reboco ou pintura). Tratamento estético com tinta elastomérica após preparação da base.",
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

# --- BARRA LATERAL (ESPECIFICAÇÕES DO SISTEMA) ---
with st.sidebar:
    st.markdown("### 🏗️ HomeCheck AI")
    st.caption("Sistema Inteligente de Inspeção Visual de Edifícios — IC 26/27 (ISEC)")
    st.markdown("---")

    st.markdown("**⚙️ Arquitetura do Classificador**")
    st.markdown(
        f"""
        - **Base Pré-treinada:** `{meta.get('arquitetura_base', 'MobileNetV2 (ImageNet)')}`
        - **Otimização Topo:** `{meta.get('melhor_algoritmo', 'Swarm Intelligence')}`
        - **Input da Rede:** `{meta.get('img_size', [128, 128])[0]}×{meta.get('img_size', [128, 128])[1]} px`
        """
    )

    st.markdown("---")
    st.markdown("**📋 Catálogo de Patologias (6 Classes)**")
    for k, v in NOMES_CLASSES.items():
        st.markdown(f"- **C{k}:** {v}")

# --- CABEÇALHO PRINCIPAL ---
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🏗️ HomeCheck AI — Inspeção de Falhas Estruturais em Edificios</div>
        <div class="hero-subtitle">
            Análise automática de defeitos construtivos em tempo real por Transfer Learning (MobileNetV2)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- REQUISITO (i): SUBMISSÃO VIA FICHEIRO OU CÂMARA ---
tab_upload, tab_camara = st.tabs(["📁 Carregar Fotografia", "📷 Capturar via Câmara"])

imagem_original = None
nome_origem = "Imagem"

with tab_upload:
    ficheiro = st.file_uploader(
        "Arraste ou selecione uma imagem da superfície a inspecionar (JPG, PNG, BMP)",
        type=["jpg", "jpeg", "png", "bmp"],
    )
    if ficheiro is not None:
        imagem_original = Image.open(ficheiro).convert("RGB")
        nome_origem = ficheiro.name

with tab_camara:
    foto_camara = st.camera_input("Aponte a câmara para a zona com defeito e capture")
    if foto_camara is not None:
        imagem_original = Image.open(foto_camara).convert("RGB")
        nome_origem = "Captura_Camara"

# --- ÁREA DE ANÁLISE E DIAGNÓSTICO ---
if imagem_original is not None:
    st.markdown("---")

    # Controlo de Zoom / Enquadramento Interativo
    with st.expander("🔍 Ajustar Zoom e Enquadramento da Região de Interesse (ROI)", expanded=True):
        c_z1, c_z2, c_z3 = st.columns(3)
        with c_z1:
            zoom = st.slider(
                "Nível de Zoom",
                min_value=1.0,
                max_value=3.0,
                value=1.0,
                step=0.1,
                help="Aumente o zoom para focar diretamente no defeito e excluir parede envolvente.",
            )
        with c_z2:
            pan_x = st.slider(
                "Deslocamento Horizontal (%)",
                min_value=-50,
                max_value=50,
                value=0,
                step=5,
                disabled=(zoom == 1.0),
            )
        with c_z3:
            pan_y = st.slider(
                "Deslocamento Vertical (%)",
                min_value=-50,
                max_value=50,
                value=0,
                step=5,
                disabled=(zoom == 1.0),
            )

    # Aplicar recorte (Zoom + Pan) se zoom > 1.0
    largura, altura = imagem_original.size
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

    # REQUISITO (iii): EXECUÇÃO DA CLASSIFICAÇÃO COM O MODELO GUARDADO
    img_np = np.array(imagem_analisar)
    img_proc = preprocessar_imagem_rgb(img_np)
    batch_input = np.expand_dims(img_proc, axis=0)

    probs = modelo.predict(batch_input, verbose=0)[0]
    idx_pred = int(np.argmax(probs))
    confianca = float(probs[idx_pred]) * 100.0
    classe_pred = NOMES_CLASSES[idx_pred]

    # Layout em 2 colunas: Visualização vs. Diagnóstico
    col_img, col_res = st.columns([1.05, 1.15], gap="large")

    with col_img:
        # REQUISITO (ii): APRESENTAR A IMAGEM SUBMETIDA
        st.subheader("🖼️ Imagem Analisada")
        if zoom > 1.0:
            sub1, sub2 = st.columns(2)
            with sub1:
                st.image(imagem_original, caption="Original Submetida", use_container_width=True)
            with sub2:
                st.image(
                    imagem_analisar,
                    caption=f"Região Focada (Zoom {zoom:.1f}x)",
                    use_container_width=True,
                )
        else:
            st.image(
                imagem_original,
                caption=f"Original ({largura}×{altura} px)",
                use_container_width=True,
            )

    with col_res:
        # REQUISITO (iv): CLASSE PREVISTA E PROBABILIDADES ASSOCIADAS
        st.subheader("📊 Diagnóstico do Modelo")

        st.markdown(
            f"""
            <div class="diag-card">
                <div class="diag-label">Patologia Identificada</div>
                <div class="diag-value">C{idx_pred} — {classe_pred}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2)
        m1.metric("Grau de Confiança", f"{confianca:.2f}%")
        m2.metric("Fator de Zoom Aplicado", f"{zoom:.1f}x")

        st.progress(min(int(round(confianca)), 100))

        st.info(f"**Nota Técnica:** {DESCRICOES_TECNICAS[idx_pred]}")

        df_probs = pd.DataFrame(
            {
                "Patologia": [f"C{i} - {NOMES_CLASSES[i]}" for i in range(len(probs))],
                "Confiança (%)": [round(float(p) * 100, 2) for p in probs],
            }
        ).sort_values("Confiança (%)", ascending=True)

        st.markdown("**Distribuição de Probabilidades por Classe:**")
        st.bar_chart(df_probs.set_index("Patologia"), horizontal=True, color="#FF6B00")

    # Registar no histórico da sessão (para testes sucessivos - Requisito v)
    registo = f"{nome_origem} (Zoom {zoom:.1f}x) → C{idx_pred} - {classe_pred} ({confianca:.1f}%)"
    if not st.session_state.historico or st.session_state.historico[0] != registo:
        st.session_state.historico.insert(0, registo)
        st.session_state.historico = st.session_state.historico[:5]

    if st.session_state.historico:
        with st.expander("🕒 Histórico Recente desta Sessão"):
            for item in st.session_state.historico:
                st.write(f"• {item}")

else:
    st.info(
        "👆 Utilize os separadores acima para carregar uma fotografia ou ativar a câmara e iniciar a inspeção."
    )

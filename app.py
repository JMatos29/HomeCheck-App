import json
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageEnhance

from config_utils import NOMES_CLASSES, preprocessar_imagem_rgb

st.set_page_config(
    page_title="HomeCheck — Deteção de Defeitos em Edifícios",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Estilo limpo e natural (sem exageros visuais)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #1E293B;
    }

    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    /* Garantir leitura nítida em qualquer tema do browser */
    label, p, span, div[data-testid="stMarkdownContainer"] p {
        color: #1E293B !important;
    }

    /* Cabeçalho simples de site */
    .topo-site {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.25rem 1.75rem;
        margin-bottom: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .topo-titulo {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A !important;
        margin: 0;
    }
    .topo-desc {
        font-size: 0.9rem;
        color: #64748B !important;
        margin: 0.2rem 0 0 0;
    }
    .topo-info {
        font-size: 0.82rem;
        color: #475569 !important;
        background-color: #F1F5F9;
        padding: 0.4rem 0.85rem;
        border-radius: 6px;
    }

    /* Cartões brancos normais */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
        padding: 1.1rem 1.25rem !important;
    }

    .subtitulo-sec {
        font-size: 1rem;
        font-weight: 600;
        color: #0F172A !important;
        margin-bottom: 0.75rem;
    }

    /* Caixa de upload clara */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 1px dashed #CBD5E1 !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
    }

    /* Cartão de resultado */
    .caixa-resultado {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 8px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .res-classe {
        font-size: 1.35rem;
        font-weight: 700;
        color: #1D4ED8 !important;
        margin: 0.15rem 0;
    }
    .res-detalhe {
        font-size: 0.88rem;
        color: #334155 !important;
    }

    .nota-recomendacao {
        background-color: #F8FAFC;
        border-left: 3px solid #2563EB;
        padding: 0.8rem 1rem;
        font-size: 0.88rem;
        color: #334155 !important;
        margin-top: 0.75rem;
        border-radius: 0 6px 6px 0;
    }

    .aviso-baixa-conf {
        background-color: #FEF3C7;
        border: 1px solid #FDE68A;
        color: #92400E !important;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        font-size: 0.86rem;
        margin-bottom: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

RECOMENDACOES = {
    0: "Desprendimento de reboco ou revestimento. Convém remover o material solto e refazer a camada com argamassa adequada.",
    1: "Presença de ferrugem em elementos metálicos ou armaduras. Recomenda-se limpeza da zona oxidada e aplicação de primário anticorrosivo.",
    2: "Fissura de maior abertura na parede. Aconselha-se acompanhar a evolução da fenda e proceder à sua selagem.",
    3: "Buraco ou cavidade localizada na superfície. Necessário limpar a zona e preencher com argamassa de reparação.",
    4: "Sinais de humidade ou infiltração. Importa identificar a origem da água antes de pintar ou revestir novamente.",
    5: "Fissuração fina superficial, comum na retração da tinta ou do reboco. Pode ser tratada com preparação da base e pintura elástica.",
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

if "historico_testes" not in st.session_state:
    st.session_state.historico_testes = []

# Topo do site
st.markdown(
    """
    <div class="topo-site">
        <div>
            <div class="topo-titulo">HomeCheck</div>
            <div class="topo-desc">Identificação automática de anomalias em paredes e fachadas de edifícios</div>
        </div>
        <div class="topo-info">Projeto de Inteligência Computacional · ISEC</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Layout principal em duas colunas equilibradas
col_esq, col_dir = st.columns([1, 1.2], gap="large")

with col_esq:
    with st.container(border=True):
        st.markdown('<div class="subtitulo-sec">1. Escolher imagem</div>', unsafe_allow_html=True)

        metodo = st.radio(
            "Como pretende submeter a imagem?",
            ["Carregar ficheiro", "Usar câmara"],
            horizontal=True,
            label_visibility="collapsed",
        )

        imagem_original = None
        nome_img = "Foto_camara.jpg"

        if metodo == "Carregar ficheiro":
            ficheiro = st.file_uploader(
                "Selecione uma fotografia (JPG, PNG ou BMP)",
                type=["jpg", "jpeg", "png", "bmp"],
            )
            if ficheiro is not None:
                imagem_original = Image.open(ficheiro).convert("RGB")
                nome_img = ficheiro.name
        else:
            foto = st.camera_input("Tire uma fotografia à zona afetada")
            if foto is not None:
                imagem_original = Image.open(foto).convert("RGB")

    # Ajustes da imagem (só aparecem depois de carregar uma foto)
    if imagem_original is not None:
        with st.container(border=True):
            st.markdown('<div class="subtitulo-sec">2. Ajustar enquadramento (opcional)</div>', unsafe_allow_html=True)

            zoom = st.slider(
                "Zoom na zona do defeito",
                min_value=1.0,
                max_value=3.0,
                value=1.0,
                step=0.1,
                help="Aproxime a imagem se o defeito ocupar apenas uma pequena parte da parede.",
            )

            c1, c2 = st.columns(2)
            with c1:
                pos_x = st.slider("Mover na horizontal (%)", -50, 50, 0, 5, disabled=(zoom == 1.0))
            with c2:
                pos_y = st.slider("Mover na vertical (%)", -50, 50, 0, 5, disabled=(zoom == 1.0))

            with st.expander("Mais opções de imagem"):
                contraste = st.slider("Contraste", 0.6, 1.8, 1.0, 0.1)
                confianca_min = st.slider("Aviso de confiança mínima (%)", 30, 85, 50, 5)
    else:
        zoom, pos_x, pos_y, contraste, confianca_min = 1.0, 0, 0, 1.0, 50

with col_dir:
    if imagem_original is not None:
        larg, alt = imagem_original.size

        # Aplicar recorte do zoom
        if zoom > 1.0:
            nova_l = int(larg / zoom)
            nova_a = int(alt / zoom)
            max_dx = (larg - nova_l) // 2
            max_dy = (alt - nova_a) // 2

            cx = (larg // 2) + int((pos_x / 50.0) * max_dx)
            cy = (alt // 2) + int((pos_y / 50.0) * max_dy)

            esq = max(0, cx - nova_l // 2)
            topo = max(0, cy - nova_a // 2)
            dir_ = min(larg, esq + nova_l)
            fundo = min(alt, topo + nova_a)
            img_analise = imagem_original.crop((esq, topo, dir_, fundo))
        else:
            img_analise = imagem_original

        if contraste != 1.0:
            img_analise = ImageEnhance.Contrast(img_analise).enhance(contraste)

        # Classificação
        img_proc = preprocessar_imagem_rgb(np.array(img_analise))
        probs = modelo.predict(np.expand_dims(img_proc, axis=0), verbose=0)[0]

        idx_pred = int(np.argmax(probs))
        confianca = float(probs[idx_pred]) * 100.0
        nome_classe = NOMES_CLASSES[idx_pred]

        # Mostrar imagem
        with st.container(border=True):
            st.markdown('<div class="subtitulo-sec">Imagem em análise</div>', unsafe_allow_html=True)
            if zoom > 1.0 or contraste != 1.0:
                v1, v2 = st.columns(2)
                with v1:
                    st.image(imagem_original, caption="Original", use_container_width=True)
                with v2:
                    st.image(img_analise, caption=f"Zona ampliada ({zoom:.1f}x)", use_container_width=True)
            else:
                st.image(imagem_original, caption=f"{nome_img} ({larg}×{alt} px)", use_container_width=True)

        # Mostrar resultado
        with st.container(border=True):
            st.markdown('<div class="subtitulo-sec">Resultado da análise</div>', unsafe_allow_html=True)

            if confianca < confianca_min:
                st.markdown(
                    f"""
                    <div class="aviso-baixa-conf">
                        A confiança desta previsão ({confianca:.1f}%) está abaixo dos {confianca_min}% definidos.
                        Experimente aproximar o zoom sobre o defeito para melhorar o enquadramento.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div class="caixa-resultado">
                    <div class="res-detalhe">Anomalia identificada</div>
                    <div class="res-classe">{nome_classe} (C{idx_pred})</div>
                    <div class="res-detalhe">Confiança do modelo: <strong>{confianca:.1f}%</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Probabilidade por tipo de defeito:**")
            df_probs = pd.DataFrame(
                {
                    "Tipo de defeito": [f"{NOMES_CLASSES[i]} (C{i})" for i in range(len(probs))],
                    "Probabilidade (%)": [round(float(p) * 100, 1) for p in probs],
                }
            ).sort_values("Probabilidade (%)", ascending=False)

            st.dataframe(
                df_probs,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Probabilidade (%)": st.column_config.ProgressColumn(
                        "Probabilidade (%)",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    )
                },
            )

            st.markdown(
                f"""
                <div class="nota-recomendacao">
                    <strong>Nota prática:</strong> {RECOMENDACOES[idx_pred]}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Registar no histórico da sessão
        entrada = {
            "Hora": datetime.now().strftime("%H:%M"),
            "Imagem": nome_img,
            "Zoom": f"{zoom:.1f}x",
            "Resultado": f"{nome_classe} (C{idx_pred})",
            "Confiança": f"{confianca:.1f}%",
        }
        if not st.session_state.historico_testes or st.session_state.historico_testes[0] != entrada:
            st.session_state.historico_testes.insert(0, entrada)
            st.session_state.historico_testes = st.session_state.historico_testes[:8]

    else:
        with st.container(border=True):
            st.markdown(
                """
                <div style="padding: 4rem 1.5rem; text-align: center;">
                    <p style="font-size: 1.05rem; font-weight: 600; color: #334155; margin-bottom: 0.4rem;">
                        Ainda não foi submetida nenhuma imagem
                    </p>
                    <p style="font-size: 0.9rem; color: #64748B; margin: 0;">
                        Carregue uma fotografia à esquerda ou utilize a câmara para analisar a superfície.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# Histórico simples no fundo da página
if st.session_state.historico_testes:
    with st.container(border=True):
        st.markdown('<div class="subtitulo-sec">Imagens analisadas nesta sessão</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(st.session_state.historico_testes), use_container_width=True, hide_index=True)

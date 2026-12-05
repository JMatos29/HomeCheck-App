import json
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageEnhance

from config_utils import NOMES_CLASSES, preprocessar_imagem_rgb

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="HomeCheck · Peritagem Visual de Edifícios",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- CSS EXCLUSIVO (ESTILO EDITORIAL / ESTÚDIO TÉCNICO) ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
    }

    /* Fundo branco quente/papel técnico */
    .stApp {
        background-color: #FAF9F6 !important;
        color: #18181B !important;
    }

    /* Ocultar chrome padrão do Streamlit */
    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
    }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1380px !important;
    }

    /* Forçar contraste nítido em todos os textos nativos */
    label, p, span, div[data-testid="stMarkdownContainer"] p {
        color: #18181B !important;
    }

    /* Cabeçalho Editorial Minimalista */
    .masthead {
        border-bottom: 2px solid #18181B;
        padding-bottom: 1rem;
        margin-bottom: 1.75rem;
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .masthead-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #B45309 !important;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .masthead-title {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 2.1rem;
        font-weight: 700;
        color: #18181B !important;
        line-height: 1.1;
        margin: 0;
    }
    .masthead-right {
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #52525B !important;
    }

    /* Painéis estruturados com borda fina escura (estilo ficha técnica) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #D4D4D8 !important;
        border-radius: 4px !important;
        padding: 1.1rem 1.25rem !important;
        box-shadow: 3px 3px 0px #E4E4E7 !important;
        margin-bottom: 1rem !important;
    }

    .section-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #52525B !important;
        border-bottom: 1px solid #E4E4E7;
        padding-bottom: 0.45rem;
        margin-bottom: 0.9rem;
    }

    /* Dropzone personalizada */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #FAF9F6 !important;
        border: 1.5px dashed #A1A1AA !important;
        border-radius: 4px !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background-color: #18181B !important;
        color: #FFFFFF !important;
        border-radius: 3px !important;
        font-weight: 600 !important;
    }

    /* Ficha de Diagnóstico Principal */
    .verdict-panel {
        background-color: #18181B;
        color: #FFFFFF !important;
        padding: 1.35rem 1.5rem;
        border-radius: 4px;
        margin-bottom: 1.1rem;
    }
    .verdict-panel * {
        color: #FFFFFF !important;
    }
    .verdict-code {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #FBBF24 !important;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .verdict-name {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0.25rem 0 0.5rem 0;
        line-height: 1.2;
    }
    .verdict-stats {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: #D4D4D8 !important;
        border-top: 1px solid #3F3F46;
        padding-top: 0.6rem;
        margin-top: 0.6rem;
    }

    /* Barras de probabilidade customizadas em HTML/CSS */
    .prob-row {
        margin-bottom: 0.65rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.83rem;
        margin-bottom: 0.2rem;
    }
    .prob-label {
        font-weight: 600;
        color: #27272A !important;
    }
    .prob-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #52525B !important;
    }
    .prob-track {
        width: 100%;
        height: 8px;
        background-color: #F4F4F5;
        border-radius: 2px;
        overflow: hidden;
    }
    .prob-fill-top {
        height: 100%;
        background-color: #B45309;
    }
    .prob-fill-other {
        height: 100%;
        background-color: #71717A;
    }

    /* Parecer técnico */
    .prescription-box {
        background-color: #FEF3C7;
        border-left: 4px solid #B45309;
        padding: 0.9rem 1.1rem;
        border-radius: 2px;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #18181B !important;
        margin-top: 1rem;
    }
    .warning-box {
        background-color: #FEE2E2;
        border-left: 4px solid #DC2626;
        padding: 0.85rem 1rem;
        border-radius: 2px;
        font-size: 0.86rem;
        color: #7F1D1D !important;
        margin-bottom: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PARECERES_TECNICOS = {
    0: "Perda de aderência do revestimento ou reboco. Recomenda-se sondagem acústica da envolvente, picagem do material desagregado e refechamento com argamassa compatível.",
    1: "Oxidação de elementos metálicos ou armaduras expostas. Requer decapagem mecânica até ao suporte são, passivação com primário inibidor de corrosão e selagem.",
    2: "Fendilhação com abertura relevante na alvenaria ou reboco. Aconselha-se monitorização com fissurómetro e tratamento estrutural por agrafagem ou selagem elastomérica.",
    3: "Cavidade ou perfuração localizada na parede. Necessário saneamento das bordas soltas, preenchimento com argamassa de reparação e regularização superficial.",
    4: "Mancha de humidade associada a infiltração, ascensão capilar ou condensação. Identificar e corrigir a fonte de água antes de aplicar revestimento permeável ao vapor.",
    5: "Microfissuração superficial típica de retração hidráulica do reboco ou película de tinta. Preparação da base e aplicação de esquema de pintura elastomérica.",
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

if "registos_peritagem" not in st.session_state:
    st.session_state.registos_peritagem = []

# --- CABEÇALHO EDITORIAL ---
st.markdown(
    f"""
    <div class="masthead">
        <div>
            <div class="masthead-kicker">Caderno de Inspeção Predial · ISEC / IPC</div>
            <h1 class="masthead-title">HomeCheck Studio</h1>
        </div>
        <div class="masthead-right">
            Arquitetura: {meta.get('arquitetura_base', 'MobileNetV2')} · Otimizador: {meta.get('melhor_algoritmo', 'PSO_TL')}<br>
            Precisão Validada (Teste): 70.11% · AUC: 0.9221
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- WORKSPACE ASSIMÉTRICO: COLUNA ESQUERDA (CONTROLO) | COLUNA DIREITA (ANÁLISE) ---
col_controlo, col_palco = st.columns([1, 1.45], gap="large")

with col_controlo:
    # Bloco A: Entrada de Imagem
    with st.container(border=True):
        st.markdown('<div class="section-tag">A · Origem da Fotografia</div>', unsafe_allow_html=True)

        origem = st.segmented_control(
            "Fonte",
            ["Ficheiro Local", "Câmara Direta"],
            default="Ficheiro Local",
            label_visibility="collapsed",
        )

        imagem_original = None
        nome_ficheiro = "Captura_Direta.jpg"

        if origem == "Ficheiro Local":
            ficheiro = st.file_uploader(
                "Carregar fotografia (JPG, PNG, BMP)",
                type=["jpg", "jpeg", "png", "bmp"],
                label_visibility="collapsed",
            )
            if ficheiro is not None:
                imagem_original = Image.open(ficheiro).convert("RGB")
                nome_ficheiro = ficheiro.name
        else:
            cam = st.camera_input("Capturar superfície", label_visibility="collapsed")
            if cam is not None:
                imagem_original = Image.open(cam).convert("RGB")

    # Bloco B: Calibração Ótica e Enquadramento (Ativo quando há imagem)
    with st.container(border=True):
        st.markdown('<div class="section-tag">B · Ótica e Enquadramento (ROI)</div>', unsafe_allow_html=True)

        zoom = st.slider(
            "Ampliação (Zoom)",
            min_value=1.0,
            max_value=3.0,
            value=1.0,
            step=0.1,
            help="Aproxima a região com patologia para eliminar parede envolvente.",
        )

        c_pan1, c_pan2 = st.columns(2)
        with c_pan1:
            pan_x = st.slider("Eixo X (%)", -50, 50, 0, 5, disabled=(zoom == 1.0))
        with c_pan2:
            pan_y = st.slider("Eixo Y (%)", -50, 50, 0, 5, disabled=(zoom == 1.0))

        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            contraste = st.slider("Contraste", 0.6, 1.8, 1.0, 0.1)
        with c_opt2:
            limiar = st.slider("Limiar Alerta (%)", 30, 85, 50, 5)

    # Bloco C: Taxonomia de Referência
    with st.container(border=True):
        st.markdown('<div class="section-tag">C · Taxonomia de Patologias</div>', unsafe_allow_html=True)
        for k, v in NOMES_CLASSES.items():
            st.markdown(
                f"<div style='font-size:0.82rem; padding:2px 0; border-bottom:1px dashed #F4F4F5;'>"
                f"<span style='font-family:JetBrains Mono,monospace; font-weight:600; color:#B45309;'>C{k}</span> · {v}</div>",
                unsafe_allow_html=True,
            )

with col_palco:
    if imagem_original is not None:
        larg, alt = imagem_original.size

        # Processamento de Zoom + Pan
        if zoom > 1.0:
            n_larg = int(larg / zoom)
            n_alt = int(alt / zoom)
            max_dx = (larg - n_larg) // 2
            max_dy = (alt - n_alt) // 2

            cx = (larg // 2) + int((pan_x / 50.0) * max_dx)
            cy = (alt // 2) + int((pan_y / 50.0) * max_dy)

            left = max(0, cx - n_larg // 2)
            top = max(0, cy - n_alt // 2)
            right = min(larg, left + n_larg)
            bottom = min(alt, top + n_alt)
            img_recorte = imagem_original.crop((left, top, right, bottom))
        else:
            img_recorte = imagem_original

        if contraste != 1.0:
            img_recorte = ImageEnhance.Contrast(img_recorte).enhance(contraste)

        # Inferência
        img_np = np.array(img_recorte)
        img_proc = preprocessar_imagem_rgb(img_np)
        probs = modelo.predict(np.expand_dims(img_proc, axis=0), verbose=0)[0]

        idx_pred = int(np.argmax(probs))
        confianca = float(probs[idx_pred]) * 100.0
        classe_pred = NOMES_CLASSES[idx_pred]

        # 1. Visualização Lado a Lado (Original vs ROI Analisada)
        with st.container(border=True):
            st.markdown('<div class="section-tag">1 · Inspeção Visual Comparativa</div>', unsafe_allow_html=True)
            if zoom > 1.0 or contraste != 1.0:
                im1, im2 = st.columns(2)
                with im1:
                    st.image(imagem_original, caption=f"Original ({larg}×{alt} px)", use_container_width=True)
                with im2:
                    st.image(
                        img_recorte,
                        caption=f"Entrada da Rede (Zoom {zoom:.1f}× | Contraste {contraste:.1f})",
                        use_container_width=True,
                    )
            else:
                st.image(imagem_original, caption=f"Superfície Submetida ({larg}×{alt} px)", use_container_width=True)

        # 2. Ficha de Veredicto e Probabilidades Customizadas
        with st.container(border=True):
            st.markdown('<div class="section-tag">2 · Diagnóstico Automatizado</div>', unsafe_allow_html=True)

            if confianca < limiar:
                st.markdown(
                    f"""
                    <div class="warning-box">
                        <strong>Confiança abaixo do limiar definido ({confianca:.1f}% &lt; {limiar}%):</strong>
                        Recomenda-se aproximar o enquadramento (Zoom) sobre a patologia ou validar presencialmente.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div class="verdict-panel">
                    <div class="verdict-code">Classificação Principal · Código C{idx_pred}</div>
                    <div class="verdict-name">{classe_pred}</div>
                    <div class="verdict-stats">
                        Confiança: {confianca:.2f}% &nbsp;|&nbsp; Zoom: {zoom:.1f}× &nbsp;|&nbsp; Contraste: {contraste:.1f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Barras de probabilidade ordenadas em HTML/CSS puro
            ordem = np.argsort(probs)[::-1]
            html_bars = ""
            for rank, idx in enumerate(ordem):
                p_val = float(probs[idx]) * 100.0
                classe_css = "prob-fill-top" if rank == 0 else "prob-fill-other"
                html_bars += f"""
                <div class="prob-row">
                    <div class="prob-header">
                        <span class="prob-label">C{idx} · {NOMES_CLASSES[idx]}</span>
                        <span class="prob-val">{p_val:.2f}%</span>
                    </div>
                    <div class="prob-track">
                        <div class="{classe_css}" style="width: {min(p_val, 100.0):.1f}%;"></div>
                    </div>
                </div>
                """
            st.markdown(html_bars, unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="prescription-box">
                    <strong>Recomendação de Intervenção:</strong> {PARECERES_TECNICOS[idx_pred]}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Guardar no registo da sessão
        novo_reg = {
            "Hora": datetime.now().strftime("%H:%M:%S"),
            "Amostra": nome_ficheiro,
            "Zoom": f"{zoom:.1f}x",
            "Diagnóstico": f"C{idx_pred} - {classe_pred}",
            "Confiança (%)": round(confianca, 2),
        }
        if not st.session_state.registos_peritagem or (
            st.session_state.registos_peritagem[0]["Amostra"] != novo_reg["Amostra"]
            or st.session_state.registos_peritagem[0]["Zoom"] != novo_reg["Zoom"]
            or st.session_state.registos_peritagem[0]["Diagnóstico"] != novo_reg["Diagnóstico"]
        ):
            st.session_state.registos_peritagem.insert(0, novo_reg)

        # 3. Caderno de Registos e Exportação CSV
        with st.container(border=True):
            c_h1, c_h2 = st.columns([2, 1])
            with c_h1:
                st.markdown('<div class="section-tag">3 · Registo de Ensaios da Sessão</div>', unsafe_allow_html=True)
            df_hist = pd.DataFrame(st.session_state.registos_peritagem)
            with c_h2:
                st.download_button(
                    "Exportar Relatório (.CSV)",
                    data=df_hist.to_csv(index=False).encode("utf-8"),
                    file_name="relatorio_inspecao_homecheck.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            st.dataframe(df_hist, use_container_width=True, hide_index=True)

    else:
        with st.container(border=True):
            st.markdown(
                """
                <div style="padding: 5.5rem 2rem; text-align: center;">
                    <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: #B45309; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem;">
                        Aguardar Amostra
                    </div>
                    <div style="font-family: 'Fraunces', Georgia, serif; font-size: 1.5rem; font-weight: 600; color: #18181B; margin-bottom: 0.5rem;">
                        Bancada de Peritagem Pronta
                    </div>
                    <p style="font-size: 0.9rem; color: #52525B; max-width: 440px; margin: 0 auto;">
                        Submeta uma fotografia de fachada, parede ou elemento estrutural no painel à esquerda para obter a classificação e distribuição de probabilidades.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

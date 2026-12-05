"""
Web App – Deteção de patologias em edifícios (Projeto IC · Fase III)

Classificador de imagens baseado em transfer learning (MobileNetV2 / ImageNet).
O pré-processamento é o MESMO usado no treino (config_utils.preprocessar_imagem_rgb).
"""
import hashlib
import json
import os
from datetime import datetime
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import config_utils as cu

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "modelo_edificios_final.keras")
ARTEFACTOS_PATH = os.path.join(BASE_DIR, "artefactos_modelo.json")
CONF_MATRIX_IMG = os.path.join(BASE_DIR, "matriz_confusao.png")  # opcional

# Abaixo deste valor a app avisa que a previsão é pouco fiável.
LIMIAR_CONFIANCA = 0.50

# Informação de apoio por classe (indicativa, não substitui inspeção técnica).
INFO_CLASSES = {
    0: ("Elevada",
        "Perda de revestimento ou betão com risco de queda de fragmentos.",
        "Isolar a zona, remover material solto e avaliar a causa (infiltração, corrosão de armaduras)."),
    1: ("Média a elevada",
        "Oxidação em elementos metálicos ou armaduras expostas.",
        "Tratar e proteger a superfície; verificar se há perda de secção do metal."),
    2: ("Elevada",
        "Fendas de abertura significativa, possivelmente de origem estrutural.",
        "Pedir inspeção técnica e monitorizar a evolução da abertura (fissurómetro)."),
    3: ("Média",
        "Cavidades ou falhas de material na superfície da parede.",
        "Reparar com argamassa adequada e confirmar que não há infiltração associada."),
    4: ("Média",
        "Manchas e degradação associadas a água (infiltração, capilaridade, condensação).",
        "Identificar e eliminar a fonte de água antes de reparar o revestimento."),
    5: ("Baixa a média",
        "Fissuras finas, normalmente superficiais ou de retração.",
        "Acompanhar ao longo do tempo e selar se houver progressão."),
}

st.set_page_config(
    page_title="Inspeção de Edifícios · Classificador",
    page_icon="🏗️",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Estilo
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@500;700;800&family=Public+Sans:wght@400;500;600&display=swap');

html, body, [class*="st-"], .stMarkdown { font-family: 'Public Sans', sans-serif; }
h1, h2, h3, .titulo { font-family: 'Archivo', sans-serif !important; letter-spacing: -0.01em; }

.block-container { padding-top: 2.2rem; max-width: 1180px; }

.cabecalho { border-left: 6px solid #1F4E79; padding: .2rem 0 .2rem 1rem; margin-bottom: 1.2rem; }
.cabecalho h1 { font-size: 2.1rem; font-weight: 800; margin: 0; color: #14212B; }
.cabecalho p { margin: .25rem 0 0 0; color: #4B5B66; font-size: 1rem; max-width: 62ch; }

.resultado { background: #FFFFFF; border: 1px solid #D5DCE0; border-radius: 6px; padding: 1.1rem 1.3rem; }
.resultado .classe { font-family: 'Archivo', sans-serif; font-weight: 800; font-size: 1.6rem; color: #14212B; line-height: 1.15; }
.resultado .conf { color: #4B5B66; margin-top: .2rem; font-size: .95rem; }
.selo { display: inline-block; font-size: .78rem; font-weight: 600; padding: .15rem .55rem; border-radius: 3px; margin-left: .5rem; vertical-align: middle; }
.selo.ok { background: #DCEBDD; color: #1E5B2A; }
.selo.baixa { background: #FBE9B7; color: #6B4A00; }

.barra { margin: .5rem 0; }
.barra .linha { display: flex; justify-content: space-between; font-size: .88rem; margin-bottom: .15rem; color: #26343E; }
.barra .linha.topo { font-weight: 600; color: #14212B; }
.barra .trilho { background: #E4E9EC; height: 9px; border-radius: 2px; overflow: hidden; }
.barra .preenche { background: #9FB3C1; height: 100%; }
.barra .preenche.topo { background: #1F4E79; }

.nota { background: #EEF2F4; border-radius: 4px; padding: .7rem .9rem; font-size: .9rem; color: #26343E; margin-top: .9rem; }
.nota b { color: #14212B; }

.metrica { background: #FFFFFF; border: 1px solid #D5DCE0; border-radius: 6px; padding: .8rem 1rem; }
.metrica .valor { font-family: 'Archivo', sans-serif; font-weight: 800; font-size: 1.7rem; color: #1F4E79; }
.metrica .nome { color: #4B5B66; font-size: .85rem; }

button[kind="primary"] { font-weight: 600; }
:focus-visible { outline: 3px solid #E0A100 !important; outline-offset: 2px; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Modelo e artefactos
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="A carregar o modelo…")
def carregar_modelo():
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_data
def carregar_artefactos():
    with open(ARTEFACTOS_PATH, encoding="utf-8") as f:
        art = json.load(f)
    nomes = {int(k): v for k, v in art.get("nomes_classes", {}).items()} or cu.NOMES_CLASSES
    return art, nomes


def prever(modelo, imagem_pil):
    """Devolve o vetor de probabilidades (n_classes,) para uma imagem PIL."""
    imagem_pil = ImageOps.exif_transpose(imagem_pil).convert("RGB")
    x = cu.preprocessar_imagem_rgb(np.array(imagem_pil))  # resize + MobileNetV2 [-1, 1]
    probs = modelo.predict(x[None, ...], verbose=0)[0]
    return np.asarray(probs, dtype="float64")


# ----------------------------------------------------------------------------
# Componentes visuais
# ----------------------------------------------------------------------------
def barras_probabilidades(probs, nomes):
    ordem = np.argsort(probs)[::-1]
    html = []
    for pos, i in enumerate(ordem):
        topo = " topo" if pos == 0 else ""
        pct = probs[i] * 100
        html.append(
            f'<div class="barra"><div class="linha{topo}"><span>{escape(nomes[int(i)])}</span>'
            f"<span>{pct:.1f}%</span></div>"
            f'<div class="trilho"><div class="preenche{topo}" style="width:{pct:.1f}%"></div></div></div>'
        )
    return "".join(html)


def mostrar_resultado(imagem, probs, nomes, titulo=None):
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    fiavel = conf >= LIMIAR_CONFIANCA
    gravidade, descricao, acao = INFO_CLASSES.get(idx, ("—", "", ""))

    col_img, col_res = st.columns([1, 1.25], gap="large")
    with col_img:
        if titulo:
            st.caption(titulo)
        st.image(imagem, use_container_width=True)
    with col_res:
        selo = (
            '<span class="selo ok">Confiança adequada</span>'
            if fiavel
            else '<span class="selo baixa">Confiança baixa</span>'
        )
        st.markdown(
            f'<div class="resultado"><div class="classe">{escape(nomes[idx])}{selo}</div>'
            f'<div class="conf">Confiança do modelo: {conf*100:.1f}%</div>'
            f"{barras_probabilidades(probs, nomes)}</div>",
            unsafe_allow_html=True,
        )
        if not fiavel:
            st.warning(
                "O modelo está pouco seguro desta previsão. Experimente uma foto mais próxima, "
                "com boa iluminação e a patologia em destaque."
            )
        if descricao:
            st.markdown(
                f'<div class="nota"><b>O que é:</b> {descricao}<br>'
                f"<b>Gravidade típica:</b> {gravidade}<br>"
                f"<b>Procedimento habitual:</b> {acao}</div>",
                unsafe_allow_html=True,
            )
    return idx, conf


def registar_historico(img_id, nome, imagem, probs, nomes):
    ids = st.session_state.setdefault("ids_vistos", set())
    if img_id in ids:
        return
    ids.add(img_id)
    idx = int(np.argmax(probs))
    miniatura = imagem.copy()
    miniatura.thumbnail((160, 160))
    st.session_state.setdefault("historico", []).insert(
        0,
        {
            "hora": datetime.now().strftime("%H:%M:%S"),
            "nome": nome,
            "classe": nomes[idx],
            "confianca": float(probs[idx]),
            "miniatura": miniatura,
        },
    )


# ----------------------------------------------------------------------------
# Arranque
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="cabecalho">
  <h1>Inspeção visual de edifícios</h1>
  <p>Carregue uma fotografia ou use a câmara para identificar a patologia presente na
  superfície: fissuras, humidade, ferrugem, buracos ou desprendimento de material.</p>
</div>
""",
    unsafe_allow_html=True,
)

try:
    artefactos, NOMES = carregar_artefactos()
    modelo = carregar_modelo()
except Exception as e:  # ficheiro em falta, versão de Keras incompatível, etc.
    st.error(
        "Não foi possível carregar o modelo. Confirme que `modelo_edificios_final.keras` e "
        "`artefactos_modelo.json` estão na raiz do repositório e que a versão do "
        "TensorFlow/Keras no `requirements.txt` é compatível com a usada no treino."
    )
    st.exception(e)
    st.stop()

tab_classificar, tab_historico, tab_modelo = st.tabs(["Classificar", "Histórico", "Sobre o modelo"])

# ----------------------------------------------------------------------------
# Separador: Classificar
# ----------------------------------------------------------------------------
with tab_classificar:
    fonte = st.radio(
        "Origem da imagem",
        ["Carregar ficheiros", "Usar câmara"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if fonte == "Carregar ficheiros":
        ficheiros = st.file_uploader(
            "Arraste uma ou mais imagens (JPG, PNG ou BMP)",
            type=["jpg", "jpeg", "png", "bmp"],
            accept_multiple_files=True,
        )
        if not ficheiros:
            st.info("Ainda sem imagens. Carregue uma ou várias fotografias para ver a classificação.")
        for f in ficheiros or []:
            st.divider()
            try:
                imagem = Image.open(f)
                imagem = ImageOps.exif_transpose(imagem).convert("RGB")
            except Exception:
                st.error(f"Não foi possível abrir «{f.name}». Verifique se é uma imagem válida.")
                continue
            probs = prever(modelo, imagem)
            mostrar_resultado(imagem, probs, NOMES, titulo=f.name)
            registar_historico(f"up-{f.file_id}", f.name, imagem, probs, NOMES)
    else:
        foto = st.camera_input("Aponte a câmara à superfície e tire a fotografia")
        if foto is None:
            st.info("Autorize o acesso à câmara no navegador e tire uma fotografia. "
                    "Pode repetir quantas vezes quiser.")
        else:
            st.divider()
            imagem = Image.open(foto).convert("RGB")
            probs = prever(modelo, imagem)
            mostrar_resultado(imagem, probs, NOMES)
            h = hashlib.md5(foto.getvalue()).hexdigest()
            registar_historico(f"cam-{h}", "Fotografia da câmara", imagem, probs, NOMES)

# ----------------------------------------------------------------------------
# Separador: Histórico
# ----------------------------------------------------------------------------
with tab_historico:
    hist = st.session_state.get("historico", [])
    if not hist:
        st.info("As imagens classificadas nesta sessão aparecem aqui.")
    else:
        topo_a, topo_b = st.columns([4, 1])
        topo_a.markdown(f"**{len(hist)}** imagem(ns) classificada(s) nesta sessão.")
        if topo_b.button("Limpar histórico", use_container_width=True):
            st.session_state["historico"] = []
            st.session_state["ids_vistos"] = set()
            st.rerun()

        for item in hist:
            c1, c2 = st.columns([1, 4], vertical_alignment="center")
            c1.image(item["miniatura"])
            c2.markdown(
                f"**{item['classe']}** · {item['confianca']*100:.1f}%  \n"
                f"{item['nome']} · {item['hora']}"
            )

        df = pd.DataFrame(
            [{k: v for k, v in h.items() if k != "miniatura"} for h in hist]
        ).rename(columns={"hora": "Hora", "nome": "Ficheiro", "classe": "Classe prevista",
                          "confianca": "Confiança"})
        st.download_button(
            "Descarregar resultados (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name="resultados_classificacao.csv",
            mime="text/csv",
        )

# ----------------------------------------------------------------------------
# Separador: Sobre o modelo
# ----------------------------------------------------------------------------
with tab_modelo:
    m = artefactos.get("metricas_teste", {})
    hp = artefactos.get("hiperparametros", {})

    st.subheader("Desempenho no conjunto de teste independente")
    cols = st.columns(5)
    for col, (rot, chave) in zip(
        cols,
        [("Accuracy", "accuracy"), ("Precision (macro)", "precision_macro"),
         ("Recall (macro)", "recall_macro"), ("F1-score (macro)", "f1_macro"),
         ("AUC OvR (macro)", "auc_ovr_macro")],
    ):
        if chave in m:
            col.markdown(
                f'<div class="metrica"><div class="valor">{m[chave]*100:.1f}%</div>'
                f'<div class="nome">{rot}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")
    esq, dir_ = st.columns(2, gap="large")
    with esq:
        st.subheader("Arquitetura")
        tamanho = artefactos.get("img_size", list(cu.IMG_SIZE))
        st.markdown(
            f"- **Base pré-treinada:** {artefactos.get('arquitetura_base', 'MobileNetV2')}\n"
            f"- **Resolução de entrada:** {tamanho[0]}×{tamanho[1]} px\n"
            f"- **Topo:** GlobalAveragePooling → Dropout({hp.get('dropout')}) → "
            f"Dense({hp.get('dense')}) → Dropout → Dense({len(NOMES)}, softmax)\n"
            f"- **Método selecionado:** {artefactos.get('melhor_algoritmo', '—')}"
        )
        st.subheader("Híper-parâmetros")
        st.markdown(
            f"- Learning rate: `{hp.get('lr')}`\n"
            f"- Unidades densas: `{hp.get('dense')}`\n"
            f"- Dropout: `{hp.get('dropout')}`\n"
            f"- Batch size: `{hp.get('batch')}`"
        )
    with dir_:
        st.subheader("Classes reconhecidas")
        st.dataframe(
            pd.DataFrame(
                {"Classe": [f"C{i}" for i in sorted(NOMES)],
                 "Patologia": [NOMES[i] for i in sorted(NOMES)]}
            ),
            hide_index=True,
            use_container_width=True,
        )

    if os.path.exists(CONF_MATRIX_IMG):
        st.subheader("Matriz de confusão")
        st.image(CONF_MATRIX_IMG, use_container_width=True)

    st.caption(
        "Limitações: o modelo foi treinado com um dataset público e fotografias próprias, "
        "e acerta cerca de dois terços das previsões no teste. Fissuras largas e finas, e "
        "humidade e ferrugem em situações reais, podem confundir-se. O resultado é um apoio "
        "à triagem e não substitui a inspeção por um técnico qualificado."
    )

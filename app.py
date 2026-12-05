import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from config_utils import NOMES_CLASSES, preprocessar_imagem_rgb

st.set_page_config(
    page_title="Classificador de Defeitos em Edifícios - IC",
    page_icon="🏢",
    layout="centered",
)

st.title("🏢 Deteção de Defeitos em Superfícies de Edifícios")
st.markdown(
    "Aplicação desenvolvida no âmbito da **Fase III de Inteligência Computacional (ISEC/IPC)** "
    "utilizando **Transfer Learning (MobileNetV2)**."
)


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

with st.sidebar:
    st.header("ℹ️ Sobre o Modelo")
    st.write("**Arquitetura Base:** MobileNetV2 (ImageNet)")
    if meta:
        st.write(f"**Otimizador de Topo:** {meta.get('melhor_algoritmo', 'N/A')}")
        st.write(f"**Resolução de Entrada:** {meta.get('img_size', [128, 128])}")
    st.markdown("---")
    st.subheader("Classes Suportadas:")
    for k, v in NOMES_CLASSES.items():
        st.write(f"**C{k}:** {v}")

# Requisito 2.5 (i): Carregar imagem por ficheiro OU via câmara
fonte = st.radio(
    "Escolha a origem da imagem:",
    ["📁 Carregar ficheiro de imagem", "📷 Capturar via câmara"],
    horizontal=True,
)

imagem_submetida = None
if fonte == "📁 Carregar ficheiro de imagem":
    ficheiro = st.file_uploader(
        "Selecione uma fotografia (JPG, PNG, BMP)", type=["jpg", "jpeg", "png", "bmp"]
    )
    if ficheiro is not None:
        imagem_submetida = Image.open(ficheiro).convert("RGB")
else:
    foto_camara = st.camera_input("Tire uma fotografia à superfície")
    if foto_camara is not None:
        imagem_submetida = Image.open(foto_camara).convert("RGB")

# Requisito 2.5 (ii, iii, iv, v): Exibir, classificar, mostrar probabilidades e permitir testes sucessivos
if imagem_submetida is not None:
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("Imagem Submetida")
        st.image(imagem_submetida, use_container_width=True)

    # Pré-processamento e inferência
    img_np = np.array(imagem_submetida)
    img_proc = preprocessar_imagem_rgb(img_np)
    batch_input = np.expand_dims(img_proc, axis=0)

    probs = modelo.predict(batch_input, verbose=0)[0]
    idx_pred = int(np.argmax(probs))
    confianca = float(probs[idx_pred]) * 100.0
    classe_pred = NOMES_CLASSES[idx_pred]

    with col2:
        st.subheader("Resultado da Classificação")
        st.success(f"**Classe Prevista:** C{idx_pred} — {classe_pred}")
        st.metric(label="Nível de Confiança", value=f"{confianca:.2f}%")

        df_probs = pd.DataFrame(
            {
                "Classe": [f"C{i} - {NOMES_CLASSES[i]}" for i in range(len(probs))],
                "Probabilidade (%)": [round(float(p) * 100, 2) for p in probs],
            }
        ).sort_values("Probabilidade (%)", ascending=False)

        st.bar_chart(df_probs.set_index("Classe"))

    with st.expander("Ver tabela detalhada de probabilidades"):
        st.dataframe(df_probs, use_container_width=True, hide_index=True)
else:
    st.info("Submeta uma imagem acima para iniciar a classificação em tempo real.")
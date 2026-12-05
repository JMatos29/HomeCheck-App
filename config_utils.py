import os
import re
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold

URL_DATASET = "https://huggingface.co/datasets/xueaidezhouzhou/buildingsurfacedefectdetection/resolve/main/dataset.7z"

# --- CONFIGURAÇÕES PARTILHADAS (TREINO E WEB APP) ---
IMG_SIZE = (128, 128)
SEED = 42
DATA_ROOT = "dataset_edificios"
USAR_FOTOS_PROPRIAS = True
FOTOS_DIR = next(
    (d for d in (f"{DATA_ROOT}/fotos_proprias", "fotos_proprias") if os.path.isdir(d)),
    f"{DATA_ROOT}/fotos_proprias",
)
TEST_FRAC = 0.20
EXT_IMG = (".jpg", ".jpeg", ".png", ".bmp")

NOMES_CLASSES = {
    0: "Desprendimento de material",
    1: "Ferrugem",
    2: "Fissuras largas",
    3: "Buracos na parede",
    4: "Humidade",
    5: "Fissuras finas",
}
NUM_CLASSES = len(NOMES_CLASSES)


def rotulo(i, curto=False):
    n = NOMES_CLASSES.get(int(i))
    if not n:
        return f"C{int(i)}"
    return f"C{int(i)}" if curto else f"C{int(i)} - {n}"


def preprocessar_imagem_rgb(img_rgb):
    """
    Recebe uma imagem numpy em formato RGB (qualquer resolução),
    redimensiona para IMG_SIZE e aplica o pré-processamento oficial da MobileNetV2 [-1, 1].
    Usada tanto no treino como na Web App para garantir consistência absoluta.
    """
    img_resized = cv2.resize(img_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img_float = img_resized.astype("float32")
    return tf.keras.applications.mobilenet_v2.preprocess_input(img_float)


def _listar_fotos(root):
    out = []
    if not os.path.isdir(root):
        return out
    for dp, _, fns in os.walk(root):
        rel = os.path.relpath(dp, root)
        pasta = None if rel == "." else rel.split(os.sep)[0]
        for f in sorted(fns):
            if f.lower().endswith(EXT_IMG):
                out.append((os.path.join(dp, f), pasta))
    return out


def idx_da_pasta(nome):
    n = nome.strip()
    m = re.fullmatch(r"[Cc]?(\d+)", n)
    if m:
        return int(m.group(1))
    por_nome = {v.casefold(): k for k, v in NOMES_CLASSES.items()}
    if n.casefold() in por_nome:
        return por_nome[n.casefold()]
    raise ValueError(f"Classe inválida: {nome}")


def carregar_fotos_proprias():
    lista = [(c, p) for c, p in _listar_fotos(FOTOS_DIR) if p is not None]
    if not lista:
        return np.empty((0, *IMG_SIZE, 3), dtype="float32"), np.array([], dtype=int), np.array([])
    mapa = {p: idx_da_pasta(p) for _, p in lista}
    X, y, g = [], [], []
    for caminho, p in lista:
        img = cv2.imdecode(np.fromfile(caminho, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        X.append(preprocessar_imagem_rgb(img_rgb))
        y.append(mapa[p])
        g.append(os.path.basename(caminho).split("_")[0])
    return np.array(X, dtype="float32"), np.array(y, dtype=int), np.array(g)


def dividir_fotos_por_local(y, g):
    n_loc = len(set(g))
    if n_loc < 5:
        return np.arange(len(y)), np.array([], dtype=int)
    k = min(max(2, int(round(1 / TEST_FRAC))), n_loc)
    sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    tr, te = next(sg.split(np.zeros(len(y)), y, g))
    return tr, te


def carregar_dados_hf(subset):
    caminho_imagens = f"{DATA_ROOT}/images/{subset}"
    caminho_labels = f"{DATA_ROOT}/labels/{subset}"
    X, y = [], []
    for ficheiro_img in sorted(os.listdir(caminho_imagens)):
        if not ficheiro_img.lower().endswith((".jpg", ".png")):
            continue
        txt_path = os.path.join(caminho_labels, ficheiro_img.rsplit(".", 1)[0] + ".txt")
        if not (os.path.exists(txt_path) and os.path.getsize(txt_path) > 0):
            continue
        img = cv2.imread(os.path.join(caminho_imagens, ficheiro_img))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with open(txt_path) as f:
            class_id = int(f.readline().split()[0])
        X.append(preprocessar_imagem_rgb(img_rgb))
        y.append(class_id)
    return np.array(X, dtype="float32"), np.array(y, dtype=int)




def garantir_dataset():
    if os.path.isdir(f"{DATA_ROOT}/images/train"):
        return
    import urllib.request
    import py7zr

    print("A extrair dataset.7z para dataset_edificios/...")
    if not os.path.exists("dataset.7z"):
        print("A descarregar dataset.7z...")
        urllib.request.urlretrieve(URL_DATASET, "dataset.7z")
    with py7zr.SevenZipFile("dataset.7z", mode="r") as z:
        z.extractall(DATA_ROOT)

def obter_dataset_completo():
    garantir_dataset()
    X_train_full, y_train_full = carregar_dados_hf("train")
    X_test, y_test = carregar_dados_hf("test")
    if USAR_FOTOS_PROPRIAS:
        Xo, yo, go = carregar_fotos_proprias()
        if len(yo) > 0:
            tr, te = dividir_fotos_por_local(yo, go)
            X_train_full = np.concatenate([X_train_full, Xo[tr]])
            y_train_full = np.concatenate([y_train_full, yo[tr]])
            if len(te) > 0:
                X_test = np.concatenate([X_test, Xo[te]])
                y_test = np.concatenate([y_test, yo[te]])
    return X_train_full, y_train_full, X_test, y_test
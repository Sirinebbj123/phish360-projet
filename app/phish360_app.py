"""Phish360 - interface de démonstration (Streamlit).

Lit les résultats produits par les tâches 5 à 12 (dossier results/, data/, models/) et propose :
  - une vue d'ensemble (chiffres clés, architecture, verdicts RQ1 / RQ2 / RQ3) ;
  - un analyseur de pages : capture, URL, texte, avis de chaque modalité, décision de la fusion,
    et en direct Grad-CAM (ResNet18) et mots importants (DistilBERT) si le GPU / les modèles sont là ;
  - la comparaison de tous les modèles (IC 95 %, tests appariés) ;
  - la robustesse dans le temps (RQ2) ;
  - la fusion et l'ablation des modalités ;
  - l'explicabilité (SHAP, erreurs) et le passage à l'échelle Spark (RQ3).

Lancement (depuis la racine du projet, .venv activé) :
    streamlit run app/phish360_app.py
"""
import glob
import io
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = os.environ.get("PHISH360_ROOT", os.getcwd())
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
os.chdir(ROOT)
import deep_common as dc  # noqa: E402

st.set_page_config(page_title="Phish360", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------- constantes
MODELS = {  # modele -> (nom lisible, famille, modalité)
    "url_tfidf": ("URL TF-IDF + LR", "Baseline Spark MLlib", "URL"),
    "html_tfidf": ("HTML TF-IDF + LR", "Baseline Spark MLlib", "Texte"),
    "tech_gbt": ("Techniques GBT", "Baseline Spark MLlib", "Technique"),
    "concat": ("Concaténation + LR", "Baseline Spark MLlib", "Fusion"),
    "url_charcnn": ("URL CharCNN", "Deep learning", "URL"),
    "html_distilbert": ("Texte DistilBERT", "Deep learning", "Texte"),
    "html_distilbert_gele": ("Texte DistilBERT figé", "Deep learning", "Texte"),
    "img_resnet18": ("Image ResNet18", "Deep learning", "Image"),
    "img_resnet18_gele": ("Image ResNet18 figé", "Deep learning", "Image"),
    "tech_xgb": ("Techniques XGBoost", "Classique", "Technique"),
    "fusion_stacking": ("Fusion stacking", "Fusion multimodale", "Fusion"),
    "fusion_concat": ("Fusion concat (MLP)", "Fusion multimodale", "Fusion"),
    "fusion_gated": ("Fusion gated (MLP)", "Fusion multimodale", "Fusion"),
}
FAMILY_COLORS = {"Fusion multimodale": "#8b7cf6", "Deep learning": "#2a78d6",
                 "Baseline Spark MLlib": "#1baf7a", "Classique": "#eda100"}
MOD = {  # modalité -> (titre, modèle, couleur, icône)
    "url": ("URL", "url_charcnn", "#2a78d6", "🔗"),
    "html": ("Texte HTML", "html_distilbert", "#eb6834", "📝"),
    "img": ("Capture d'écran", "img_resnet18", "#1baf7a", "🖼️"),
    "tech": ("Signaux techniques", "tech_xgb", "#eda100", "⚙️"),
}
PROTO = {"rq1": "RQ1 · aléatoire", "rq2": "RQ2 · ancien → récent", "rq2ctrl": "Contrôle RQ2"}
PROTO_LONG = {"rq1": "RQ1 : pages tirées au hasard (train / test)",
              "rq2": "RQ2 : appris sur les pages anciennes, testé sur les récentes",
              "rq2ctrl": "Contrôle RQ2 : mêmes pages que RQ2, tirage aléatoire, même taille"}
METRICS = {"f1": "F1", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision": "Précision", "recall": "Rappel"}
RED, GREEN, INK, MUTED = "#f0546b", "#22c58b", "#e8ecf6", "#8a93ab"

# ---------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #1b2550 0%, transparent 60%),
                     radial-gradient(900px 500px at 110% 0%, #2a1b50 0%, transparent 55%), #0a0e1a; }
[data-testid="stSidebar"] { background: #0d1224; border-right: 1px solid #1d2540; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1350px; }
h1, h2, h3 { letter-spacing: -0.02em; }
.hero { padding: 28px 32px; border-radius: 22px; border: 1px solid #263055;
        background: linear-gradient(135deg, rgba(42,120,214,.18), rgba(139,124,246,.14) 55%, rgba(240,84,107,.10)); }
.hero h1 { font-size: 3.1rem; font-weight: 800; margin: 0;
           background: linear-gradient(90deg, #7fb2ff, #b9a8ff 50%, #ff8fa3); -webkit-background-clip: text; color: transparent; }
.hero p { color: #b8c0d8; font-size: 1.08rem; margin: 6px 0 0 0; max-width: 900px; }
.pill { display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: .78rem; font-weight: 600;
        border: 1px solid #33406b; color: #b8c6ff; background: rgba(127,140,255,.08); margin-right: 6px; }
.card { background: rgba(19,26,48,.78); border: 1px solid #222b4a; border-radius: 18px; padding: 18px 20px; height: 100%; }
.kpi-label { color: #8a93ab; font-size: .80rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }
.kpi-value { font-size: 2.15rem; font-weight: 800; color: #f2f5fc; line-height: 1.15; margin-top: 4px; }
.kpi-sub { color: #8a93ab; font-size: .86rem; margin-top: 2px; }
.up { color: #22c58b; font-weight: 700; } .down { color: #f0546b; font-weight: 700; }
.verdict { border-radius: 20px; padding: 20px 26px; display: flex; align-items: center; justify-content: space-between; gap: 18px; }
.verdict.ph { background: linear-gradient(120deg, rgba(240,84,107,.25), rgba(240,84,107,.06)); border: 1px solid rgba(240,84,107,.55); }
.verdict.ok { background: linear-gradient(120deg, rgba(34,197,139,.22), rgba(34,197,139,.05)); border: 1px solid rgba(34,197,139,.5); }
.verdict .big { font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em; }
.verdict .small { color: #c3cbe0; font-size: .95rem; }
.mono { font-family: 'JetBrains Mono', monospace; font-size: .88rem; color: #cfd7ee; word-break: break-all;
        background: #0c1122; border: 1px solid #222b4a; border-radius: 12px; padding: 10px 12px; }
.modcard { background: rgba(19,26,48,.85); border: 1px solid #222b4a; border-radius: 16px; padding: 14px 16px; }
.modtitle { font-weight: 700; color: #e8ecf6; font-size: .98rem; }
.modmodel { color: #8a93ab; font-size: .78rem; }
.bar { height: 10px; border-radius: 99px; background: #1d2540; overflow: hidden; margin: 10px 0 6px 0; }
.bar > div { height: 100%; border-radius: 99px; }
.flow { display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 12px; }
.step { text-align: center; padding: 14px 10px; border-radius: 14px; border: 1px solid #263055; background: rgba(13,18,36,.8); }
.step b { display: block; color: #e8ecf6; } .step span { color: #8a93ab; font-size: .82rem; }
.arrow { text-align: center; color: #5b6890; font-size: 1.4rem; margin: 4px 0; }
.fusionbox { text-align: center; padding: 14px; border-radius: 16px; border: 1px solid #5b4fd6;
             background: linear-gradient(90deg, rgba(139,124,246,.22), rgba(42,120,214,.18)); }
.tok { padding: 1px 2px; border-radius: 4px; }
.note { color: #8a93ab; font-size: .85rem; }
div[data-testid="stMetric"] { background: rgba(19,26,48,.78); border: 1px solid #222b4a; border-radius: 16px; padding: 12px 16px; }
@media (max-width: 900px) { .flow { grid-template-columns: 1fr 1fr; } .hero h1 { font-size: 2.2rem; } }
</style>
""", unsafe_allow_html=True)

PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color=INK, size=13), margin=dict(l=10, r=20, t=40, b=10),
            hoverlabel=dict(font_family="Inter"))


def fig_style(fig, h=420, **kw):
    fig.update_layout(height=h, **PLOT, **kw)
    fig.update_xaxes(gridcolor="#1d2540", zerolinecolor="#2a3456")
    fig.update_yaxes(gridcolor="#1d2540", zerolinecolor="#2a3456")
    return fig


def name(m):
    return MODELS.get(m, (m, "", ""))[0]


def exists(p):
    return os.path.exists(os.path.join(ROOT, p))


# ---------------------------------------------------------------- données (mises en cache)
@st.cache_data(show_spinner=False)
def index():
    df = dc.load_index()
    df["marque"] = df.sample_id.str.partition("_")[2].replace({"legitimate": "—", "phish": "inconnue"})
    return df


@st.cache_data(show_spinner=False)
def preds():
    files = sorted(glob.glob("results/preds_*.parquet"))
    if not files:
        return pd.DataFrame(columns=["sample_id", "protocole", "modele", "y", "p_phishing"])
    p = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    p["y"] = p.y.astype(int)
    return p.drop_duplicates(["protocole", "modele", "sample_id"], keep="last")


@st.cache_data(show_spinner=False)
def comparison():
    if exists("results/final_comparaison.csv"):
        r = pd.read_csv("results/final_comparaison.csv")
    else:                                                    # repli : calcul direct depuis les prédictions
        rows = []
        for (proto, m), g in preds().groupby(["protocole", "modele"]):
            rows.append({"protocole": proto, "modele": m, **dc.metrics(g.y.to_numpy(), g.p_phishing.to_numpy())})
        r = pd.DataFrame(rows)
    r = r[r.modele.isin(MODELS)].copy()
    r["nom"] = r.modele.map(lambda m: MODELS[m][0])
    r["famille"] = r.modele.map(lambda m: MODELS[m][1])
    r["modalite"] = r.modele.map(lambda m: MODELS[m][2])
    return r


@st.cache_data(show_spinner=False)
def csv(path):
    return pd.read_csv(path) if exists(path) else pd.DataFrame()


@st.cache_data(show_spinner=False)
def page_info():
    url = pd.read_parquet(f"{dc.FEAT}/url_feat", columns=["sample_id", "url"]).drop_duplicates("sample_id")
    html = pd.read_parquet(f"{dc.FEAT}/html_text", columns=["sample_id", "title", "text"]).drop_duplicates("sample_id")
    return url.merge(html, on="sample_id", how="left").set_index("sample_id")


@st.cache_data(show_spinner=False)
def tech():
    t = pd.read_parquet(f"{dc.FEAT}/tech_feat").drop_duplicates("sample_id").set_index("sample_id")
    return t[[c for c in t.columns if c not in {"split", "label", "chunk"}]].apply(pd.to_numeric, errors="coerce")


@st.cache_data(show_spinner=False, max_entries=64)
def screenshot(sid):
    try:
        d = pd.read_parquet(f"{dc.FEAT}/img_224", columns=["sample_id", "img"], filters=[("sample_id", "==", sid)])
        b = d.img.iloc[0] if len(d) else None
        return Image.open(io.BytesIO(b)).convert("RGB") if b is not None else None
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def gates(proto):
    p = f"results/fusion_portes_{proto}.parquet"
    return pd.read_parquet(p).set_index("sample_id") if exists(p) else pd.DataFrame()


# ---------------------------------------------------------------- modèles deep (explications en direct)
@st.cache_resource(show_spinner=False)
def torch_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner="Chargement du ResNet18…")
def resnet(proto):
    import torch
    from img_resnet18 import ImgClassifier
    dev = torch_device()
    m = ImgClassifier(pretrained=False).to(dev)
    m.load_state_dict(torch.load(f"models/img_resnet18_{proto}.pt", map_location=dev))
    return m.eval()


@st.cache_resource(show_spinner="Chargement de DistilBERT…")
def distilbert(proto):
    import torch
    from transformers import AutoTokenizer
    from html_distilbert import HtmlClassifier
    dev = torch_device()
    ck = torch.load(f"models/html_distilbert_{proto}.pt", map_location=dev, weights_only=False)
    tok = AutoTokenizer.from_pretrained(ck["model_name"])
    m = HtmlClassifier(ck["model_name"]).to(dev)
    m.load_state_dict(ck["state_dict"])
    return tok, m.eval(), ck["max_len"]


def gradcam(proto, im):
    """Même méthode que explain.py : gradients de la dernière couche convolutive (layer4)."""
    import torch
    from img_resnet18 import transforms
    model, dev = resnet(proto), torch_device()
    store = {}
    h1 = model.backbone.layer4.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = model.backbone.layer4.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        t = transforms(False)(im).unsqueeze(0).to(dev).requires_grad_(True)
        model.zero_grad()
        model(t).sum().backward()
        w = store["grad"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * store["act"]).sum(1)).squeeze().detach().cpu().numpy()
    finally:
        h1.remove(); h2.remove()
    cam = np.array(Image.fromarray((cam / (cam.max() + 1e-8) * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)) / 255.0
    import matplotlib
    heat = (matplotlib.colormaps["inferno"](cam)[..., :3] * 255).astype(np.uint8)
    return Image.blend(im, Image.fromarray(heat), 0.45)


def token_attribution(proto, text):
    """Gradient x entrée sur les vecteurs de mots (même méthode que explain.py)."""
    tok, model, max_len = distilbert(proto)
    dev = torch_device()
    enc = tok(text, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
    emb = model.bert.embeddings.word_embeddings(enc["input_ids"]).detach().requires_grad_(True)
    h = model.bert(inputs_embeds=emb, attention_mask=enc["attention_mask"]).last_hidden_state[:, 0]
    model.head(model.proj(h)).sum().backward()
    score = (emb.grad * emb).sum(-1).squeeze(0).detach().cpu().numpy()
    words = tok.convert_ids_to_tokens(enc["input_ids"][0])
    return [(w, s) for w, s in zip(words, score) if w not in tok.all_special_tokens]


def render_tokens(pairs):
    m = max(1e-8, max(abs(s) for _, s in pairs))
    out = []
    for w, s in pairs:
        a = min(1.0, abs(s) / m)
        col = f"rgba(240,84,107,{a:.2f})" if s > 0 else f"rgba(34,197,139,{a * 0.8:.2f})"
        txt = w[2:] if w.startswith("##") else " " + w
        out.append(f'<span class="tok" style="background:{col}">{txt.replace("<", "&lt;")}</span>')
    return "".join(out)


# ---------------------------------------------------------------- composants
def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
                 f'<div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)


def best_rows(proto):
    r = comparison()
    r = r[r.protocole == proto].sort_values("f1", ascending=False)
    fus = r[r.modalite == "Fusion"]
    fus = fus[fus.famille == "Fusion multimodale"] if (fus.famille == "Fusion multimodale").any() else fus
    uni = r[r.modalite != "Fusion"]
    return (fus.iloc[0] if len(fus) else None), (uni.iloc[0] if len(uni) else None)


def missing(msg):
    st.info(f"{msg}", icon="ℹ️")


# ================================================================= PAGES
def page_home():
    df = index()
    st.markdown(f"""
    <div class="hero">
      <span class="pill">Big Data · Spark</span><span class="pill">Deep learning</span><span class="pill">Fusion multimodale</span>
      <h1>Phish360</h1>
      <p>Détection de pages de phishing en regardant <b>tout</b> ce qu'un humain voit : l'adresse, le texte, l'apparence
      et la structure technique de la page. Quatre modèles spécialisés, une fusion qui décide.</p>
    </div>""", unsafe_allow_html=True)
    st.write("")
    f1, u1 = best_rows("rq1")
    f2, u2 = best_rows("rq2")
    c = st.columns(4)
    kpi(c[0], "Pages analysées", f"{len(df):,}".replace(",", " "), f"{df.y.mean():.0%} de phishing")
    if f1 is not None and u1 is not None:
        kpi(c[1], "F1 fusion · RQ1", f"{f1.f1:.3f}", f'<span class="up">+{f1.f1 - u1.f1:.3f}</span> vs meilleure modalité seule')
        kpi(c[2], "PR-AUC fusion · RQ1", f"{f1.pr_auc:.3f}", f"précision {f1.precision:.1%} · rappel {f1.recall:.1%}")
    if f2 is not None and u2 is not None:
        kpi(c[3], "F1 fusion · RQ2", f"{f2.f1:.3f}", f'<span class="up">+{f2.f1 - u2.f1:.3f}</span> sur les campagnes récentes')

    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Comment ça marche")
        steps = "".join(f'<div class="step"><div style="font-size:1.6rem">{MOD[k][3]}</div><b>{MOD[k][0]}</b>'
                        f'<span>{s}</span></div>' for k, s in
                        [("url", "CharCNN · lit l'adresse lettre par lettre"),
                         ("html", "DistilBERT · comprend le sens du texte"),
                         ("img", "ResNet18 · reconnaît logos et formulaires"),
                         ("tech", "XGBoost · 35 signaux (liens, scripts…)")])
        st.markdown(f"""
        <div class="card">
          <div class="flow">{steps}</div>
          <div class="arrow">⬇</div>
          <div class="fusionbox"><b style="color:#e8ecf6">Fusion multimodale</b><br>
            <span class="note">stacking · MLP concat · MLP à portes : combine les 4 avis en une décision</span></div>
          <div class="arrow">⬇</div>
          <div style="text-align:center"><span class="pill" style="border-color:#f0546b;color:#ffb3bf">PHISHING</span>
            <span class="pill" style="border-color:#22c58b;color:#9ff0cf">LÉGITIME</span></div>
          <div class="note" style="margin-top:10px">Ingestion et prétraitement distribués avec <b>Apache Spark</b> ;
            modèles deep avec <b>PyTorch</b> sur GPU.</div>
        </div>""", unsafe_allow_html=True)
    with right:
        st.markdown("#### Réponses aux questions de recherche")
        sig = csv("results/final_significativite.csv")
        for proto, q in [("rq1", "La fusion bat-elle chaque modalité seule ?"),
                         ("rq2", "Le système tient-il face aux nouvelles campagnes ?")]:
            f, u = best_rows(proto)
            if f is None or u is None:
                continue
            s = sig[(sig.protocole == proto) & (sig.contre == u.modele)] if len(sig) else pd.DataFrame()
            ci = (f" · IC 95 % [{s.ic_bas.iloc[0]:+.3f} ; {s.ic_haut.iloc[0]:+.3f}]" if len(s) else "")
            ok = len(s) and s.ic_bas.iloc[0] > 0
            badge = ('<span class="pill" style="border-color:#22c58b;color:#9ff0cf">✔ significatif</span>' if ok
                     else '<span class="pill">à confirmer</span>')
            st.markdown(f"""<div class="card" style="margin-bottom:10px"><div class="kpi-label">{proto.upper()} · {q}</div>
              <div style="margin-top:6px;font-size:1.05rem"><b>{f.nom}</b> {f.f1:.3f} contre <b>{u.nom}</b> {u.f1:.3f}
              <span class="up">({f.f1 - u.f1:+.3f})</span></div>
              <div class="note">{ci.strip(' ·')}</div><div style="margin-top:6px">{badge}</div></div>""",
                        unsafe_allow_html=True)
        der = csv("results/final_rq2_derive.csv")
        if len(der):
            d = der.set_index(der.columns[0])
            parts = [f"{name(m)} {-d.loc[m, 'perte_temps']:+.3f}" for m in ["fusion_stacking", "html_distilbert", "img_resnet18"]
                     if m in d.index]
            st.markdown(f'<div class="card"><div class="kpi-label">Effet du temps (contrôle − RQ2, F1)</div>'
                        f'<div style="margin-top:6px">{" · ".join(parts)}</div>'
                        f'<div class="note">Le texte et la fusion résistent ; l\'apparence des sites change plus vite.</div></div>',
                        unsafe_allow_html=True)


def page_analyzer():
    st.markdown("## 🔎 Analyseur de pages")
    st.markdown('<span class="note">Pages de <b>test</b> : aucun modèle ne les a vues pendant l\'entraînement.</span>',
                unsafe_allow_html=True)
    P = preds()
    if P.empty:
        return missing("Aucun fichier results/preds_*.parquet : lancez d'abord les tâches 6 à 9.")
    df = index().set_index("sample_id")
    with st.sidebar:
        st.markdown("### Analyseur")
        proto = st.selectbox("Protocole", [p for p in PROTO if p in set(P.protocole)], format_func=PROTO.get)
        fusions = [m for m in ["fusion_stacking", "fusion_gated", "fusion_concat"] if m in set(P.modele)]
        decider = st.selectbox("Décision finale", fusions or ["tech_xgb"], format_func=name)
        filt = st.radio("Afficher", ["Toutes", "Phishing", "Légitimes", "Erreurs de la fusion",
                                     "Faux négatifs (phishing manqué)", "Faux positifs (fausse alerte)"])
        query = st.text_input("Rechercher (URL, marque, titre)", "")
    wide = P[P.protocole == proto].pivot_table(index="sample_id", columns="modele", values="p_phishing")
    if decider not in wide:
        return missing("Pas de prédictions de fusion pour ce protocole.")
    wide["y"] = df.y.reindex(wide.index).to_numpy()
    wide["pred"] = (wide[decider] >= 0.5).astype(int)
    sel = {"Toutes": wide, "Phishing": wide[wide.y == 1], "Légitimes": wide[wide.y == 0],
           "Erreurs de la fusion": wide[wide.pred != wide.y],
           "Faux négatifs (phishing manqué)": wide[(wide.y == 1) & (wide.pred == 0)],
           "Faux positifs (fausse alerte)": wide[(wide.y == 0) & (wide.pred == 1)]}[filt]
    info = page_info()
    if query:
        q = query.lower()
        txt = (info.url.fillna("") + " " + info.title.fillna("")).str.lower()
        hit = set(txt[txt.str.contains(q, regex=False)].index) | set(df.index[df.marque.str.contains(q, regex=False)])
        sel = sel[sel.index.isin(hit)]
    if sel.empty:
        return missing("Aucune page ne correspond à ce filtre.")

    ids = sel.index.tolist()
    key = f"pick_{proto}_{filt}_{query}"
    if key not in st.session_state or st.session_state[key] not in ids:
        st.session_state[key] = ids[0]
    c1, c2 = st.columns([4, 1])
    with c2:
        st.write("")
        if st.button("🎲 Page au hasard", use_container_width=True):
            st.session_state[key] = ids[np.random.randint(len(ids))]
    with c1:
        sid = st.selectbox(f"Page ({len(ids)} disponibles)", ids, key=key,
                           format_func=lambda s: f"{s}  ·  {str(info.url.get(s, ''))[:70]}")

    row = wide.loc[sid]
    p_fin, y_true = float(row[decider]), int(row.y)
    is_ph = p_fin >= 0.5
    good = int(is_ph) == y_true
    truth = "phishing" if y_true else "légitime"
    st.markdown(f"""
    <div class="verdict {'ph' if is_ph else 'ok'}">
      <div><div class="small">Décision de la {name(decider).lower()}</div>
        <div class="big">{'🚨 PHISHING' if is_ph else '✅ LÉGITIME'}</div>
        <div class="small">probabilité de phishing : <b>{p_fin:.1%}</b></div></div>
      <div style="text-align:right"><div class="small">Vérité terrain</div>
        <div style="font-size:1.3rem;font-weight:700">{truth}</div>
        <div class="{'up' if good else 'down'}">{'✔ bonne réponse' if good else '✘ erreur de la fusion'}</div></div>
    </div>""", unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1, 1.35])
    im = screenshot(sid)
    with left:
        st.markdown("##### 🖼️ Capture d'écran")
        if im is None:
            st.markdown('<div class="card note">Pas de capture pour cette page.</div>', unsafe_allow_html=True)
        else:
            show_cam = st.toggle("Où regarde le ResNet18 ? (Grad-CAM, en direct)", value=False,
                                 disabled=not exists(f"models/img_resnet18_{proto}.pt"))
            shown = im
            if show_cam:
                try:
                    with st.spinner("Grad-CAM…"):
                        shown = gradcam(proto, im)
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Grad-CAM indisponible : {e}")
            st.image(shown.resize((448, 448)), use_container_width=True)
            if show_cam:
                st.markdown('<span class="note">Zones claires : ce qui a fait monter le score phishing.</span>',
                            unsafe_allow_html=True)
    with right:
        st.markdown("##### 🔗 Adresse")
        st.markdown(f'<div class="mono">{str(info.url.get(sid, "—"))}</div>', unsafe_allow_html=True)
        st.markdown("##### 🧠 L'avis de chaque modalité")
        g = gates(proto)
        cols = st.columns(2)
        for k, (mk, (title, model, color, icon)) in enumerate(MOD.items()):
            p = row.get(model, np.nan)
            w = g.loc[sid, f"porte_{mk}"] if (len(g) and sid in g.index and f"porte_{mk}" in g) else None
            with cols[k % 2]:
                if pd.isna(p):
                    st.markdown(f'<div class="modcard"><div class="modtitle">{icon} {title}</div>'
                                f'<div class="note">pas de prédiction</div></div>', unsafe_allow_html=True)
                    continue
                c = RED if p >= 0.5 else GREEN
                wtxt = f" · poids dans la fusion à portes : <b>{w:.0%}</b>" if w is not None else ""
                st.markdown(f"""<div class="modcard" style="margin-bottom:10px">
                  <div class="modtitle">{icon} {title}</div><div class="modmodel">{name(model)}</div>
                  <div class="bar"><div style="width:{p * 100:.1f}%;background:{c}"></div></div>
                  <b style="color:{c};font-size:1.15rem">{p:.1%}</b> <span class="note">de phishing</span>
                  <div class="note">{wtxt.lstrip(' ·')}</div></div>""", unsafe_allow_html=True)
        others = [m for m in ["fusion_stacking", "fusion_concat", "fusion_gated", "url_tfidf", "html_tfidf", "tech_gbt", "concat"]
                  if m in row.index and m != decider and pd.notna(row[m])]
        if others:
            with st.expander("Les autres modèles sur cette page"):
                st.dataframe(pd.DataFrame({"Modèle": [name(m) for m in others],
                                           "P(phishing)": [row[m] for m in others]}).style.format({"P(phishing)": "{:.1%}"}),
                             hide_index=True, use_container_width=True)

    st.markdown("##### 📝 Texte de la page")
    title, text = str(info.title.get(sid, "") or ""), str(info.text.get(sid, "") or "")
    show_tok = st.toggle("Quels mots ont fait réagir DistilBERT ? (en direct)", value=False,
                         disabled=not exists(f"models/html_distilbert_{proto}.pt"))
    if show_tok:
        try:
            with st.spinner("Attribution des mots…"):
                pairs = token_attribution(proto, f"{title} | {text}".strip(" |"))
            st.markdown(f'<div class="card" style="line-height:1.9">{render_tokens(pairs)}</div>', unsafe_allow_html=True)
            st.markdown('<span class="note">Rouge : pousse vers phishing · vert : pousse vers légitime. '
                        'Seuls les 256 premiers morceaux de mots sont lus par le modèle.</span>', unsafe_allow_html=True)
        except Exception as e:  # noqa: BLE001
            st.warning(f"Attribution indisponible : {e}")
    else:
        st.markdown(f'<div class="card"><b>{title or "(sans titre)"}</b><br><span class="note">'
                    f'{(text[:900] + "…") if len(text) > 900 else (text or "(aucun texte visible)")}</span></div>',
                    unsafe_allow_html=True)

    imp = csv(f"results/shap_tech_importance_{'rq2' if proto == 'rq2' else 'rq1'}.csv")
    T = tech()
    if len(imp) and sid in T.index:
        st.markdown("##### ⚙️ Signaux techniques les plus importants")
        top = [f for f in imp.feature.head(8) if f in T.columns]
        ref = T.loc[T.index.isin(df.index[df.y == 0]), top].median()
        tbl = pd.DataFrame({"Signal": top, "Cette page": T.loc[sid, top].to_numpy(),
                            "Médiane des pages légitimes": ref.to_numpy(),
                            "Effet appris (SHAP)": imp.set_index("feature").loc[top, "sens"].to_numpy()})
        st.dataframe(tbl, hide_index=True, use_container_width=True)


def page_compare():
    st.markdown("## 🏆 Comparaison des modèles")
    r = comparison()
    if r.empty:
        return missing("Lancez d'abord evaluate_final.py (tâche 10).")
    c1, c2 = st.columns([2, 1])
    proto = c1.radio("Protocole", [p for p in PROTO if p in set(r.protocole)], format_func=PROTO.get, horizontal=True)
    metric = c2.selectbox("Mesure", list(METRICS), format_func=METRICS.get)
    d = r[r.protocole == proto].sort_values(metric)
    st.caption(PROTO_LONG[proto])
    fig = go.Figure()
    for fam, col in FAMILY_COLORS.items():
        x = d[d.famille == fam]
        if x.empty:
            continue
        err = None
        lo, hi = {"f1": ("f1_ic_bas", "f1_ic_haut"), "pr_auc": ("pr_auc_ic_bas", "pr_auc_ic_haut")}.get(metric, (None, None))
        if lo in x and hi in x:
            err = dict(type="data", symmetric=False, array=x[hi] - x[metric], arrayminus=x[metric] - x[lo],
                       color="#c3cbe0", thickness=1.2, width=4)
        fig.add_bar(y=x.nom, x=x[metric], orientation="h", name=fam, marker_color=col, error_x=err,
                    text=x[metric].map(lambda v: f"{v:.3f}"), textposition="inside", insidetextanchor="start",
                    hovertemplate="%{y}<br>" + METRICS[metric] + " %{x:.3f}<extra></extra>")
    lo_x = max(0, d[metric].min() - 0.08)
    fig_style(fig, h=max(380, 38 * len(d)), barmode="overlay", xaxis=dict(range=[lo_x, 1.0], title=METRICS[metric]),
              yaxis=dict(categoryorder="array", categoryarray=d.nom.tolist()),
              legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<span class="note">Barres fines : intervalle de confiance à 95 % (bootstrap des pages de test).</span>',
                unsafe_allow_html=True)

    cols = [c for c in ["nom", "famille", "f1", "f1_ic_bas", "f1_ic_haut", "precision", "recall", "roc_auc", "pr_auc",
                        "f1_seuil_val", "train_s"] if c in d]
    t = d.sort_values("f1", ascending=False)[cols].rename(columns={
        "nom": "Modèle", "famille": "Famille", "f1": "F1", "f1_ic_bas": "IC bas", "f1_ic_haut": "IC haut",
        "precision": "Précision", "recall": "Rappel", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
        "f1_seuil_val": "F1 (seuil val.)", "train_s": "Entraînement (s)"})
    for c in t.columns[2:]:
        fmt = "{:.0f}" if c == "Entraînement (s)" else "{:.3f}"
        t[c] = [fmt.format(v) if pd.notna(v) else "—" for v in pd.to_numeric(t[c], errors="coerce")]
    st.dataframe(t, hide_index=True, use_container_width=True, height=36 * (len(t) + 1) + 4)

    sig = csv("results/final_significativite.csv")
    if len(sig):
        s = sig[sig.protocole == proto].copy()
        if len(s):
            st.markdown(f"#### Tests appariés : {name(s.fusion.iloc[0])} contre chaque modèle")
            s["Contre"] = s.contre.map(name)
            s["ΔF1"] = s.delta_f1
            s["IC 95 %"] = s.apply(lambda x: f"[{x.ic_bas:+.3f} ; {x.ic_haut:+.3f}]", axis=1)
            s["p McNemar"] = s.p_mcnemar.map(lambda v: f"{v:.2g}")
            s["Significatif"] = s.significatif.map(lambda b: "✔ oui" if b else "non")
            st.dataframe(s[["Contre", "ΔF1", "IC 95 %", "p McNemar", "Significatif"]].style.format({"ΔF1": "{:+.3f}"}),
                         hide_index=True, use_container_width=True)


def page_time():
    st.markdown("## ⏳ Robustesse dans le temps (RQ2)")
    st.markdown('<div class="card note">On entraîne sur les pages <b>anciennes</b> et on teste sur les <b>récentes</b> (RQ2). '
                'Le <b>contrôle</b> utilise les mêmes pages, mélangées au hasard, avec la même taille d\'entraînement : '
                'la différence <b>contrôle − RQ2</b> isole l\'effet du temps.</div>', unsafe_allow_html=True)
    r = comparison()
    piv = r.pivot_table(index="modele", columns="protocole", values="f1")
    if not {"rq2", "rq2ctrl"} <= set(piv.columns):
        return missing("Il faut les résultats RQ2 et contrôle RQ2.")
    d = piv.dropna(subset=["rq2", "rq2ctrl"]).copy()
    d["perte"] = d.rq2 - d.rq2ctrl
    d = d.sort_values("rq2")
    d["nom"] = [name(m) for m in d.index]
    fig = go.Figure()
    for _, x in d.iterrows():
        fig.add_shape(type="line", x0=x.rq2ctrl, x1=x.rq2, y0=x.nom, y1=x.nom, line=dict(color="#4a5680", width=3))
    fig.add_scatter(x=d.rq2ctrl, y=d.nom, mode="markers", name="Contrôle (sans effet du temps)",
                    marker=dict(size=13, color="#8a93ab"))
    fig.add_scatter(x=d.rq2, y=d.nom, mode="markers+text", name="RQ2 (pages récentes)",
                    marker=dict(size=15, color="#8b7cf6"), text=d.perte.map(lambda v: f"  {v:+.3f}"),
                    textposition="middle right", textfont=dict(color="#c3cbe0", size=12))
    fig_style(fig, h=max(360, 48 * len(d)), xaxis=dict(title="F1"), legend=dict(orientation="h", y=1.1, x=0))
    st.plotly_chart(fig, use_container_width=True)
    c = st.columns(3)
    best = d.perte.idxmax(); worst = d.perte.idxmin()
    kpi(c[0], "Le plus robuste", name(best), f"perte due au temps {d.loc[best, 'perte']:+.3f}")
    kpi(c[1], "Le plus sensible", name(worst), f"perte due au temps {d.loc[worst, 'perte']:+.3f}")
    top = d.rq2.idxmax()
    kpi(c[2], "Meilleur sur les pages récentes", name(top), f"F1 {d.loc[top, 'rq2']:.3f}")


def page_fusion():
    st.markdown("## 🧩 Fusion et apport de chaque modalité")
    ab, po = csv("results/fusion_ablation.csv"), csv("results/fusion_poids.csv")
    if ab.empty and po.empty:
        return missing("Lancez d'abord fusion.py (tâche 9).")
    proto = st.radio("Protocole", [p for p in PROTO if p in set(ab.protocole)] or list(PROTO), format_func=PROTO.get,
                     horizontal=True)
    left, right = st.columns([1.3, 1])
    if len(ab):
        a = ab[ab.protocole == proto]
        with left:
            st.markdown("#### Les 15 combinaisons de modalités")
            strat = st.segmented_control("Stratégie", sorted(a.strategie.unique()), default="stacking") \
                if hasattr(st, "segmented_control") else st.radio("Stratégie", sorted(a.strategie.unique()), horizontal=True)
            x = a[a.strategie == (strat or "stacking")].sort_values("f1")
            colors = ["#8b7cf6" if n == 4 else "#2a78d6" if n == 3 else "#3d5a8f" if n == 2 else "#4a5068" for n in x.n_modalites]
            fig = go.Figure(go.Bar(y=x.modalites, x=x.f1, orientation="h", marker_color=colors,
                                   text=x.f1.map(lambda v: f"{v:.3f}"), textposition="outside",
                                   hovertemplate="%{y}<br>F1 %{x:.3f}<extra></extra>"))
            fig_style(fig, h=560, xaxis=dict(range=[max(0, x.f1.min() - 0.05), min(1, x.f1.max() + 0.03)], title="F1"))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("#### Gain moyen apporté par chaque modalité")
            gains = []
            for m in ["url", "html", "img", "tech"]:
                has = a.modalites.str.split("+").map(lambda s: m in s)
                gains.append({"m": m, "gain": a[has].f1.mean() - a[~has].f1.mean()})
            gdf = pd.DataFrame(gains).sort_values("gain")
            fig = go.Figure(go.Bar(x=gdf.gain, y=[MOD[m][0] for m in gdf.m], orientation="h",
                                   marker_color=[MOD[m][2] for m in gdf.m], text=gdf.gain.map(lambda v: f"{v:+.3f}"),
                                   textposition="outside"))
            fig_style(fig, h=260, xaxis=dict(title="F1 moyen avec − sans la modalité",
                                             range=[min(0, gdf.gain.min() * 1.4), max(0.01, gdf.gain.max() * 1.35)]))
            st.plotly_chart(fig, use_container_width=True)
            if len(po):
                st.markdown("#### Sur quoi s'appuie la fusion à portes ?")
                p = po[(po.protocole == proto) & po.strategie.str.startswith("gated")]
                if len(p):
                    p = p.assign(classe=p.strategie.str.extract(r", (.*)\)")[0])
                    fig = go.Figure()
                    for cl, col in [("légitime", GREEN), ("phishing", RED)]:
                        q = p[p.classe == cl]
                        fig.add_bar(x=[MOD.get(m, (m,))[0] for m in q.modalite], y=q.poids, name=f"pages {cl}s",
                                    marker_color=col)
                    fig_style(fig, h=280, barmode="group", yaxis=dict(title="poids moyen", tickformat=".0%"),
                              legend=dict(orientation="h", y=1.15, x=0))
                    st.plotly_chart(fig, use_container_width=True)


def page_explain():
    st.markdown("## 💡 Explicabilité")
    proto = st.radio("Protocole", ["rq1", "rq2"], format_func=PROTO.get, horizontal=True)
    imp = csv(f"results/shap_tech_importance_{proto}.csv")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Signaux techniques décisifs (SHAP)")
        if len(imp):
            x = imp.head(12).iloc[::-1]
            fig = go.Figure(go.Bar(y=x.feature, x=x.shap_moyen_abs, orientation="h",
                                   marker_color=[RED if "phishing" in s else GREEN for s in x.sens],
                                   customdata=x.sens, hovertemplate="%{y}<br>|SHAP| %{x:.3f}<br>%{customdata}<extra></extra>"))
            fig_style(fig, h=440, xaxis=dict(title="importance moyenne |SHAP|"))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('<span class="note">Rouge : une valeur haute pousse vers phishing · vert : vers légitime.</span>',
                        unsafe_allow_html=True)
        else:
            missing("Lancez explain.py (tâche 12).")
    with right:
        st.markdown("#### Analyse des erreurs de la fusion")
        f = f"results/erreurs_resume_{proto}.txt"
        if exists(f):
            st.code(open(f, encoding="utf-8").read(), language=None)
        else:
            missing("Résumé d'erreurs absent.")
    figs = [(f"results/figures/gradcam_{proto}.png", "Grad-CAM du ResNet18 : phishing reconnus (haut) et manqués (bas)"),
            (f"results/figures/erreurs_captures_{proto}.png", "Captures des pires erreurs"),
            (f"results/figures/erreurs_marques_{proto}.png", "Erreurs par marque imitée"),
            (f"results/figures/shap_tech_{proto}.png", "SHAP détaillé (essaim)")]
    for path, cap in figs:
        if exists(path):
            st.markdown(f"#### {cap}")
            st.image(path, use_container_width=True)
    tk = csv(f"results/tokens_distilbert_{proto}.csv")
    if len(tk):
        st.markdown("#### Mots qui ont le plus pesé pour DistilBERT")
        st.dataframe(tk, hide_index=True, use_container_width=True)


def page_bigdata():
    st.markdown("## ⚡ Passage à l'échelle avec Spark (RQ3)")
    files = sorted(glob.glob("results/rq3_benchmark*.csv"))
    if not files:
        return missing("Aucun fichier results/rq3_benchmark*.csv.")
    f = st.selectbox("Fichier de mesures", files, index=len(files) - 1)
    b = pd.read_csv(f)
    if not {"coeurs", "volume", "total_s"} <= set(b.columns):
        return st.dataframe(b, use_container_width=True)
    steps = [c for c in ["url_s", "html_s", "image_s", "gbt_s"] if c in b]
    g = b.groupby(["coeurs", "volume"]).agg(total=("total_s", "mean"), sd=("total_s", "std")).reset_index().fillna(0)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Temps selon le volume de données")
        cmax = g.coeurs.max()
        x = g[g.coeurs == cmax].sort_values("volume")
        fig = go.Figure(go.Scatter(x=x.volume * 100, y=x.total, mode="lines+markers", line=dict(color="#2a78d6", width=3),
                                   marker=dict(size=10), error_y=dict(array=x.sd, color="#8a93ab")))
        fig_style(fig, h=360, xaxis=dict(title=f"% du jeu de données ({cmax} cœurs)", ticksuffix=" %"),
                  yaxis=dict(title="temps total (s)"))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Accélération selon le nombre de cœurs")
        vmid = sorted(g.volume.unique())[len(g.volume.unique()) // 2]
        x = g[g.volume == vmid].sort_values("coeurs")
        if len(x) > 1:
            t1 = x.total.iloc[0] * x.coeurs.iloc[0]
            fig = go.Figure()
            fig.add_scatter(x=x.coeurs, y=t1 / x.total, mode="lines+markers", name="mesurée",
                            line=dict(color="#8b7cf6", width=3), marker=dict(size=10))
            fig.add_scatter(x=x.coeurs, y=x.coeurs, mode="lines", name="idéale", line=dict(color="#4a5680", dash="dash"))
            fig_style(fig, h=360, xaxis=dict(title=f"cœurs ({int(vmid * 100)} % des données)", dtick=1),
                      yaxis=dict(title="accélération (×)"), legend=dict(orientation="h", y=1.12, x=0))
            st.plotly_chart(fig, use_container_width=True)
    if steps:
        st.markdown("#### Où part le temps ?")
        s = b.groupby(["coeurs", "volume"])[steps].mean().reset_index()
        s["config"] = s.apply(lambda r: f"{int(r.coeurs)} cœurs · {int(r.volume * 100)} %", axis=1)
        fig = go.Figure()
        for c, col in zip(steps, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]):
            fig.add_bar(x=s.config, y=s[c], name=c.replace("_s", "").upper(), marker_color=col)
        fig_style(fig, h=360, barmode="stack", yaxis=dict(title="secondes"), legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(fig, use_container_width=True)


def page_method():
    st.markdown("## 📚 Méthode")
    df = index()
    c = st.columns(3)
    for col, proto in zip(c, PROTO):
        part = dc.protocol_parts(df, proto)
        col.markdown(f'<div class="card"><div class="kpi-label">{PROTO[proto]}</div>'
                     f'<div style="margin:6px 0">{PROTO_LONG[proto].split(" : ", 1)[1]}</div>'
                     f'<div class="note">entraînement {int((part == "train").sum()):,} · validation {int((part == "val").sum()):,}'
                     f' · test {int((part == "test").sum()):,}</div></div>'.replace(",", " "), unsafe_allow_html=True)
    st.write("")
    st.markdown("""
| Étape | Outil | Rôle |
| --- | --- | --- |
| Ingestion, nettoyage, extraction | **Apache Spark** | lire et préparer ~10 000 pages (URL, HTML, captures) en distribué |
| Baselines | **Spark MLlib** | TF-IDF + régression logistique, Gradient Boosting |
| URL | **CharCNN** (PyTorch) | réseau convolutif sur les caractères, entraîné de zéro |
| Texte | **DistilBERT** multilingue | modèle de langue Transformer pré-entraîné, affiné |
| Capture | **ResNet18** | réseau convolutif pré-entraîné sur ImageNet, affiné |
| Signaux techniques | **XGBoost** | arbres de décision sur 35 indicateurs |
| Fusion | **stacking**, MLP concat, MLP à portes | combine les 4 modalités |
| Évaluation | bootstrap, McNemar | intervalles de confiance à 95 %, tests appariés |
| Explicabilité | SHAP, Grad-CAM, gradient × entrée | pourquoi le modèle décide |
""")
    st.markdown('<span class="note">Même ensemble de validation (~10 %, hachage du sample_id) pour tous les modèles : '
                'arrêt anticipé, choix du seuil et apprentissage du stacking.</span>', unsafe_allow_html=True)


# ================================================================= navigation
with st.sidebar:
    st.markdown('<div style="font-size:1.6rem;font-weight:800;background:linear-gradient(90deg,#7fb2ff,#b9a8ff,#ff8fa3);'
                '-webkit-background-clip:text;color:transparent">🛡️ Phish360</div>'
                '<div class="note">Détection multimodale du phishing</div>', unsafe_allow_html=True)
    st.write("")

try:
    index()
except Exception as e:  # noqa: BLE001
    st.error(f"Impossible de lire les données du projet depuis {ROOT}. Lancez l'application depuis la racine du projet "
             f"(dossier qui contient data/ et results/).\n\n{e}")
    st.stop()

pages = [st.Page(page_home, title="Vue d'ensemble", icon="🛡️", default=True),
         st.Page(page_analyzer, title="Analyseur de pages", icon="🔎", url_path="analyseur"),
         st.Page(page_compare, title="Comparaison des modèles", icon="🏆", url_path="comparaison"),
         st.Page(page_time, title="Robustesse dans le temps", icon="⏳", url_path="temps"),
         st.Page(page_fusion, title="Fusion et ablation", icon="🧩", url_path="fusion"),
         st.Page(page_explain, title="Explicabilité", icon="💡", url_path="explicabilite"),
         st.Page(page_bigdata, title="Big Data (RQ3)", icon="⚡", url_path="bigdata"),
         st.Page(page_method, title="Méthode", icon="📚", url_path="methode")]
st.navigation(pages).run()

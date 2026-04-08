import json
from pathlib import Path

import torch
import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path("./best_scibert_multilabel")
DEFAULT_THRESHOLD = 0.5
TOP_K = 10


@st.cache_resource
def load_artifacts(model_dir: str):
    model_path = Path(model_dir)

    with open(model_path / "label_mapping.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    id_to_tag_raw = meta["id_to_tag"]
    id_to_tag = {int(k): v for k, v in id_to_tag_raw.items()}
    max_length = int(meta.get("max_length", 256))
    threshold = float(meta.get("threshold", DEFAULT_THRESHOLD))

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    return tokenizer, model, id_to_tag, max_length, threshold, device


def prepare_text(title: str, abstract: str) -> str:
    title = title.strip()
    abstract = abstract.strip()

    if title and abstract:
        return f"{title} [SEP] {abstract}"
    if title:
        return title
    return abstract


def predict_tags(text: str, tokenizer, model, id_to_tag, max_length: int, threshold: float, device, top_k: int = TOP_K):
    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )

    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    indexed_probs = [(id_to_tag[i], float(probs[i])) for i in range(len(probs))]
    indexed_probs.sort(key=lambda x: x[1], reverse=True)

    selected = [(tag, prob) for tag, prob in indexed_probs if prob >= threshold]
    if not selected:
        selected = indexed_probs[:top_k]

    return indexed_probs[:top_k], selected


def main():
    st.set_page_config(page_title="Article Tag Classifier", page_icon="📚", layout="wide")

    st.title("📚 Классификация научных статей")
    st.write("Введи название статьи и abstract. Приложение предскажет наиболее вероятные теги.")

    if not MODEL_DIR.exists():
        st.error(
            "Папка с моделью не найдена. Сохрани модель в ./best_scibert_multilabel и положи туда label_mapping.json."
        )
        st.stop()

    tokenizer, model, id_to_tag, max_length, saved_threshold, device = load_artifacts(str(MODEL_DIR))

    with st.sidebar:
        st.header("Настройки")
        threshold = st.slider(
            "Порог вероятности",
            min_value=0.05,
            max_value=0.95,
            value=float(saved_threshold),
            step=0.05,
        )
        top_k = st.slider("Показывать top-k", min_value=3, max_value=20, value=TOP_K, step=1)
        st.caption(f"Устройство: {device}")
        st.caption(f"max_length: {max_length}")

    col1, col2 = st.columns(2)

    with col1:
        title = st.text_input("Title", placeholder="Например: Attention Is All You Need")

    with col2:
        abstract = st.text_area(
            "Abstract",
            height=220,
            placeholder="Вставь abstract статьи сюда",
        )

    classify = st.button("Классифицировать", type="primary")

    if classify:
        if not title.strip() and not abstract.strip():
            st.warning("Нужно заполнить хотя бы title или abstract.")
            st.stop()

        text = prepare_text(title, abstract)
        top_predictions, selected_predictions = predict_tags(
            text=text,
            tokenizer=tokenizer,
            model=model,
            id_to_tag=id_to_tag,
            max_length=max_length,
            threshold=threshold,
            device=device,
            top_k=top_k,
        )

        st.subheader("Теги выше порога")
        for tag, prob in selected_predictions:
            st.write(f"**{tag}** — {prob:.4f}")

        st.subheader("Top predictions")
        for tag, prob in top_predictions:
            st.progress(min(max(prob, 0.0), 1.0), text=f"{tag} — {prob:.4f}")


if __name__ == "__main__":
    main()


import re
import streamlit as st
from pypdf import PdfReader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

st.set_page_config(page_title="SmartSummary AI", page_icon="📄", layout="centered")

# Replace with your uploaded Hugging Face model repository ID
MODEL_ID = "your-username/smartsummary-bart-cnn"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    return tokenizer, model

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((idx, text))
    return pages

def find_source_references(summary, source_text, pages=None):
    summary_words = set(re.findall(r"\b[a-zA-Z]{5,}\b", summary.lower()))
    references = []
    if pages:
        for page_num, page_text in pages:
            page_words = set(re.findall(r"\b[a-zA-Z]{5,}\b", page_text.lower()))
            overlap = len(summary_words & page_words)
            if overlap >= 2:
                snippet = page_text.strip().replace("\n", " ")[:180] + "..."
                references.append(f"**Page {page_num}:** \"{snippet}\"")
    else:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", source_text) if len(s.strip()) > 20]
        scored = []
        for idx, sent in enumerate(sentences, start=1):
            sent_words = set(re.findall(r"\b[a-zA-Z]{5,}\b", sent.lower()))
            scored.append((len(summary_words & sent_words), idx, sent))
        scored.sort(reverse=True)
        for score, idx, sent in scored[:3]:
            if score > 0:
                references.append(f"**Sentence {idx}:** \"{sent}\"")
    return references

st.title("📄 SmartSummary AI")
st.write("Generate concise summaries and trace key points back to your original document.")

input_mode = st.radio("Choose input method:", ["Paste Text", "Upload PDF / TXT"], horizontal=True)

raw_text = ""
pdf_pages = None

if input_mode == "Paste Text":
    raw_text = st.text_area("Paste your article or document text below:", height=220)
else:
    uploaded_file = st.file_uploader("Upload a .pdf or .txt file", type=["pdf", "txt"])
    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf":
            pdf_pages = extract_text_from_pdf(uploaded_file)
            raw_text = "\n".join([p[1] for p in pdf_pages])
        else:
            raw_text = uploaded_file.read().decode("utf-8", errors="ignore")

col1, col2 = st.columns(2)
with col1:
    min_len = st.slider("Minimum summary length (tokens)", 20, 80, 35)
with col2:
    max_len = st.slider("Maximum summary length (tokens)", 60, 200, 120)

if st.button("Summarize Document", type="primary", use_container_width=True):
    cleaned_text = raw_text.strip()

    if not cleaned_text:
        st.error("⚠️ Invalid input: Please paste text or upload a non-empty PDF/TXT file.")
    elif len(cleaned_text.split()) < 30:
        st.warning("⚠️ Input too short: Please enter at least 30 words so the model has enough context.")
    else:
        with st.spinner("Generating summary..."):
            tokenizer, model = load_model()
            inputs = tokenizer(cleaned_text, max_length=512, truncation=True, return_tensors="pt")
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=max_len,
                min_length=min_len,
                num_beams=4,
                early_stopping=True,
            )
            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        st.subheader("✨ Generated Summary")
        st.success(summary)

        st.subheader("🔍 Source Verification & References")
        refs = find_source_references(summary, cleaned_text, pdf_pages)
        if refs:
            for ref in refs:
                st.markdown(f"- {ref}")
        else:
            st.info("No exact section matches found; verify details against the opening paragraphs.")

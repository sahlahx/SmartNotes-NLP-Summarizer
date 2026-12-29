
import streamlit as st
import nltk
import re
import fitz
import networkx as nx
import numpy as np
import io

from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from xml.sax.saxutils import escape

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="SmartNotes",
    page_icon="📚",
    layout="wide"
)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F7F5FF;
}

h1, h2, h3 {
    color: #5146A5;
}

.stButton > button {
    background-color: #5146A5;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #392F85;
    color: white;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E4DFFF;
}

</style>
""", unsafe_allow_html=True)


# ---------------- NLP FUNCTIONS ----------------

def clean_text(text):
    if not text or not text.strip():
        return ""

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,!?;:'\"()-]", "", text)

    return text.strip()


def tokenize_sentences(text):
    if not text or not text.strip():
        return []

    return nltk.sent_tokenize(text)


def count_words(text):
    return len(re.findall(r"\b\w+\b", text))


def calculate_reading_time(text):
    return max(1, round(count_words(text) / 200))


def summarize_text(text, summary_length="Medium"):

    text = clean_text(text)
    sentences = tokenize_sentences(text)

    if not sentences:
        return "Please enter some text to summarize."

    if len(sentences) <= 2:
        return " ".join(sentences)

    ratios = {
        "Short": 0.20,
        "Medium": 0.35,
        "Detailed": 0.50
    }

    ratio = ratios.get(summary_length, 0.35)

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        sentence_vectors = vectorizer.fit_transform(sentences)

    except ValueError:
        return " ".join(sentences)

    similarity_matrix = cosine_similarity(sentence_vectors)

    graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(graph)

    sentence_count = max(1, round(len(sentences) * ratio))

    ranked_sentences = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    selected_indices = sorted(
        [index for index, score in ranked_sentences[:sentence_count]]
    )

    return " ".join(sentences[index] for index in selected_indices)


def extract_keywords(text, number=10):

    text = clean_text(text)

    if not text:
        return []

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform([text])

        scores = matrix.toarray()[0]
        words = vectorizer.get_feature_names_out()

        ranked_words = sorted(
            zip(words, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [word for word, score in ranked_words[:number]]

    except ValueError:
        return []


def extract_text_from_pdf(pdf_file):

    try:
        pdf_bytes = pdf_file.getvalue()

        document = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        extracted_text = ""

        for page in document:
            extracted_text += page.get_text() + "\n"

        document.close()

        if not extracted_text.strip():
            return ""

        return extracted_text.strip()

    except Exception:
        return ""


def get_document_statistics(original_text, summary):

    original_words = count_words(original_text)
    summary_words = count_words(summary)

    original_sentences = len(tokenize_sentences(original_text))
    summary_sentences = len(tokenize_sentences(summary))

    if original_words > 0:
        reduction = (
            (original_words - summary_words) / original_words
        ) * 100
    else:
        reduction = 0

    return {
        "Original Words": original_words,
        "Summary Words": summary_words,
        "Original Sentences": original_sentences,
        "Summary Sentences": summary_sentences,
        "Text Reduction": round(reduction, 2),
        "Original Reading Time": calculate_reading_time(original_text),
        "Summary Reading Time": calculate_reading_time(summary)
    }


def evaluate_summary(generated_summary, reference_summary):

    if not generated_summary.strip() or not reference_summary.strip():
        return {}

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    scores = scorer.score(
        reference_summary,
        generated_summary
    )

    results = {}

    for metric, score in scores.items():
        results[metric.upper()] = {
            "Precision": round(score.precision * 100, 2),
            "Recall": round(score.recall * 100, 2),
            "F1 Score": round(score.fmeasure * 100, 2)
        }

    return results


# ---------------- REPORT GENERATORS ----------------

def generate_pdf_report(original_text, summary, keywords):

    output = io.BytesIO()

    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "SmartNotesTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#5146A5"),
        fontSize=22
    )

    story = []

    original_words = count_words(original_text)
    summary_words = count_words(summary)

    reduction = (
        (original_words - summary_words) / original_words * 100
        if original_words else 0
    )

    story.append(
        Paragraph("SmartNotes - Summary Report", title_style)
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph("Generated Summary", styles["Heading2"])
    )

    story.append(
        Paragraph(escape(summary), styles["BodyText"])
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph("Important Keywords", styles["Heading2"])
    )

    story.append(
        Paragraph(escape(", ".join(keywords)), styles["BodyText"])
    )

    story.append(Spacer(1, 20))

    statistics = [
        ["Metric", "Value"],
        ["Original Word Count", str(original_words)],
        ["Summary Word Count", str(summary_words)],
        ["Text Reduction", f"{reduction:.2f}%"]
    ]

    table = Table(statistics, colWidths=[3 * inch, 2 * inch])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5146A5")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(table)

    document.build(story)

    return output.getvalue()


def generate_txt_report(summary, keywords):

    content = (
        "SMARTNOTES - GENERATED SUMMARY\n"
        + "=" * 35 + "\n\n"
        + "GENERATED SUMMARY\n"
        + summary + "\n\n"
        + "IMPORTANT KEYWORDS\n"
        + ", ".join(keywords)
    )

    return content.encode("utf-8")


# ---------------- SUMMARY HISTORY ----------------

if "summary_history" not in st.session_state:
    st.session_state.summary_history = []


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("📚 SmartNotes")

    st.write("Your AI-powered study companion.")

    st.divider()

    page = st.radio(
        "Navigation",
        ["Home", "Summary History", "About Project"]
    )

    st.divider()


# ---------------- HOME PAGE ----------------

if page == "Home":

    st.title("Welcome to SmartNotes ✨")

    st.write(
        "Turn lengthy lecture notes and educational PDFs "
        "into shorter, easier-to-understand study notes."
    )

    st.divider()

    st.subheader("Create Your Summary")

    input_type = st.radio(
        "Choose your input method",
        ["Paste Text", "Upload PDF"],
        horizontal=True
    )

    original_text = ""

    if input_type == "Paste Text":

        original_text = st.text_area(
            "Enter your lecture notes",
            height=250,
            placeholder="Paste your notes here..."
        )

    else:

        uploaded_pdfs = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True
        )

        if uploaded_pdfs:

            for pdf in uploaded_pdfs:

                pdf_text = extract_text_from_pdf(pdf)

                if pdf_text:
                    original_text += pdf_text + "\n"

    st.write("### Summary Settings")

    summary_length = st.selectbox(
        "Choose summary length",
        ["Short", "Medium", "Detailed"],
        index=1
    )

    if st.button("✨ Generate Summary", use_container_width=True):

        if not original_text.strip():

            st.warning("Please enter text or upload a readable PDF.")

        else:

            with st.spinner("Analyzing your notes..."):

                summary = summarize_text(
                    original_text,
                    summary_length
                )

                keywords = extract_keywords(
                    original_text,
                    number=10
                )

                statistics = get_document_statistics(
                    original_text,
                    summary
                )

                record = {
                    "date": datetime.now().strftime("%d-%m-%Y %I:%M %p"),
                    "length": summary_length,
                    "summary": summary,
                    "keywords": keywords
                }

                st.session_state.summary_history.append(record)

                st.session_state.current_result = {
                    "original_text": original_text,
                    "summary": summary,
                    "keywords": keywords,
                    "statistics": statistics
                }

    # Display generated results

    if "current_result" in st.session_state:

        result = st.session_state.current_result

        st.divider()

        st.header("Your Generated Summary")

        st.write(result["summary"])

        st.subheader("🔑 Important Keywords")

        st.write(" • ".join(result["keywords"]))

        st.subheader("📊 Document Statistics")

        stats = result["statistics"]

        col1, col2, col3 = st.columns(3)

        col1.metric("Original Words", stats["Original Words"])
        col2.metric("Summary Words", stats["Summary Words"])
        col3.metric("Text Reduction", str(stats["Text Reduction"]) + "%")

        col4, col5 = st.columns(2)

        col4.metric(
            "Original Reading Time",
            str(stats["Original Reading Time"]) + " min"
        )

        col5.metric(
            "Summary Reading Time",
            str(stats["Summary Reading Time"]) + " min"
        )

        st.divider()

        st.subheader("📥 Download Your Summary")

        pdf_data = generate_pdf_report(
            result["original_text"],
            result["summary"],
            result["keywords"]
        )

        txt_data = generate_txt_report(
            result["summary"],
            result["keywords"]
        )

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download PDF",
                data=pdf_data,
                file_name="SmartNotes_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        with col2:

            st.download_button(
                "Download TXT",
                data=txt_data,
                file_name="SmartNotes_Summary.txt",
                mime="text/plain",
                use_container_width=True
            )

        st.divider()

        st.subheader("📈 Summary Evaluation")

        reference = st.text_area(
            "Paste your own reference summary to evaluate the generated summary"
        )

        if st.button("Evaluate Summary"):

            if reference.strip():

                evaluation = evaluate_summary(
                    result["summary"],
                    reference
                )

                for metric, scores in evaluation.items():

                    st.write("**" + metric + "**")

                    st.write(
                        "Precision:", scores["Precision"], "%",
                        "| Recall:", scores["Recall"], "%",
                        "| F1 Score:", scores["F1 Score"], "%"
                    )

            else:

                st.warning("Please enter a reference summary first.")


# ---------------- HISTORY PAGE ----------------

elif page == "Summary History":

    st.title("🕒 Summary History")

    history = st.session_state.summary_history

    if history:

        for index, record in enumerate(reversed(history), 1):

            with st.expander(
                f"Summary {index} - {record['date']}"
            ):

                st.write("**Summary Length:**", record["length"])

                st.write(record["summary"])

                st.write("**Keywords:**", ", ".join(record["keywords"]))

        if st.button("Clear History"):

            st.session_state.summary_history = []

            st.rerun()

    else:

        st.info("Your generated summaries will appear here.")

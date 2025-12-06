import io
import base64
import re
from typing import Tuple, List

import pandas as pd
import streamlit as st

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

from chatbot import chatbot_sidebar
from backend.graph_core import run_final_report_from_components


# -------------------------
# Page setup
# -------------------------
st.session_state["page_name"] = "Report"
st.title("📑 Final Report")


# -------------------------
# Helpers
# -------------------------
def _get_active_dataset() -> Tuple[str, pd.DataFrame]:
    """
    Return (dataset_name, df) using the prepared dataset if available,
    otherwise the original uploaded dataset.
    """
    if "dataset" not in st.session_state or "uploaded_filename" not in st.session_state:
        raise KeyError("dataset or uploaded_filename missing from session_state")

    base_df = st.session_state["dataset"]
    df = st.session_state.get("prepared_dataset", base_df)

    if not isinstance(df, pd.DataFrame):
        df = base_df

    dataset_name = st.session_state["uploaded_filename"].rsplit(".", 1)[0]
    return dataset_name, df


def _add_markdown_like_text(
    text: str,
    elements: List,
    body_style: ParagraphStyle,
    h2_style: ParagraphStyle,
    h3_style: ParagraphStyle,
) -> None:
    """
    Render a simple markdown-like text block into ReportLab paragraphs.

    Rules:
    - Lines starting with '#', '##', '###' become headings.
    - Lines starting with '- ' or '* ' become bullet points ('•').
    - '**bold**' becomes <b>bold</b>.
    - Remaining '*' characters are stripped so they don't appear as raw markdown.
    """
    if not text:
        return

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    for raw in lines:
        line = raw.rstrip()
        if not line:
            elements.append(Spacer(1, 4))
            continue

        style: ParagraphStyle = body_style

        # Headings
        if line.startswith("### "):
            style = h3_style
            line = line[4:].strip()
        elif line.startswith("## "):
            style = h2_style
            line = line[3:].strip()
        elif line.startswith("# "):
            style = h2_style
            line = line[2:].strip()

        # Bullets
        bullet_prefix = ""
        stripped = line.lstrip()
        if stripped.startswith("- ") or stripped.startswith("* "):
            bullet_prefix = "• "
            line = stripped[2:].strip()

        # Bold: **text** → <b>text</b>
        line_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)

        # Remove leftover single '*' that might remain from markdown emphasis
        line_html = line_html.replace("*", "")

        elements.append(Paragraph(bullet_prefix + line_html, style))
        elements.append(Spacer(1, 4))


def generate_pdf_report(dataset_name: str, df: pd.DataFrame) -> bytes:
    """
    Build a PDF report with 5 sections:

      1) Dataset Overview (+ charts from Visualization)
      2) Visualization Agent Summary
      3) Modeling Results (classical ML)
      4) Modeling AI Explanation
      5) Final Report (AI-generated)
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    body = styles["BodyText"]

    h2 = ParagraphStyle(
        "Heading2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        spaceAfter=6,
    )
    h3 = ParagraphStyle(
        "Heading3",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=12,
        spaceAfter=4,
    )

    elements: List = []

    # -------------------------
    # Title
    # -------------------------
    elements.append(Paragraph(f"{dataset_name} – Mini-Analyze Report", title_style))
    elements.append(Spacer(1, 12))

    # -------------------------
    # 1. Dataset Overview
    # -------------------------
    elements.append(Paragraph("Dataset Overview", h2))
    elements.append(Spacer(1, 6))

    n_rows, n_cols = df.shape
    missing = int(df.isna().sum().sum())
    overview_table_data = [
        ["Rows", f"{n_rows:,}"],
        ["Columns", f"{n_cols}"],
        ["Missing values", f"{missing:,}"],
    ]
    overview_table = Table(overview_table_data, hAlign="LEFT")
    overview_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ]
        )
    )
    elements.append(overview_table)
    elements.append(Spacer(1, 10))

    # Visualization charts captured from Visualization page
    elements.append(Paragraph("Visualization Charts", h3))
    elements.append(Spacer(1, 4))

    viz_images = st.session_state.get("viz_images", [])
    if viz_images:
        for item in viz_images:
            title = item.get("title", "Chart")
            data_uri = item.get("data_uri")
            if not data_uri:
                continue

            # Decode data URI to raw bytes
            if data_uri.startswith("data:image"):
                try:
                    _, b64data = data_uri.split(",", 1)
                except ValueError:
                    b64data = data_uri
            else:
                b64data = data_uri

            try:
                img_bytes = base64.b64decode(b64data)
                img_buffer = io.BytesIO(img_bytes)
                elements.append(Paragraph(title, h3))
                elements.append(Spacer(1, 4))
                img = Image(img_buffer)
                max_width = 400
                try:
                    if img.imageWidth and img.imageHeight:
                        scale = max_width / float(img.imageWidth)
                        img.drawWidth = max_width
                        img.drawHeight = img.imageHeight * scale
                except Exception:
                    img.drawWidth = max_width
                elements.append(img)
                elements.append(Spacer(1, 10))
            except Exception:
                # If decoding fails, just skip this chart
                continue
    else:
        elements.append(
            Paragraph(
                "No charts were captured from the Visualization page. "
                "Generate charts there to include them here.",
                body,
            )
        )
        elements.append(Spacer(1, 8))

    # -------------------------
    # 2. Visualization Agent Summary
    # -------------------------
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Visualization Agent Summary", h2))
    elements.append(Spacer(1, 6))

    viz_summary = st.session_state.get("agent_viz_report")
    if viz_summary:
        _add_markdown_like_text(viz_summary, elements, body, h2, h3)
    else:
        elements.append(
            Paragraph(
                "No visualization agent summary found. "
                "Go to the Data Visualization page and click "
                "'Generate Agent Summary Report' to create one.",
                body,
            )
        )
        elements.append(Spacer(1, 8))

    # -------------------------
    # 3. Modeling Results
    # -------------------------
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Modeling Results (from classical ML models)", h2))
    elements.append(Spacer(1, 6))

    best_model_name = st.session_state.get("best_model_name")
    best_score = st.session_state.get("best_score")
    problem_type = st.session_state.get("problem_type")
    best_metric_label = st.session_state.get("best_metric_label")

    if best_model_name is not None and best_score is not None and problem_type is not None:
        metric_label = best_metric_label or "Score"
        if not best_metric_label:
            if problem_type == "classification":
                metric_label = "Primary metric (e.g., accuracy or F1)"
            elif problem_type == "regression":
                metric_label = "Primary metric (e.g., R² or MSE)"

        try:
            score_value = float(best_score)
            score_str = f"{score_value:.4f}"
        except Exception:
            score_str = str(best_score)

        model_table_data = [
            ["Best model", best_model_name],
            ["Problem type", problem_type],
            [metric_label, score_str],
        ]
        model_table = Table(model_table_data, hAlign="LEFT")
        model_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ]
            )
        )
        elements.append(model_table)
        elements.append(Spacer(1, 8))
    else:
        elements.append(
            Paragraph(
                "No completed modeling results found. "
                "Train a model on the 'Modeling & Evaluation' page to populate this section.",
                body,
            )
        )
        elements.append(Spacer(1, 8))

    modeling_summary = st.session_state.get("modeling_result_summary")
    if modeling_summary:
        _add_markdown_like_text(modeling_summary, elements, body, h2, h3)

    # -------------------------
    # 4. Modeling AI Explanation
    # -------------------------
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Modeling AI Explanation", h2))
    elements.append(Spacer(1, 6))

    modeling_eval = st.session_state.get("modeling_ai_evaluation")
    modeling_expl = st.session_state.get("modeling_error_explanation")

    if modeling_eval:
        _add_markdown_like_text(modeling_eval, elements, body, h2, h3)
    elif modeling_expl:
        _add_markdown_like_text(modeling_expl, elements, body, h2, h3)
    else:
        elements.append(
            Paragraph(
                "No AI-based modeling explanation is recorded. "
                "Train a model on the 'Modeling & Evaluation' page to generate "
                "an AI evaluation, or trigger an error to capture an AI error explanation.",
                body,
            )
        )
        elements.append(Spacer(1, 8))

    # -------------------------
    # 5. Final Report (AI-generated narrative)
    # -------------------------
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Final Report", h2))
    elements.append(Spacer(1, 6))

    final_agent_report = st.session_state.get("agentic_final_report")
    if final_agent_report:
        _add_markdown_like_text(final_agent_report, elements, body, h2, h3)
    else:
        elements.append(
            Paragraph(
                "The full AI-generated narrative has not been created yet. "
                "Use the 'Generate Final Report' section in the app to run the analysis "
                "and populate this section.",
                body,
            )
        )
        elements.append(Spacer(1, 8))

    # Build PDF
    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


# -------------------------
# Main page logic
# -------------------------
if "dataset" not in st.session_state or "uploaded_filename" not in st.session_state:
    st.warning("⚠️ Please upload a dataset first on the Upload & Schema page.")
    chatbot_sidebar()
    st.stop()

dataset_name, df_for_report = _get_active_dataset()

st.markdown(
    "This page combines analysis outputs and modeling results into a single final report. "
    "You can also generate an AI-powered narrative summary based on your dataset."
)

# -------------------------
# 1. Visualization Agent Summary (preview)
# -------------------------
st.markdown("### 1. Visualization Agent Summary")
viz_summary = st.session_state.get("agent_viz_report")
if viz_summary:
    st.markdown(viz_summary)
else:
    st.info(
        "No visualization agent summary found. "
        "Go to the **Data Visualization** page and click "
        "**Generate Agent Summary Report** to create one."
    )

# -------------------------
# 2. Modeling Results & AI Explanation (preview)
# -------------------------
st.markdown("---")
st.markdown("### 2. Modeling Results & AI Explanation")

best_model_name = st.session_state.get("best_model_name")
best_score = st.session_state.get("best_score")
problem_type = st.session_state.get("problem_type")
best_metric_label = st.session_state.get("best_metric_label")

if best_model_name is not None and best_score is not None and problem_type is not None:
    st.write(f"**Best model**: {best_model_name}")
    try:
        display_score = f"{float(best_score):.4f}"
    except Exception:
        display_score = str(best_score)
    label = best_metric_label or "Score"
    st.write(f"**{label}**: {display_score}")
    st.write(f"**Problem type**: {problem_type}")

    if st.session_state.get("modeling_result_summary"):
        st.markdown(st.session_state["modeling_result_summary"])
else:
    st.info(
        "No completed modeling results found. "
        "Train a model on the **Modeling & Evaluation** page first."
    )

modeling_eval = st.session_state.get("modeling_ai_evaluation")
modeling_expl = st.session_state.get("modeling_error_explanation")
if modeling_eval:
    st.markdown("#### AI Evaluation of Model")
    st.markdown(modeling_eval)
elif modeling_expl:
    st.markdown("#### AI Explanation of Modeling Error")
    st.markdown(modeling_expl)

# -------------------------
# 3. Generate AI-powered Final Report
# -------------------------
st.markdown("---")
st.markdown("### 3. Generate Final Report")

with st.expander("Generate a complete final report", expanded=True):
    target_col = st.session_state.get("target_col")
    problem_type = st.session_state.get("problem_type")
    user_message = st.session_state.get(
        "final_report_user_message",
        "Provide a clear and well-structured narrative for this analysis.",
    )

    st.write("The final report agent will use:")
    if target_col:
        st.write(f"- Target column: `{target_col}`")
    else:
        st.write("- Target column: _not set (the system will infer the structure)._")
    if problem_type:
        st.write(f"- Problem type: `{problem_type}`")
    else:
        st.write("- Problem type: _defaulting to classification_.")
    st.write(f"- User goal: {user_message}")

    if st.button("🚀 Generate Final Report", type="primary"):
        with st.spinner("Generating final report..."):
            task_type = problem_type or "classification"
            evaluation_text = modeling_eval or modeling_expl

            final_report_text = run_final_report_from_components(
                df_for_report,
                user_message=user_message,
                task_type=task_type,
                target=target_col,
                viz_summary=st.session_state.get("agent_viz_report"),
                modeling_summary=st.session_state.get("modeling_result_summary"),
                evaluation_text=evaluation_text,
                best_model_name=best_model_name,
                primary_metric_name=best_metric_label,
                primary_metric_value=best_score,
            )

            st.session_state["agentic_final_report"] = final_report_text

        st.success("✅ Final report has been generated and cached for download.")

agentic_final_report = st.session_state.get("agentic_final_report")
if agentic_final_report:
    st.markdown("#### Final Report Preview")
    st.markdown(agentic_final_report)
else:
    st.info(
        "No final narrative generated yet. "
        "Use the button above to create an AI-powered final report."
    )

# -------------------------
# 4. Download Final Report (PDF only)
# -------------------------
st.markdown("---")
st.markdown("### 4. Download Final Report (PDF)")

pdf_bytes = generate_pdf_report(dataset_name, df_for_report)

st.download_button(
    label="📥 Download Final Report (PDF)",
    data=pdf_bytes,
    file_name=f"{dataset_name}_mini_analyze_report.pdf",
    mime="application/pdf",
)

# Chatbot sidebar at the end
chatbot_sidebar()

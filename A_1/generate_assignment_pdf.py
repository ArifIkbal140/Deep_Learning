from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
FEATURE_DIR = OUTPUT_DIR / "features"
PDF_PATH = ROOT / "A1_Assignment_Report.pdf"


def para(text, style):
    return Paragraph(str(text).replace("&", "&amp;"), style)


def dataframe_table(df, widths=None, font_size=8):
    rows = [list(df.columns)] + df.astype(str).values.tolist()
    table = Table(rows, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d1d5db")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def fit_image(path, max_width=7.1 * inch, max_height=4.6 * inch):
    img = Image(str(path))
    scale = min(max_width / img.imageWidth, max_height / img.imageHeight)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    return img


def add_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6b7280"))
    canvas.drawRightString(A4[0] - 0.55 * inch, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def main():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            leading=24,
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading1"],
            fontSize=14,
            leading=17,
            spaceBefore=12,
            spaceAfter=8,
            textColor=colors.HexColor("#111827"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["BodyText"],
            fontSize=8,
            leading=10,
            alignment=TA_LEFT,
        )
    )

    image_list = pd.read_csv(OUTPUT_DIR / "image_list.csv")
    dataset_summary = pd.read_csv(OUTPUT_DIR / "dataset_summary.csv")
    predictions = pd.read_csv(OUTPUT_DIR / "top1_top5_predictions.csv")
    plot_summary = pd.read_csv(OUTPUT_DIR / "reduction_plot_summary.csv")

    story = []
    story.append(para("Assignment 1 Report", styles["TitleCenter"]))
    story.append(para("Face and Flower Image Classification and Feature Visualization", styles["Heading2"]))
    story.append(
        para(
            "This report summarizes the execution of the A_1 notebook using local face and flower image folders. "
            "Ten ImageNet pre-trained Keras models were used for top-1/top-5 prediction, feature extraction, and "
            "two-dimensional visualization.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.12 * inch))

    overview = pd.DataFrame(
        [
            ["Total images", len(image_list)],
            ["Dataset groups", dataset_summary["dataset_type"].nunique()],
            ["Classes", dataset_summary["class_name"].nunique()],
            ["Models evaluated", predictions["model"].nunique()],
            ["Prediction rows", len(predictions)],
            ["Feature CSV files", len(list(FEATURE_DIR.glob("*.csv")))],
            ["Visualization plots", len(list(PLOT_DIR.glob("*.png")))],
        ],
        columns=["Metric", "Value"],
    )
    story.append(para("Execution Overview", styles["Section"]))
    story.append(dataframe_table(overview, widths=[2.8 * inch, 1.5 * inch], font_size=9))

    story.append(para("Dataset Summary", styles["Section"]))
    story.append(dataframe_table(dataset_summary, widths=[1.3 * inch, 2.0 * inch, 1.1 * inch], font_size=9))

    story.append(para("Models and Methodology", styles["Section"]))
    model_names = sorted(predictions["model"].unique())
    story.append(
        para(
            "Models: " + ", ".join(model_names) + ". Each image was resized to the required model input size, "
            "preprocessed with the corresponding Keras application preprocessing function, and evaluated with "
            "ImageNet weights. For feature extraction, the classification head was removed and average-pooled "
            "deep features were saved as CSV files.",
            styles["BodyText"],
        )
    )

    pred_summary = (
        predictions.groupby(["model", "dataset_type"])
        .agg(images=("image_path", "count"), avg_top1_confidence=("top1_confidence", "mean"))
        .reset_index()
    )
    pred_summary["avg_top1_confidence"] = pred_summary["avg_top1_confidence"].map(lambda x: f"{x:.4f}")
    story.append(para("Prediction Summary", styles["Section"]))
    story.append(dataframe_table(pred_summary, widths=[1.25 * inch, 1.0 * inch, 0.75 * inch, 1.35 * inch], font_size=8))

    story.append(PageBreak())
    story.append(para("Sample Top-1 / Top-5 Predictions", styles["Section"]))
    sample_predictions = predictions[
        ["model", "dataset_type", "true_class", "top1_prediction", "top1_confidence", "top5_predictions"]
    ].head(12)
    sample_predictions["top1_confidence"] = sample_predictions["top1_confidence"].map(lambda x: f"{x:.4f}")
    story.append(
        dataframe_table(
            sample_predictions,
            widths=[0.75 * inch, 0.65 * inch, 0.65 * inch, 0.9 * inch, 0.75 * inch, 3.2 * inch],
            font_size=6,
        )
    )

    feature_rows = []
    for csv_path in sorted(FEATURE_DIR.glob("*.csv")):
        df = pd.read_csv(csv_path, nrows=1)
        feature_rows.append([csv_path.name, len(pd.read_csv(csv_path, usecols=[0])), max(0, len(df.columns) - 3)])
    feature_df = pd.DataFrame(feature_rows, columns=["Feature file", "Images", "Feature dimensions"])
    story.append(para("Feature Files", styles["Section"]))
    story.append(dataframe_table(feature_df, widths=[3.1 * inch, 0.8 * inch, 1.2 * inch], font_size=8))

    story.append(PageBreak())
    story.append(para("Visualization Appendix", styles["Section"]))
    story.append(
        para(
            "The following pages include PCA, t-SNE, and UMAP-slot visualizations for face and flower feature spaces. "
            "In this local environment, UMAP generation used a stable fallback projection to avoid an umap-learn import hang.",
            styles["Small"],
        )
    )

    plot_paths = sorted(PLOT_DIR.glob("*.png"))
    for index, plot_path in enumerate(plot_paths, start=1):
        title = plot_path.stem.replace("_", " ")
        story.append(
            KeepTogether(
                [
                    para(f"{index}. {title}", styles["Heading3"]),
                    fit_image(plot_path),
                    Spacer(1, 0.12 * inch),
                ]
            )
        )
        if index % 2 == 0 and index != len(plot_paths):
            story.append(PageBreak())

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="A1 Assignment Report",
    )
    doc.build(story, onFirstPage=add_number, onLaterPages=add_number)
    print(PDF_PATH)


if __name__ == "__main__":
    main()

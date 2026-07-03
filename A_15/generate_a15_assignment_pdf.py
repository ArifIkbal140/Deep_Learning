from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
RESULT_DIR = ROOT / "compression_results"
PDF_PATH = ROOT / "A15_Assignment_Report.pdf"
FINAL_CSV = RESULT_DIR / "final_comparison_results.csv"


def p(text, style):
    return Paragraph(str(text).replace("&", "&amp;"), style)


def table(rows, widths=None, font_size=8):
    tbl = Table(rows, colWidths=widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d1d5db")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6b7280"))
    canvas.drawRightString(A4[0] - 0.55 * inch, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def yes_no(path):
    return "Available" if path.exists() else "Not generated"


def main():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            leading=24,
            spaceAfter=16,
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
        )
    )

    dataset_archive = WORKSPACE / ".keras" / "datasets" / "cifar-10-batches-py-target_archive"
    result_files = sorted(RESULT_DIR.glob("*")) if RESULT_DIR.exists() else []

    story = []
    story.append(p("Assignment 15 Report", styles["TitleCenter"]))
    story.append(p("CNN, Transfer Learning, Knowledge Distillation and Model Compression", styles["Heading2"]))
    story.append(
        p(
            "This report is prepared from the A_15 notebook. The notebook implements a full TensorFlow/Keras "
            "pipeline on CIFAR-10, comparing lightweight CNN training, ImageNet-based teacher models, "
            "knowledge distillation, pruning, and TFLite quantization.",
            styles["BodyText"],
        )
    )

    story.append(p("Notebook Overview", styles["Section"]))
    overview_rows = [
        ["Item", "Description"],
        ["Notebook", "A_15/a_15.ipynb"],
        ["Dataset", "CIFAR-10: 50,000 training images and 10,000 test images, 10 classes"],
        ["Framework", "TensorFlow / Keras"],
        ["Main output folder", "A_15/compression_results"],
        ["Final comparison CSV", yes_no(FINAL_CSV)],
        ["Local CIFAR-10 archive", yes_no(dataset_archive)],
    ]
    story.append(table(overview_rows, widths=[1.8 * inch, 5.0 * inch], font_size=9))

    story.append(p("Dataset and Split", styles["Section"]))
    story.append(
        p(
            "The notebook loads CIFAR-10 using keras.datasets.cifar10.load_data(). Labels are squeezed into "
            "one-dimensional arrays. The final 5,000 training images are used as validation data, leaving "
            "45,000 images for training. The test set contains 10,000 images.",
            styles["BodyText"],
        )
    )
    split_rows = [
        ["Split", "Images", "Purpose"],
        ["Training", "45,000", "Model optimization"],
        ["Validation", "5,000", "Validation during training"],
        ["Test", "10,000", "Final accuracy, precision, recall, F1, and inference timing"],
    ]
    story.append(table(split_rows, widths=[1.4 * inch, 1.2 * inch, 4.2 * inch], font_size=9))

    story.append(p("Models Used", styles["Section"]))
    model_rows = [
        ["Model", "Role", "Notes"],
        ["Lightweight CNN", "Student from scratch", "Conv2D + BatchNorm + pooling + dense classifier"],
        ["ResNet50", "Teacher", "ImageNet pretrained backbone with CIFAR-10 classification head"],
        ["DenseNet121", "Teacher", "ImageNet pretrained backbone with CIFAR-10 classification head"],
        ["Student KD from ResNet50", "Distilled student", "Learns from ResNet50 soft targets"],
        ["Student KD from DenseNet121", "Distilled student", "Learns from DenseNet121 soft targets"],
    ]
    story.append(table(model_rows, widths=[1.8 * inch, 1.6 * inch, 3.4 * inch], font_size=8))

    story.append(p("Training Configuration", styles["Section"]))
    config_rows = [
        ["Parameter", "Value"],
        ["Batch size", "128"],
        ["Student scratch epochs", "10"],
        ["Teacher head training epochs", "5"],
        ["Teacher fine-tuning epochs", "5"],
        ["Distillation epochs", "10"],
        ["Distillation temperature", "4.0"],
        ["Hard-label loss weight alpha", "0.3"],
        ["Pruning sparsity", "50%"],
    ]
    story.append(table(config_rows, widths=[2.5 * inch, 1.5 * inch], font_size=9))

    story.append(PageBreak())
    story.append(p("Knowledge Distillation", styles["Section"]))
    story.append(
        p(
            "The notebook defines a custom Keras Distiller class. During each training step, the teacher model "
            "produces logits with training disabled. The student is optimized using a weighted combination of "
            "hard-label sparse categorical cross-entropy and KL divergence between softened teacher and student "
            "probability distributions. Temperature scaling is applied to both logits and the distillation loss "
            "is multiplied by temperature squared.",
            styles["BodyText"],
        )
    )

    story.append(p("Compression Methods", styles["Section"]))
    compression_rows = [
        ["Method", "Implementation", "Purpose"],
        ["Magnitude pruning", "Weights with the smallest absolute values are set to zero", "Reduce effective parameter count"],
        ["Dynamic range TFLite quantization", "TFLiteConverter with tf.lite.Optimize.DEFAULT", "Reduce deployment model size"],
        ["Pruned + quantized", "Pruning followed by TFLite quantization", "Combine sparsity and compact deployment"],
        ["Gzip weight compression", "Saved Keras weights are gzip-compressed", "Measure storage compression behavior"],
    ]
    story.append(table(compression_rows, widths=[1.5 * inch, 3.2 * inch, 2.1 * inch], font_size=8))

    story.append(p("Evaluation Metrics", styles["Section"]))
    metric_rows = [
        ["Metric", "Description"],
        ["Accuracy", "Overall classification accuracy on CIFAR-10 test set"],
        ["Precision / Recall / F1-score", "Macro-averaged classification metrics"],
        ["Model size MB", "Saved weight or TFLite model size"],
        ["Compressed/deploy size MB", "Gzipped weight size or TFLite deploy size"],
        ["Total and nonzero parameters", "Parameter count before and after pruning"],
        ["Inference ms/image", "Average single-image inference time"],
        ["Compression ratio", "Original size divided by compressed/deploy size"],
        ["Accuracy retention", "Variant accuracy compared with original model accuracy"],
    ]
    story.append(table(metric_rows, widths=[2.0 * inch, 4.8 * inch], font_size=8))

    story.append(p("Expected Output Files", styles["Section"]))
    expected_rows = [
        ["Output", "Purpose"],
        ["final_comparison_results.csv", "Main table comparing original, quantized, pruned, and pruned+quantized variants"],
        ["*.weights.h5", "Saved Keras model weights"],
        ["*.weights.h5.gz", "Gzip-compressed Keras model weights"],
        ["*_quantized.tflite", "Quantized TFLite deployment models"],
        ["*_float32.tflite", "Float32 TFLite deployment models when generated"],
    ]
    story.append(table(expected_rows, widths=[2.4 * inch, 4.4 * inch], font_size=8))

    story.append(p("Current Output Status", styles["Section"]))
    if result_files:
        status_rows = [["File", "Size bytes"]]
        for file_path in result_files:
            if file_path.is_file():
                status_rows.append([file_path.name, str(file_path.stat().st_size)])
        if len(status_rows) == 1:
            status_rows.append(["No files", "0"])
    else:
        status_rows = [["Status", "Details"], ["No result files", "A_15/compression_results is currently empty"]]
    story.append(table(status_rows, widths=[3.8 * inch, 2.0 * inch], font_size=8))

    story.append(
        p(
            "Note: The CIFAR-10 dataset is available locally, but the full A_15 training and compression run is "
            "computationally heavy on CPU because it trains/fine-tunes multiple neural networks and converts "
            "multiple models. This PDF documents the assignment pipeline and output expectations from the notebook.",
            styles["BodyText"],
        )
    )

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="A15 Assignment Report",
    )
    doc.build(story, onFirstPage=page_number, onLaterPages=page_number)
    print(PDF_PATH)


if __name__ == "__main__":
    main()

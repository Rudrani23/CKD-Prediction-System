from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime

def generate_combined_pdf(name, symptoms, lab_data, result):
    file_name = f"reports/{name}_CKD_Report.pdf"
    doc = SimpleDocTemplate(file_name)
    styles = getSampleStyleSheet()

    content = []

    # Title
    content.append(Paragraph("Kidney Health Comprehensive Report", styles['Title']))
    content.append(Spacer(1, 12))

    # Date
    content.append(Paragraph(f"Date: {datetime.now().strftime('%d-%m-%Y')}", styles['Normal']))
    content.append(Spacer(1, 12))

    # Patient Name
    content.append(Paragraph(f"Patient Name: {name}", styles['Heading2']))
    content.append(Spacer(1, 12))

    # Symptoms
    content.append(Paragraph("Symptoms:", styles['Heading2']))
    if symptoms:
        for s in symptoms:
            content.append(Paragraph(f"- {s}", styles['Normal']))
    else:
        content.append(Paragraph("No symptoms selected", styles['Normal']))

    content.append(Spacer(1, 12))

    # Lab Data
    content.append(Paragraph("Lab Test Values:", styles['Heading2']))
    for k, v in lab_data.items():
        content.append(Paragraph(f"{k}: {v}", styles['Normal']))

    content.append(Spacer(1, 12))

    # Result
    content.append(Paragraph("Final Risk Assessment:", styles['Heading2']))
    content.append(Paragraph(result, styles['Normal']))

    content.append(Spacer(1, 12))

    # Disclaimer
    content.append(Paragraph(
        "Note: This is an AI-based screening report. Please consult a doctor.",
        styles['Italic']
    ))

    doc.build(content)

    return file_name
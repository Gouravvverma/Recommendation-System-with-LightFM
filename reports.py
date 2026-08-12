import os
import datetime
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from utils import get_logger

logger = get_logger("reports")

def clean_text_for_pdf(text: str) -> str:
    """Cleans text of non-ASCII characters to avoid ReportLab encoding issues."""
    if not isinstance(text, str):
        return str(text)
    return text.encode('ascii', errors='ignore').decode('ascii')

def generate_pdf_report(
    user_id: int,
    model_name: str,
    recommendations_df: pd.DataFrame,
    output_path: str
) -> str:
    """
    Generates a professionally styled PDF recommendation report for a user.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. Create Document Template
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    
    # Custom color palette (sleek blue/dark theme)
    primary_color = colors.HexColor("#0f172a") # Deep Slate
    secondary_color = colors.HexColor("#0077b6") # Royal Blue
    accent_color = colors.HexColor("#00b4d8") # Teal
    neutral_light = colors.HexColor("#f8fafc") # Off-white
    text_dark = colors.HexColor("#334155")
    
    # 2. Define Paragraph Styles
    title_style = ParagraphStyle(
        name="TitleStyle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=22,
        textColor=primary_color,
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        name="SubTitleStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=secondary_color,
        spaceAfter=25
    )
    
    header_style = ParagraphStyle(
        name="HeaderStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        textColor=colors.white,
        alignment=1 # Centered
    )
    
    cell_style = ParagraphStyle(
        name="CellStyle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=text_dark,
        leading=12
    )
    
    reason_style = ParagraphStyle(
        name="ReasonStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        textColor=colors.HexColor("#475569"),
        leading=10
    )
    
    story = []
    
    # 3. Add Header Section
    story.append(Paragraph("HYBRID RECOMMENDATION ENGINE", title_style))
    story.append(Paragraph(f"Personalized Recommendations Report for User ID: <b>{user_id}</b>", subtitle_style))
    
    # Metadata Block
    date_str = datetime.datetime.now().strftime("%B %d, %Y - %H:%M")
    meta_data = [
        [Paragraph(f"<b>Generated On:</b> {clean_text_for_pdf(date_str)}", cell_style),
         Paragraph(f"<b>Engine Model:</b> {clean_text_for_pdf(model_name)}", cell_style)],
        [Paragraph(f"<b>Top Recommended Items:</b> {len(recommendations_df)} Items", cell_style),
         Paragraph("<b>Dataset:</b> MovieLens Latest-Small", cell_style)]
    ]
    meta_table = Table(meta_data, colWidths=[260, 260])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), neutral_light),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#e2e8f0")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#f1f5f9")),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
    ]))
    
    story.append(meta_table)
    story.append(Spacer(1, 20))
    story.append(Paragraph("<b>Top Movies Recommended for You:</b>", styles["Heading3"]))
    story.append(Spacer(1, 10))
    
    # 4. Recommendations Table
    # Table headers
    headers = [
        Paragraph("<b>Rank</b>", header_style),
        Paragraph("<b>Movie Title</b>", header_style),
        Paragraph("<b>Genres</b>", header_style),
        Paragraph("<b>Confidence Score</b>", header_style),
        Paragraph("<b>Why Recommended?</b>", header_style)
    ]
    
    table_data = [headers]
    
    # Populate rows
    for _, row in recommendations_df.iterrows():
        rank = str(row["Rank"])
        title = clean_text_for_pdf(row["title"])
        genres = clean_text_for_pdf(row["genres"].replace("|", ", "))
        score_val = row["score"]
        
        # Map raw score to confidence percentage if not already mapped
        if score_val < 1.0:
            score = f"{score_val:.4f}"
        else:
            score = f"{score_val:.1f}%"
            
        reason = clean_text_for_pdf(row["reason"])
        
        table_data.append([
            Paragraph(f"<font color='{secondary_color.hexval()}'><b>{rank}</b></font>", cell_style),
            Paragraph(f"<b>{title}</b>", cell_style),
            Paragraph(genres, cell_style),
            Paragraph(score, cell_style),
            Paragraph(reason, reason_style)
        ])
        
    # Column widths (Total available printable width is 612 - 80 = 532)
    # Rank: 40, Title: 140, Genres: 100, Score: 80, Reason: 172
    rec_table = Table(table_data, colWidths=[40, 140, 100, 80, 172])
    
    rec_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('ALIGN', (0,0), (-1,0), 'CENTER'),
        ('BOTTOMPADDING', (0,0), (-1,0), 8),
        ('TOPPADDING', (0,0), (-1,0), 8),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('BOX', (0,0), (-1,-1), 1, primary_color),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, neutral_light]),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,1), (-1,-1), 6),
        ('BOTTOMPADDING', (0,1), (-1,-1), 6),
    ]))
    
    story.append(rec_table)
    story.append(Spacer(1, 30))
    
    # 5. Footer Notice
    footer_text = "Disclaimer: Recommendations are generated based on mathematical modeling of your historical interaction data."
    story.append(Paragraph(f"<font size='7' color='#64748b'>{footer_text}</font>", cell_style))
    
    # Build Document
    doc.build(story)
    logger.info(f"Generated PDF recommendation report at {output_path}")
    return output_path

def export_history_to_csv(
    user_id: int,
    model_name: str,
    recommendations_df: pd.DataFrame,
    output_dir: str = "models"
) -> str:
    """
    Saves the generated recommendations to a persistent CSV history log.
    """
    os.makedirs(output_dir, exist_ok=True)
    history_path = os.path.join(output_dir, "recommendation_history.csv")
    
    # Create the log row
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    rows = []
    for _, row in recommendations_df.iterrows():
        rows.append({
            "timestamp": timestamp,
            "userId": user_id,
            "modelUsed": model_name,
            "rank": row["Rank"],
            "movieId": row["movieId"],
            "title": row["title"],
            "genres": row["genres"],
            "score": row["score"]
        })
        
    log_df = pd.DataFrame(rows)
    
    # Append if exists, else create new
    if os.path.exists(history_path):
        log_df.to_csv(history_path, mode='a', header=False, index=False)
    else:
        log_df.to_csv(history_path, mode='w', header=True, index=False)
        
    logger.info(f"Appended recommendation history to {history_path}")
    return history_path

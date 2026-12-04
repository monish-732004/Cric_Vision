"""Generate PDF coaching reports."""
from __future__ import annotations
import io
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Creates a PDF coaching report from similarity and recommendation data."""

    def generate(
        self,
        student_name: str,
        pro_name: str,
        action_type: str,
        similarity_result: dict,
        recommendations: dict,
    ) -> bytes:
        """
        Returns PDF bytes. Falls back to plain-text bytes if reportlab unavailable.
        """
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib import colors
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import cm
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            return self._pdf_with_reportlab(student_name, pro_name, action_type, similarity_result, recommendations)
        except ImportError:
            return self._plain_text_report(student_name, pro_name, action_type, similarity_result, recommendations)

    def _plain_text_report(self, student_name, pro_name, action_type, sim, recs) -> bytes:
        lines = [
            f"CricVision Coaching Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"Student: {student_name}  |  Compared to: {pro_name}  |  Action: {action_type.title()}",
            "=" * 60,
            f"Overall Similarity: {sim.get('overall_score', 0):.1f}%",
            f"Verdict: {recs.get('overall_verdict', '')}",
            "",
            "Phase Scores:",
        ]
        for phase, score in sim.get("phase_scores", {}).items():
            lines.append(f"  {phase}: {score:.1f}%")
        lines += ["", "Top Priority Drill:", f"  {recs.get('top_priority_drill', '')}",
                  "", "Adopt (improve these):", ]
        for item in recs.get("adopt", []):
            lines.append(f"  [{item['phase']} / {item['joint_group']}] {item['headline']}")
            lines.append(f"    {item['detail']}")
        return "\n".join(lines).encode("utf-8")

    def _pdf_with_reportlab(self, student_name, pro_name, action_type, sim, recs) -> bytes:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=2*cm, leftMargin=2*cm,
                                 topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph("CricVision Coaching Report", styles["Title"]))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph(f"<b>Student:</b> {student_name} &nbsp;&nbsp; <b>Pro:</b> {pro_name} &nbsp;&nbsp; <b>Action:</b> {action_type.title()}", styles["Normal"]))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
        story.append(Spacer(1, 0.5*cm))
        story.append(Paragraph(f"<b>Overall Similarity: {sim.get('overall_score', 0):.1f}%</b>  — {recs.get('overall_verdict', '')}", styles["Normal"]))
        story.append(Spacer(1, 0.5*cm))

        # Phase table
        phase_data = [["Phase", "Score"]] + [[k, f"{v:.1f}%"] for k, v in sim.get("phase_scores", {}).items()]
        t = Table(phase_data, colWidths=[10*cm, 5*cm])
        t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0B0F19")),
                                ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                                ("GRID", (0,0), (-1,-1), 0.5, colors.grey)]))
        story.append(t)
        story.append(Spacer(1, 0.5*cm))

        if recs.get("adopt"):
            story.append(Paragraph("<b>Recommendations (Adopt)</b>", styles["Heading2"]))
            for item in recs["adopt"][:5]:
                story.append(Paragraph(f"<b>{item['headline']}</b>", styles["Normal"]))
                story.append(Paragraph(item["detail"], styles["Normal"]))
                story.append(Spacer(1, 0.2*cm))

        doc.build(story)
        return buf.getvalue()

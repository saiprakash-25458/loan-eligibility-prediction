"""
Custom pure-Python PDF Generator for Loan Eligibility Prediction Project Report.
Uses native PDF 1.4 specifications with zero external dependencies.
Produces a multi-page, formatted technical report PDF.
"""

import os
import sys

class SimplePDF:
    def __init__(self, filename="Loan_Eligibility_Prediction_Project_Report.pdf"):
        self.filename = filename
        self.pages = []
        self.current_page_stream = []
        self.width = 595.28   # A4 width in points
        self.height = 841.89  # A4 height in points
        self.margin_x = 45
        self.margin_top = 50
        self.margin_bottom = 50
        self.cursor_y = self.height - self.margin_top

    def new_page(self):
        if self.current_page_stream:
            self.pages.append("".join(self.current_page_stream))
            self.current_page_stream = []
        self.cursor_y = self.height - self.margin_top
        # Page header / top accent line
        self.draw_rect(self.margin_x, self.height - 25, self.width - 2 * self.margin_x, 2, fill=(0.14, 0.38, 0.92))
        # Running header
        self.draw_text("Loan Eligibility Prediction Using Ensemble Classification Techniques", 
                       self.margin_x, self.height - 38, font="F3", size=8, color=(0.4, 0.45, 0.55))
        # Running footer
        page_num = len(self.pages) + 1
        footer_text = f"Page {page_num}"
        self.draw_text(footer_text, self.width - self.margin_x - 35, 30, font="F1", size=8.5, color=(0.4, 0.45, 0.55))
        self.draw_text("Department of Computer Science / Machine Learning Project Documentation", 
                       self.margin_x, 30, font="F1", size=8, color=(0.5, 0.55, 0.65))
        self.draw_line(self.margin_x, 42, self.width - self.margin_x, 42, color=(0.85, 0.88, 0.92), width=0.8)

    def check_space(self, needed_pt):
        if self.cursor_y - needed_pt < self.margin_bottom:
            self.new_page()

    def escape_text(self, text):
        return text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

    def draw_text(self, text, x, y, font="F1", size=10, color=(0.1, 0.1, 0.1)):
        r, g, b = color
        esc = self.escape_text(text)
        self.current_page_stream.append(
            f"q {r:.2f} {g:.2f} {b:.2f} rg BT /{font} {size} Tf {x:.2f} {y:.2f} Td ({esc}) Tj ET Q\n"
        )

    def draw_line(self, x1, y1, x2, y2, color=(0.8, 0.8, 0.8), width=1):
        r, g, b = color
        self.current_page_stream.append(
            f"q {r:.2f} {g:.2f} {b:.2f} RG {width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S Q\n"
        )

    def draw_rect(self, x, y, w, h, fill=None, stroke=None, line_width=1):
        cmds = ["q"]
        if fill:
            r, g, b = fill
            cmds.append(f"{r:.2f} {g:.2f} {b:.2f} rg")
        if stroke:
            r, g, b = stroke
            cmds.append(f"{r:.2f} {g:.2f} {b:.2f} RG {line_width:.2f} w")
        
        op = "re"
        if fill and stroke:
            op_end = "B"
        elif fill:
            op_end = "f"
        elif stroke:
            op_end = "S"
        else:
            op_end = "n"
            
        cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op_end} Q\n")
        self.current_page_stream.append(" ".join(cmds))

    def add_title(self, main_title, subtitle):
        self.check_space(110)
        # Header banner box
        banner_h = 85
        self.draw_rect(self.margin_x, self.cursor_y - banner_h, self.width - 2 * self.margin_x, banner_h,
                       fill=(0.94, 0.96, 1.0), stroke=(0.75, 0.85, 0.98), line_width=1)
        
        self.draw_text("TECHNICAL PROJECT REPORT & VIVA DEFENSE GUIDE", 
                       self.margin_x + 15, self.cursor_y - 20, font="F2", size=9, color=(0.14, 0.38, 0.92))
        
        # Word wrap main title
        words = main_title.split()
        line1 = " ".join(words[:6])
        line2 = " ".join(words[6:])
        self.draw_text(line1, self.margin_x + 15, self.cursor_y - 42, font="F2", size=14, color=(0.06, 0.15, 0.35))
        if line2:
            self.draw_text(line2, self.margin_x + 15, self.cursor_y - 58, font="F2", size=14, color=(0.06, 0.15, 0.35))
            
        self.draw_text(subtitle, self.margin_x + 15, self.cursor_y - 75, font="F1", size=9, color=(0.35, 0.4, 0.5))
        self.cursor_y -= (banner_h + 18)

    def add_heading(self, text, level=1):
        if level == 1:
            self.check_space(42)
            self.cursor_y -= 14
            self.draw_rect(self.margin_x, self.cursor_y - 3, 4, 15, fill=(0.14, 0.38, 0.92))
            self.draw_text(text, self.margin_x + 10, self.cursor_y, font="F2", size=12.5, color=(0.06, 0.12, 0.28))
            self.draw_line(self.margin_x, self.cursor_y - 6, self.width - self.margin_x, self.cursor_y - 6, color=(0.88, 0.90, 0.94), width=1)
            self.cursor_y -= 16
        elif level == 2:
            self.check_space(28)
            self.cursor_y -= 8
            self.draw_text(text, self.margin_x, self.cursor_y, font="F2", size=10.5, color=(0.12, 0.25, 0.55))
            self.cursor_y -= 14

    def add_paragraph(self, text, font="F1", size=9.5, color=(0.15, 0.18, 0.25), line_space=13.5):
        max_chars = 95
        words = text.split()
        lines = []
        cur_line = []
        cur_len = 0
        for w in words:
            if cur_len + len(w) + 1 <= max_chars:
                cur_line.append(w)
                cur_len += len(w) + 1
            else:
                lines.append(" ".join(cur_line))
                cur_line = [w]
                cur_len = len(w)
        if cur_line:
            lines.append(" ".join(cur_line))

        for l in lines:
            self.check_space(line_space)
            self.draw_text(l, self.margin_x, self.cursor_y, font=font, size=size, color=color)
            self.cursor_y -= line_space
        self.cursor_y -= 4

    def add_bullet(self, title, desc):
        text = f"{title}: {desc}" if title else desc
        max_chars = 90
        words = text.split()
        lines = []
        cur_line = []
        cur_len = 0
        for w in words:
            if cur_len + len(w) + 1 <= max_chars:
                cur_line.append(w)
                cur_len += len(w) + 1
            else:
                lines.append(" ".join(cur_line))
                cur_line = [w]
                cur_len = len(w)
        if cur_line:
            lines.append(" ".join(cur_line))

        self.check_space(len(lines) * 13 + 3)
        # Bullet circle
        self.draw_rect(self.margin_x + 3, self.cursor_y - 1, 3.5, 3.5, fill=(0.14, 0.38, 0.92))
        for i, l in enumerate(lines):
            self.draw_text(l, self.margin_x + 14, self.cursor_y, font="F1", size=9, color=(0.15, 0.18, 0.25))
            self.cursor_y -= 12.5
        self.cursor_y -= 2

    def add_callout(self, title, text, bg_color=(0.95, 0.97, 1.0), border_color=(0.14, 0.38, 0.92)):
        max_chars = 88
        words = text.split()
        lines = []
        cur_line = []
        cur_len = 0
        for w in words:
            if cur_len + len(w) + 1 <= max_chars:
                cur_line.append(w)
                cur_len += len(w) + 1
            else:
                lines.append(" ".join(cur_line))
                cur_line = [w]
                cur_len = len(w)
        if cur_line:
            lines.append(" ".join(cur_line))

        box_h = len(lines) * 13 + 28
        self.check_space(box_h + 8)
        self.draw_rect(self.margin_x, self.cursor_y - box_h, self.width - 2 * self.margin_x, box_h,
                       fill=bg_color, stroke=(0.85, 0.88, 0.94), line_width=1)
        self.draw_rect(self.margin_x, self.cursor_y - box_h, 4, box_h, fill=border_color)

        self.draw_text(title, self.margin_x + 12, self.cursor_y - 15, font="F2", size=9.5, color=border_color)
        c_y = self.cursor_y - 30
        for l in lines:
            self.draw_text(l, self.margin_x + 12, c_y, font="F1", size=8.5, color=(0.2, 0.25, 0.35))
            c_y -= 12.5
        self.cursor_y -= (box_h + 10)

    def add_table(self, headers, rows, col_widths, highlight_row_idx=None):
        table_w = sum(col_widths)
        row_h = 17
        header_h = 20
        total_h = header_h + len(rows) * row_h + 10
        self.check_space(total_h)

        # Header background
        self.draw_rect(self.margin_x, self.cursor_y - header_h, table_w, header_h, fill=(0.93, 0.95, 0.98), stroke=(0.78, 0.82, 0.88))
        
        # Header text
        cur_x = self.margin_x
        for i, h in enumerate(headers):
            self.draw_text(h, cur_x + 5, self.cursor_y - 14, font="F2", size=8.5, color=(0.1, 0.15, 0.3))
            cur_x += col_widths[i]

        self.cursor_y -= header_h

        # Rows
        for r_idx, row in enumerate(rows):
            cur_x = self.margin_x
            is_highlight = (r_idx == highlight_row_idx)
            bg = (0.91, 0.95, 1.0) if is_highlight else ((0.98, 0.99, 1.0) if r_idx % 2 == 1 else (1.0, 1.0, 1.0))
            self.draw_rect(self.margin_x, self.cursor_y - row_h, table_w, row_h, fill=bg, stroke=(0.88, 0.90, 0.94), line_width=0.6)

            for c_idx, val in enumerate(row):
                fnt = "F2" if is_highlight or c_idx == 0 else "F1"
                colr = (0.05, 0.22, 0.6) if is_highlight else (0.15, 0.18, 0.25)
                self.draw_text(str(val), cur_x + 5, self.cursor_y - 12, font=fnt, size=8, color=colr)
                cur_x += col_widths[c_idx]
            self.cursor_y -= row_h
        self.cursor_y -= 10

    def add_qa(self, q, a):
        q_text = f"Q: {q}"
        max_chars = 90
        words = a.split()
        a_lines = []
        cur_line = []
        cur_len = 0
        for w in words:
            if cur_len + len(w) + 1 <= max_chars:
                cur_line.append(w)
                cur_len += len(w) + 1
            else:
                a_lines.append(" ".join(cur_line))
                cur_line = [w]
                cur_len = len(w)
        if cur_line:
            a_lines.append(" ".join(cur_line))

        needed = 16 + len(a_lines) * 12 + 8
        self.check_space(needed)

        self.draw_text(q_text, self.margin_x, self.cursor_y, font="F2", size=9, color=(0.1, 0.25, 0.6))
        self.cursor_y -= 13
        for l in a_lines:
            self.draw_text(f"    {l}", self.margin_x, self.cursor_y, font="F1", size=8.5, color=(0.2, 0.22, 0.28))
            self.cursor_y -= 11.5
        self.cursor_y -= 5

    def save(self):
        if self.current_page_stream:
            self.pages.append("".join(self.current_page_stream))

        # Build PDF objects
        objects = []
        # 1: Catalog
        # 2: Pages
        # 3: Font F1 (Helvetica)
        # 4: Font F2 (Helvetica-Bold)
        # 5: Font F3 (Helvetica-Oblique)
        num_pages = len(self.pages)
        page_obj_ids = [6 + i * 2 for i in range(num_pages)]
        content_obj_ids = [7 + i * 2 for i in range(num_pages)]

        catalog = "<< /Type /Catalog /Pages 2 0 R >>"
        kids_str = " ".join([f"{pid} 0 R" for pid in page_obj_ids])
        pages_obj = f"<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>"
        font_f1 = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
        font_f2 = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
        font_f3 = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"

        objects.append(catalog)      # 1
        objects.append(pages_obj)     # 2
        objects.append(font_f1)       # 3
        objects.append(font_f2)       # 4
        objects.append(font_f3)       # 5

        for i in range(num_pages):
            p_id = page_obj_ids[i]
            c_id = content_obj_ids[i]
            page_dict = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width} {self.height}] /Contents {c_id} 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> >>"
            stream_data = self.pages[i]
            stream_bytes = stream_data.encode('latin1')
            content_dict = f"<< /Length {len(stream_bytes)} >>\nstream\n{stream_data}\nendstream"
            objects.append(page_dict)
            objects.append(content_dict)

        # Write PDF to file
        with open(self.filename, "wb") as f:
            f.write(b"%PDF-1.4\n")
            xref_offsets = []
            for i, obj in enumerate(objects):
                offset = f.tell()
                xref_offsets.append(offset)
                obj_num = i + 1
                f.write(f"{obj_num} 0 obj\n{obj}\nendobj\n".encode('latin1'))

            xref_start = f.tell()
            f.write(f"xref\n0 {len(objects) + 1}\n".encode('latin1'))
            f.write(b"0000000000 65535 f \n")
            for offset in xref_offsets:
                f.write(f"{offset:010d} 00000 n \n".encode('latin1'))

            trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n"
            f.write(trailer.encode('latin1'))

        print(f"Successfully generated clean PDF ({num_pages} pages): {self.filename}")


def generate_project_report():
    pdf = SimplePDF("Loan_Eligibility_Prediction_Project_Report.pdf")
    pdf.new_page()

    # Title Banner
    pdf.add_title(
        "Machine Learning-Based Loan Eligibility Prediction Using Ensemble Techniques",
        "Author: Sai Prasanth | Tech Stack: Python 3, Scikit-Learn, Flask | Architecture: Full-Stack Web + REST API"
    )

    # 1. Executive Summary
    pdf.add_heading("1. Executive Summary & Project Purpose", level=1)
    pdf.add_paragraph(
        "Credit underwriting is an essential operational pillar in modern retail banking. Manual evaluation of creditworthiness is notoriously slow, costly, and vulnerable to human bias. This project delivers an automated, end-to-end Machine Learning web platform designed to evaluate borrower loan eligibility with superior predictive accuracy and transparent decision logic."
    )
    pdf.add_paragraph(
        "Rather than deploying a generic single classifier, this project systematically benchmarks 9 machine learning algorithms spanning traditional baselines, bagging (Random Forest, Extra Trees), boosting (Gradient Boosting, AdaBoost), and meta-ensembles (Two-Tier Stacking, Soft Voting). The resulting champion model achieves an empirical 86.99% Holdout Accuracy, 91.11% F1-Score, and 88.05% ROC-AUC with a recall rate exceeding 96.47%."
    )

    # 2. Problem Statement
    pdf.add_heading("2. Problem Statement & Novelty", level=1)
    pdf.add_callout(
        "Core Research Objective",
        "How can commercial lending institutions automate underwriting decisions with institutional accuracy while satisfying regulatory explainability standards (e.g., Fair Lending regulations, Equal Credit Opportunity Act, GDPR Article 22)?",
        bg_color=(0.95, 0.97, 1.0), border_color=(0.14, 0.38, 0.92)
    )
    pdf.add_bullet("Traditional Limitations", "Conventional academic models output an arbitrary binary label (0/1) without economic justification, offering zero recourse for rejected applicants.")
    pdf.add_bullet("Our Novel Solution", "Implements Explainable AI (XAI) breaking down exact contributing risk factors and generates counterfactual financial recommendations to assist borrowers.")

    # 3. Dataset Characteristics
    pdf.add_heading("3. Dataset Schema & Characteristics", level=1)
    pdf.add_paragraph(
        "The models are trained and validated on the official benchmark Loan Prediction dataset (614 historical loan applications) containing demographic, financial, and credit records:"
    )

    ds_headers = ["Feature", "Data Type", "Underwriting Context / Economic Meaning"]
    ds_rows = [
        ["Gender, Married", "Categorical", "Demographic profile and marital co-obligation status."],
        ["Dependents", "Categorical (0, 1, 2, 3+)", "Household living expense burden."],
        ["Education", "Categorical", "Educational attainment (Graduate vs. Non-Graduate)."],
        ["Self_Employed", "Categorical", "Employment stability indicator (Salaried vs. Business Owner)."],
        ["ApplicantIncome", "Continuous ($)", "Primary applicant's gross monthly revenue."],
        ["CoapplicantIncome", "Continuous ($)", "Secondary co-borrower monthly income buffer."],
        ["LoanAmount", "Continuous ($K)", "Requested principal loan capital in thousands."],
        ["Loan_Amount_Term", "Continuous (Months)", "Duration of installment repayment (120 to 480 months)."],
        ["Credit_History", "Binary (1.0 / 0.0)", "Past compliance record (1.0 = Clean; 0.0 = Defaults/Delinquent)."],
        ["Property_Area", "Categorical", "Collateral location type (Urban, Semiurban, Rural)."],
        ["Loan_Status (Target)", "Binary (Y / N)", "Ground truth label: Loan Approved (Y=1) vs Rejected (N=0)."]
    ]
    pdf.add_table(ds_headers, ds_rows, [110, 110, 285], highlight_row_idx=10)

    # Page 2
    pdf.new_page()
    pdf.add_heading("4. Preprocessing & Domain Feature Engineering", level=1)
    pdf.add_paragraph(
        "A common pitfall in standard projects is applying scalers/imputers before train/test splitting, causing severe data leakage. In our architecture, an 80/20 Stratified Split is performed first, and all transformations are encapsulated in a leak-free Scikit-Learn Pipeline fitted strictly on training data folds."
    )

    pdf.add_heading("Mathematical Domain Ratios Formulated", level=2)
    pdf.add_bullet("Total Household Income", "Total_Income = ApplicantIncome + CoapplicantIncome (Household underwriting capability).")
    pdf.add_bullet("Monthly Installment (EMI)", "EMI = (LoanAmount * 1000) / Loan_Amount_Term (Approximate monthly repayment obligation).")
    pdf.add_bullet("Discretionary Balance Income", "Balance_Income = Total_Income - EMI (Net disposable living capital).")
    pdf.add_bullet("Debt-to-Income (DTI) Ratio", "Loan_to_Income_Ratio = (EMI / Total_Income) * 100.")
    pdf.add_bullet("Log Transformations", "log(1 + x) applied to right-skewed financial columns to normalize distributions.")

    pdf.add_heading("5. Machine Learning Models & Ensemble Architectures", level=1)
    pdf.add_paragraph(
        "We systematically compared 9 classification models to determine the optimal production balance between variance reduction, predictive power, and inference latency:"
    )

    ens_headers = ["Paradigm", "Algorithms Implemented", "Core Algorithmic Mechanism"]
    ens_rows = [
        ["Baselines", "Logistic Regression, Decision Tree, SVC", "Linear probabilistic boundaries, recursive partitioning, maximal margin."],
        ["Bagging", "Random Forest (150 trees), Extra Trees", "Bootstrapped parallel tree building with random feature subsets to slash variance."],
        ["Boosting", "Gradient Boosting (GBM), AdaBoost", "Sequential additive modeling optimizing gradient loss on previous residuals."],
        ["Meta-Ensembles", "Stacking Meta-Learner, Soft Voting", "Probabilistic argmax consensus across Linear, Bagging, and Boosting families."]
    ]
    pdf.add_table(ens_headers, ens_rows, [90, 160, 255], highlight_row_idx=3)

    pdf.add_heading("6. Empirical Benchmark Results", level=1)
    pdf.add_paragraph(
        "Evaluated on a 20% holdout test set (123 unseen applicants) with 5-Fold Stratified Cross-Validation:"
    )

    bm_headers = ["Model Architecture", "Category", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    bm_rows = [
        ["Voting Classifier (Soft) [BEST]", "Meta-Ensemble", "86.99%", "86.32%", "96.47%", "91.11%", "88.05%"],
        ["Logistic Regression", "Baseline", "86.99%", "86.32%", "96.47%", "91.11%", "86.69%"],
        ["Extra Trees Classifier", "Bagging", "86.18%", "85.42%", "96.47%", "90.81%", "87.21%"],
        ["Stacking Classifier", "Meta-Ensemble", "86.18%", "85.42%", "96.47%", "90.71%", "87.43%"],
        ["Random Forest (Bagging)", "Bagging", "86.18%", "85.42%", "96.47%", "90.61%", "86.35%"],
        ["AdaBoost Classifier", "Boosting", "85.37%", "85.26%", "95.29%", "90.32%", "87.11%"],
        ["Support Vector Classifier", "Baseline", "84.55%", "84.38%", "95.29%", "89.84%", "86.87%"],
        ["Gradient Boosting (GBM)", "Boosting", "82.93%", "83.33%", "94.12%", "88.27%", "84.74%"],
        ["Decision Tree", "Baseline", "82.11%", "83.16%", "92.94%", "88.04%", "81.10%"]
    ]
    pdf.add_table(bm_headers, bm_rows, [145, 80, 55, 55, 55, 55, 60], highlight_row_idx=0)

    pdf.add_callout(
        "Key Research Finding",
        "The Soft Voting Ensemble achieved the top harmonic composite score, eliminating variance and reducing False Negatives to just 3 out of 123 test cases (96.47% Recall). Feature attribution shows Credit_History accounts for 46.2% of decision influence, followed by Total_Income and LoanAmount (~24%).",
        bg_color=(0.94, 0.99, 0.96), border_color=(0.06, 0.65, 0.38)
    )

    # Page 3
    pdf.new_page()
    pdf.add_heading("7. Web Application Architecture (Flask)", level=1)
    pdf.add_paragraph(
        "The production application is implemented in Flask (Python), providing 5 core functional modules:"
    )
    pdf.add_bullet("Interactive Form & Live Calculator (/)", "Modern Bootstrap 5 interface with real-time JavaScript updating EMI and Debt Burden gauges dynamically as the user types.")
    pdf.add_bullet("Explainable AI Verdict (/predict)", "Provides transparent factor attribution (credit rating, affordability, co-borrower buffer) and tailored recommendations for rejected borrowers.")
    pdf.add_bullet("Institutional Batch Processing (/batch)", "Allows bank credit officers to upload bulk CSV files and exports annotated predictions with risk tiers (Low, Moderate, High).")
    pdf.add_bullet("Analytics Dashboard (/analytics)", "Renders live benchmark tables, confusion matrices, and feature importance bar plots.")
    pdf.add_bullet("Production REST API (/api/predict)", "Standard JSON REST API enabling external integration with mobile banking apps.")

    pdf.add_heading("8. Multi-Device & Cloud Deployment", level=1)
    pdf.add_bullet("Local Area Network Access", "Server binds to 0.0.0.0:5000, allowing all phones, laptops, and PCs on the local Wi-Fi to access the application via local IP.")
    pdf.add_bullet("Cloudflare Quick Tunnel", "Integrated cloudflared.exe binary provides a direct, clean public link (https://*.trycloudflare.com) with zero warnings and no passwords.")
    pdf.add_bullet("24/7 Cloud Hosting", "Pre-configured with Procfile, wsgi.py, and requirements.txt for 1-click deployment on Render.com or PythonAnywhere.")

    pdf.add_heading("9. Viva Voce & Interview Defense Guide", level=1)
    pdf.add_qa(
        "Why was Ensemble Learning used instead of a single Decision Tree?",
        "A single Decision Tree suffers from high variance and overfits training noise. Bagging (Random Forest) reduces variance by averaging decorrelated trees, while Boosting corrects sequential errors. Our Soft Voting Ensemble aggregates diverse families to boost accuracy from 82.11% to 86.99% and F1 to 91.11%."
    )
    pdf.add_qa(
        "Why is Accuracy an insufficient standalone metric for this dataset?",
        "The dataset has a 68.7% approval class imbalance. A naive model that approves every application would achieve 68.7% accuracy while completely failing to identify credit default risk. Therefore, we prioritized Recall (96.47%), F1-Score (91.11%), and ROC-AUC (88.05%)."
    )
    pdf.add_qa(
        "How did you prevent data leakage during preprocessing?",
        "We performed an 80/20 Stratified Split strictly before fitting any transformers. All numerical median imputers, standard scalers, and categorical one-hot encoders were bundled inside a Scikit-Learn ColumnTransformer and Pipeline, fitting exclusively on training data folds."
    )
    pdf.add_qa(
        "What novel features did you engineer?",
        "We created 5 domain-specific banking features: Total Household Income, Estimated Monthly Installment (EMI), Discretionary Balance Income, Debt-to-Income (DTI) ratio, and log-transformed monetary values."
    )
    pdf.add_qa(
        "What makes this project different from existing loan prediction repositories online?",
        "Unlike generic black-box projects that print a binary 'Approved/Rejected', our system adds Explainable AI (factor attribution and counterfactual recourse), real-time client-side financial ratio calculation, institutional batch CSV processing, and production-ready REST APIs."
    )

    pdf.save()

if __name__ == "__main__":
    generate_project_report()

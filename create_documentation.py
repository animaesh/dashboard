from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

def create_document():
    doc = Document()

    # Title
    title = doc.add_heading('Drivers of Change Modeling Project', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Objective
    doc.add_heading('1. Objective', level=1)
    p = doc.add_paragraph()
    p.add_run('The goal of this project is to create a reusable modeling pipeline that can explain the ').bold = False
    p.add_run('drivers of change').bold = True
    p.add_run(' in a target variable over time. Specifically, we want to understand what features contributed to the shift in the target metric between a training window and an out-of-sample window.')

    # Approach
    doc.add_heading('2. Approach', level=1)
    doc.add_paragraph('The pipeline consists of three main steps:')
    
    # Step 1: Data
    doc.add_heading('Step 1: Synthetic Data Generation', level=2)
    doc.add_paragraph('We generate a synthetic dataset with 10 features (5 signal, 5 noise). A structural shift is introduced in the out-of-sample period to simulate a "change" that needs explaining.')
    
    # Read code for data generation
    try:
        with open('drivers_pipeline.py', 'r') as f:
            code_content = f.read()
            # Extract generate_data function (rough extraction)
            start = code_content.find("def generate_synthetic_data")
            end = code_content.find("def train_model")
            data_gen_code = code_content[start:end].strip()
            
            start_train = code_content.find("def train_model")
            end_train = code_content.find("def explain_drivers")
            train_code = code_content[start_train:end_train].strip()
            
            start_explain = code_content.find("def explain_drivers")
            end_explain = code_content.find("def run_pipeline")
            explain_code = code_content[start_explain:end_explain].strip()
    except Exception as e:
        print(f"Error reading code file: {e}")
        data_gen_code = "# Code not found"
        train_code = "# Code not found"
        explain_code = "# Code not found"

    doc.add_paragraph('Code Snippet (Data Generation):')
    p = doc.add_paragraph(data_gen_code)
    p.style = 'Quote'

    # Step 2: Modeling
    doc.add_heading('Step 2: Model Training', level=2)
    doc.add_paragraph('We use XGBoost to capture non-linear relationships, although the synthetic data is linear. Feature importance is calculated to validate the "signal" features.')
    doc.add_paragraph('Code Snippet (Training):')
    p = doc.add_paragraph(train_code)
    p.style = 'Quote'

    # Step 3: Explanation
    doc.add_heading('Step 3: Drivers of Change Analysis', level=2)
    doc.add_paragraph('We use SHAP (SHapley Additive exPlanations) to decompose the difference in the average target prediction between the training and test sets. This produces a "waterfall" of contributions.')
    doc.add_paragraph('Code Snippet (Explanation):')
    p = doc.add_paragraph(explain_code)
    p.style = 'Quote'

    # Results
    doc.add_heading('3. Results', level=1)
    doc.add_paragraph('The waterfall chart below visualizes the drivers of change. The bars represent how much each feature contributed to the increase or decrease of the target variable in the out-of-sample period compared to the training baseline.')

    # Image
    image_path = 'drivers_waterfall.png'
    if os.path.exists(image_path):
        doc.add_picture(image_path, width=Inches(6))
        last_paragraph = doc.paragraphs[-1] 
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        doc.add_paragraph(f'[Error: Image {image_path} not found]')
        print(f"Image not found at {os.path.abspath(image_path)}")

    # Footer/Conclusion
    doc.add_heading('Conclusion', level=1)
    doc.add_paragraph('This pipeline provides a robust framework for identifying why a metric changed, moving beyond simple correlation to causal attribution using Shapley values.')

    output_path = 'Drivers_of_Change_Project_Overview.docx'
    doc.save(output_path)
    print(f"Document saved to {os.path.abspath(output_path)}")

if __name__ == "__main__":
    create_document()

# AI Medical Image Analysis System

A comprehensive hospital-style software for automated medical image analysis (MRI/X-Ray) using Deep Learning.

## Features

*   **Automated Model Training**: Trains a MobileNetV2 based model on your local dataset.
*   **Patient Management**: Register patients and track their history.
*   **AI Diagnosis**: Predict diseases from uploaded images with confidence scores.
*   **Reporting**: Generate PDF medical reports.
*   **Database**: SQLite integration for data persistence.

## Project Structure

```
project/
  data/             # Dataset directory
  models/           # Saved models and class indices
  reports/          # Generated PDF reports
  src/              # Source code
    config.py       # Configuration
    data_loader.py  # Data loading logic
    db_manager.py   # Database management
    inference.py    # Prediction logic
    report_generator.py # PDF generation
    train_model.py  # Training pipeline
  app.py            # Streamlit Dashboard (Main Entry Point)
  requirements.txt  # Dependencies
```

## Setup & Installation

1.  **Install Dependencies**:
    Open a terminal and run:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Data**:
    Ensure your data is in `data/`. The system expects subdirectories for classes (e.g., `data/brain_mri/Training/glioma`).
    The system automatically detects `Training` and `Testing` folders.

## Running the Application

1.  **Start the Dashboard**:
    Run the following command:
    ```bash
    python -m streamlit run app.py
    ```

2.  **Train the Model**:
    *   On the sidebar, navigate to **Model Training**.
    *   Click **Start Training Pipeline**.
    *   Wait for the process to complete (check the terminal for progress).

3.  **Use the System**:
    *   **Register Patient**: Go to "Patient Registration" and add a patient.
    *   **Diagnosis**: Go to "AI Diagnosis", select the patient, upload an image, and click "Analyze".
    *   **Report**: Generate and download the PDF report.

## Technical Details

*   **Model**: Transfer Learning using MobileNetV2 (Pre-trained on ImageNet).
*   **Framework**: TensorFlow/Keras.
*   **Database**: SQLite.
*   **UI**: Streamlit.


## Notes

*   The first run of training might take some time as it downloads the pre-trained MobileNetV2 weights.
*   Ensure you have internet access for the first run to download weights.
*   The system is designed to be offline-compatible after the initial setup.

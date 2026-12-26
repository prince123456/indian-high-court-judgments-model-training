# Indian High Court Judgments → Legal LLM (Colab)

Open `Indian_HC_Legal_LLM_Colab.ipynb` in Google Colab (File → Upload notebook) and run the cells top to bottom.
The notebook already contains the four scripts below. They are also here as separate files.

| Step | Script | Runtime |
|---|---|---|
| 1. Stream PDFs from S3, extract + clean text, join metadata (resumable) | `prepare_data.py` | CPU |
| 2. Dedup, case-level split, build CPT corpus + SFT tasks | `build_dataset.py` | CPU |
| 3. QLoRA: continued pre-training, then SFT | `train.py` | GPU |
| 4. Base vs fine-tuned scores on held-out cases | `evaluate.py` | GPU |
| Download + verify the base model (local disk, backup on Drive) | `model_files.py` | GPU |

Data: AWS Open Data "Indian High Court Judgments", CC-BY-4.0. Credit the dataset if you publish the model.

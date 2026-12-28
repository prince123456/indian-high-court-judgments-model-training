# Indian High Court Judgments → Legal LLM → Ollama (Google Colab)

Fine-tunes `Qwen/Qwen3-4B-Instruct-2507` on the AWS Open Data
[Indian High Court Judgments](https://registry.opendata.aws/indian-high-court-judgments/) dataset
and exports it as a GGUF file for Ollama.

## Quick start
1. Open the notebook in Colab:
   https://colab.research.google.com/github/prince123456/indian-high-court-judgments-model-training/blob/main/Indian_HC_Legal_LLM_Colab.ipynb
2. Run **cell 1** (setup) and **cell 2** (run / resume).
3. After a disconnect or restart, run cells 1 and 2 again. Everything is stored in
   Google Drive (`MyDrive/legal_llm`), and finished steps are skipped.
4. When cell 2 says the next step needs a GPU, switch to **Runtime → Change runtime type → T4 GPU** and run cells 1 and 2 again.

## Steps (`pipeline.py`)
| Step | Output in Drive | Script |
|---|---|---|
| prepare | `text/` cleaned judgments, streamed from S3 | `prepare_data.py` |
| build | `dataset/` training data (grounded labels, case-level split) | `build_dataset.py` |
| model | `models/` verified base model backup | `model_files.py` |
| eval_base | `runs/eval_base.json` | `evaluate.py` |
| cpt | `runs/cpt/final` training phase 1 (judgment language) | `train.py` |
| sft | `runs/sft/final` training phase 2 (extraction + outcome) | `train.py` |
| eval_sft | `runs/eval_sft.json` | `evaluate.py` |
| merge | `merged/` standalone model | `export.py` |
| gguf | `ollama/*.gguf` + `ollama/Modelfile` | `export.py` (llama.cpp) |

```bash
python pipeline.py --work /content/drive/MyDrive/legal_llm            # run / resume
python pipeline.py --work /content/drive/MyDrive/legal_llm --status   # progress
python pipeline.py --work /content/drive/MyDrive/legal_llm --redo sft # redo a step and the ones after it
```

## Kaggle (train in parts)

Open `Indian_HC_Legal_LLM_Kaggle.ipynb` on Kaggle (**File → Import Notebook → GitHub**) and set
**Accelerator: GPU T4 x2**, **Internet: On**, **Persistence: Files only**. Then, every session, run cells 1 and 2.

* `CHUNK_MINUTES = 40`: each run trains this long, saves a checkpoint and stops (`⏸ Paused`). The next run
  continues from there.
* Checkpoints are also saved during training: every 25 steps (phase 1) and every 50 steps (phase 2), about
  every 30 min on a T4.
* `TRAIN_SIZE`: `small` (~5 GPU hours), `medium` (~10), `large` (~20). Kaggle gives ~30 GPU hours a week.
* Everything is kept in `/kaggle/working/legal_llm`. That folder is limited to 20 GB, so base and merged
  models stay on temporary disk and old checkpoints are deleted once a phase is done.
* The same options work anywhere: `python pipeline.py --work DIR --max-minutes 40 --size medium`.

## Use in Ollama
Download `indian-hc-legal-Q4_K_M.gguf` and `Modelfile` from `MyDrive/legal_llm/ollama/` into one folder, then:
```bash
ollama create indian-hc-legal -f Modelfile
```
```bash
ollama run indian-hc-legal
```
Ask the way it was trained:
```
Extract the case details from this judgment as JSON with keys case_number, petitioner, respondent, court, judges, decision_date (YYYY-MM-DD).

JUDGMENT:
<paste judgment text>
```

## License
Data: CC-BY-4.0 (credit the dataset if you publish the model). Base model: Apache-2.0.
The model's answers are not legal advice.

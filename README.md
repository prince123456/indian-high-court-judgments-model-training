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

## Colab and Kaggle on the same Drive folder (train in parts)

`Indian_HC_Legal_LLM_Colab.ipynb` and `Indian_HC_Legal_LLM_Kaggle.ipynb` work on **one** folder,
`MyDrive/legal_llm`, and continue **one** training run. Use whichever has GPU time, one at a time.

* **Kaggle reaches Drive through rclone.** Set it up once, as the Kaggle notebook explains, with a secret
  named `RCLONE_CONF`. Each run copies the progress from Drive, uploads new checkpoints about every 5 min,
  and uploads everything at the end.
* **Never both at once.** The running session keeps `legal_llm/lock.json` fresh. The other one stops with a
  message. A lock left by a session that ended suddenly expires after 12 min (or use `FORCE = True`).
* **Train in parts.** With `CHUNK_MINUTES = 40`, each run trains 40 min, saves and stops (`⏸ Paused`), and the
  next run, on either platform, continues from there. Checkpoints are also saved every 25 steps (phase 1) and
  every 50 steps (phase 2), about every 30 min on a T4.
* A checkpoint is used only when it is complete, so a half-written or half-uploaded one is never resumed.
  Once a phase is finished, its checkpoints are deleted (GBs each); its result stays in `final/`.
* The same options work anywhere: `python pipeline.py --work DIR [--remote gdrive:legal_llm] --max-minutes 40`.

## Second model: Supreme Court of India (all judgments)

A separate model trained on **every** English judgment in
[AWS Open Data – Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/)
(1950 to today, about 43,600 judgments, 21 GB of PDFs). It has its own Drive folder, `MyDrive/sc_legal_llm`,
and its own notebooks, so it never touches the High Court model in `MyDrive/legal_llm`.

* `Indian_SC_Legal_LLM_Colab.ipynb` and `Indian_SC_Legal_LLM_Kaggle.ipynb` work on the same Drive folder and take turns,
  like the High Court notebooks. Each run trains 50 minutes (`CHUNK_MINUTES = 50`), saves a checkpoint and stops.
  The next run, on either platform, continues from that checkpoint.
* `prepare_sc.py` streams every year's tar, extracts the text, removes the law report's margin letters and joins the
  metadata by file name (`<path>_EN.pdf`).
* `build_dataset_sc.py`:
  * **Phase 1:** the opening (headnote and start) of every judgment.
  * **Phase 2:** one task per judgment, so all are covered once:
    * **headnote:** judgment body → the reporter's headnote (found in about 95% of judgments)
    * **extract:** parties, case number, date, bench and citations, each checked against the text
    * **outcome:** allowed / dismissed / partly allowed / disposed of / withdrawn / remanded / referred to a larger bench / reference answered
  * Val and test (3%) are kept apart by judgment.
* `pipeline.py --source sc` runs it, and the Ollama model is `indian-sc-legal`. Training on everything
  (`TRAIN_SIZE = 'all'`) takes about 50–60 T4 GPU hours, which is 60–70 runs of 50 minutes. `TRAIN_SIZE = 'quick'`
  makes a first model in about 12 hours.
* The model learns Supreme Court language and these tasks. It won't reliably recall details of a judgment it is not
  shown, so always give it the judgment text.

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

# Document and chart QA with legacy OCR

The classical baseline uses OCR, retrieval, and fixed answer-extraction rules on the
same evaluation images as the VLMs. It runs on the CPU and requires no adapter training.
Set up the CPU environment and download the English recognition model:

~~~bash
conda env create -f environments/classical.yaml
conda activate compact-dvqa-classical
python scripts/download.py --source tessdata --output-dir /path/to/tessdata
~~~

The model comes from the official Tesseract **tessdata** 4.1.0 release, pinned in
`configs/sources.json`. Its `eng.traineddata` includes the legacy engine data;
the fast and best LSTM distributions do not. The download saves this file and its
source information in the selected directory. Repeat the command after interruption;
completed files are reused and an unfinished file is downloaded again.

Use the DocVQA validation images and question file produced by
[data preparation](DATA.md). The runner selects the fixed 128 question IDs in
manifest order. Use the following commands in the repository root:

~~~bash
python scripts/evaluate_classical.py \
  --samples /path/to/prepared-data/docvqa_all.jsonl \
  --tessdata-dir /path/to/tessdata --output-dir /path/to/results/classical
python scripts/evaluate.py --input-dir /path/to/results/classical
~~~

For the fixed ChartQA test set, run the same OCR, retrieval, and extraction
rules on all 256 images. The scorer selects ChartQA relaxed accuracy and
exact match from the dataset name saved in each prediction.

~~~bash
python scripts/evaluate_classical.py --dataset chartqa \
  --samples /path/to/prepared-data/chartqa_all.jsonl \
  --tessdata-dir /path/to/tessdata --output-dir /path/to/results/chartqa-classical
python scripts/evaluate.py --input-dir /path/to/results/chartqa-classical
~~~

Add `--limit 1` for a quick check. Reuse the same output directory to continue;
completed requests are skipped. Each prediction includes the retrieved evidence
and elapsed time. Scoring produces `scored/scores.jsonl` and `scored/summary.json`
with task scores, mean seconds per request and CPU model.

OpenCV converts each image to grayscale and applies adaptive Gaussian
thresholding (31-pixel window, offset 15). Tesseract reads the page with
English legacy recognition (OEM 0) and automatic segmentation (PSM 3).
BM25 ranks the recognized lines for each question. Fixed rules extract dates,
years, times, quantities and labeled values, or select a short span.
The timer includes image loading, preprocessing, starting Tesseract, recognition,
retrieval and extraction. It excludes journal writes and scoring. OpenCV and
Tesseract each use one CPU thread.

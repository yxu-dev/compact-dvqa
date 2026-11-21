# Document and chart QA with legacy OCR

The classical baseline uses OCR, retrieval, and fixed answer-extraction rules on the
same evaluation images as the VLMs. It runs on the CPU and requires no adapter training.
Set up the environment and recognition model once, then choose DocVQA, ChartQA, or both.

If you followed the CPU setup in [Installation](INSTALL.md), the environment is already
available. Otherwise, create it with the first command below. Activate it and download
the English recognition model if that file is missing. The model comes from
the official Tesseract **tessdata** 4.1.0 release. Its English file includes
the legacy engine data. The fast and best LSTM distributions omit these data.

~~~bash
conda env create -f environments/classical.yaml
conda activate compact-dvqa-classical
python scripts/download.py --source tessdata --output-dir /path/to/tessdata
~~~

The download uses the official 4.1.0 commit pinned in `configs/sources.json` and
writes `eng.traineddata` and its source information to the selected directory.
Completed files are reused; an interrupted file is downloaded again on the next run.
This source uses Python's standard library and does not require Hugging Face Hub
in the classical environment.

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

For an optional one-question check, add `--limit 1`. Repeating the command with the same output
directory reuses completed requests, including the first question when the
limit is removed. Each completed prediction includes its retrieved evidence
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

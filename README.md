# Student Marks Analysis

Exploratory data analysis of the Kaggle Students Performance in Exams dataset using Pandas, NumPy, Matplotlib, and Seaborn.

[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Snehasish3000/student-marks-analysis/blob/main/student_marks_analysis.ipynb)

## Overview

- **Program:** BeeSkilled — Data Science with Python (online internship, 25/12/2026 to 05/02/2027; 4-week curriculum; Reg. No. `17-01-45-0071154`)
- **Assignment:** Week 1 — Python for Data Science Basics: Analyze Student Marks Dataset
- **Author:** Snehasish Das (B.Tech CSE — AI & ML, Final Year, Ghani Khan Choudhury Institute of Engineering and Technology, Malda)
- **Repository:** https://github.com/Snehasish3000/student-marks-analysis
- **Scope:** Data quality auditing, descriptive statistics with NumPy and Pandas, grouped exploratory analysis, correlation analysis, visualization, and CSV/PNG artifact export.

## Dataset

- **Source:** [Students Performance in Exams (Kaggle)](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
- **File:** `StudentsPerformance.csv` (`1,000` rows x `8` columns)

| Column | Dtype | Valid Values / Range |
| --- | --- | --- |
| `gender` | `object` | `female`, `male` |
| `race/ethnicity` | `object` | `group A`, `group B`, `group C`, `group D`, `group E` |
| `parental level of education` | `object` | `associate's degree`, `bachelor's degree`, `high school`, `master's degree`, `some college`, `some high school` |
| `lunch` | `object` | `free/reduced`, `standard` |
| `test preparation course` | `object` | `completed` (358), `none` (642) |
| `math score` | `int64` | 0–100 |
| `reading score` | `int64` | 0–100 |
| `writing score` | `int64` | 0–100 |

`StudentsPerformance.csv` contains 8 lowercase columns, including `lunch`, which is omitted from the 7-column assignment brief. The script and notebook follow the actual CSV schema directly.

## Key Results

### Overall Descriptive Statistics (`n = 1,000`)

| Metric | Min | Max | Mean | Median | Std (`ddof=1`) | Perfect Scores |
| --- | --- | --- | --- | --- | --- | --- |
| `math score` | 0 | 100 | 66.09 | 66.00 | 15.16 | 7 |
| `reading score` | 17 | 100 | 69.17 | 70.00 | 14.60 | 17 |
| `writing score` | 10 | 100 | 68.05 | 69.00 | 15.20 | 14 |
| `total score` | 27 | 300 | 203.31 | 205.00 | 42.77 | 3 |
| `average score` | 9.00 | 100.00 | 67.77 | 68.33 | 14.26 | 3 |

### Pass Rates (`PASS_THRESHOLD = 40`)

The dataset defines no official passing grade; `40/100` is configured as the evaluation benchmark.

- **All three subjects >= 40:** `949 / 1,000` (`94.9%`)
- **Math >= 40:** `960 / 1,000` (`96.0%`)
- **Reading >= 40:** `974 / 1,000` (`97.4%`)
- **Writing >= 40:** `968 / 1,000` (`96.8%`)

### Top Performers and Correlations

- **Perfect 300/300 scorers:** 3 students (row indices `458`, `916`, and `962`; all `group E` with `standard` lunch).
- **Pearson correlations:** reading–writing `0.9546`, math–reading `0.8176`, math–writing `0.8026`.

### Group Average Score Comparisons

All comparisons below are observational associations within this dataset.

- **Test preparation course:** `completed` (`n = 358`) averaged `72.67` vs. `none` (`n = 642`) at `65.04` (`+7.63` points higher).
- **Lunch type:** `standard` (`n = 645`) averaged `70.84` vs. `free/reduced` (`n = 355`) at `62.20` (`+8.64` points higher).
- **Gender:** `female` (`n = 518`) averaged `69.57` overall (math `63.63`, reading `72.61`, writing `72.47`) vs. `male` (`n = 482`) at `65.84` overall (math `68.73`, reading `65.47`, writing `63.31`).
- **Race/ethnicity:** `group E` `72.75` (highest), `group D` `69.18`, `group C` `67.13`, `group B` `65.47`, `group A` `62.99` (lowest).
- **Parental level of education:** `master's degree` `73.60` (highest), `bachelor's degree` `71.92`, `associate's degree` `69.57`, `some college` `68.48`, `some high school` `65.11`, `high school` `63.10` (lowest).

## Visualizations

### Score Distributions
![Score Distributions Across Exam Subjects](outputs/charts/01_score_distributions.png)

### Test Preparation and Lunch Status
![Mean Subject Scores by Test Preparation and Lunch Status](outputs/charts/02_prep_and_lunch_impact.png)

### Parental Level of Education
![Student Average Score by Parental Level of Education](outputs/charts/03_parental_education_boxplot.png)

### Subject Score Correlations
![Pearson Correlation Across Exam Scores](outputs/charts/04_score_correlation_heatmap.png)

## Project Structure

```text
student-marks-analysis/
├── .gitignore
├── README.md
├── StudentsPerformance.csv
├── requirements.txt
├── student_marks_analysis.ipynb
├── student_marks_analysis.py
└── outputs/
    ├── cleaned_students_performance.csv
    ├── grouped_summary.csv
    ├── summary_statistics.csv
    └── charts/
        ├── 01_score_distributions.png
        ├── 02_prep_and_lunch_impact.png
        ├── 03_parental_education_boxplot.png
        └── 04_score_correlation_heatmap.png
```

## Setup and Run

### Windows (PowerShell / VS Code)

```powershell
git clone https://github.com/Snehasish3000/student-marks-analysis.git
cd student-marks-analysis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python student_marks_analysis.py
```

To run the notebook locally:

```powershell
jupyter notebook student_marks_analysis.ipynb
```

### Linux / macOS

```bash
git clone https://github.com/Snehasish3000/student-marks-analysis.git
cd student-marks-analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 student_marks_analysis.py
```

### Google Colab

Click the **Open in Google Colab** badge at the top of this README. The notebook checks the working directory for `StudentsPerformance.csv` first and prompts for file upload only when running in Colab without the CSV present.

## Data Quality Notes

- **Missing and anomalous records:** The baseline audit reports `0` null values, `0` blank or whitespace-only strings, `0` sentinel missing tokens, `0` duplicate rows, and `0` out-of-range scores outside `[0, 100]`. `0` rows were dropped and conditional imputation (median for numeric, mode for categorical) did not need to execute.
- **Preservation of `'none'`:** Literal lowercase `'none'` in `test preparation course` (`642` rows) denotes students who did not take the prep course and is explicitly excluded from sentinel missing-value checks.
- **Retained extreme record:** Row index `59` (`female`, `group C`, `some high school`, `free/reduced`, `none`) has `math score = 0`, `reading score = 17`, `writing score = 10` (`total = 27`, `average = 9.00`). It is flagged in the extreme-value audit table as a valid low-score observation and retained in all calculations.

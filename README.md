# CORD-19 Dataset Analysis

This project walks through a complete beginner-friendly workflow on the CORD-19 research dataset: loading the metadata, cleaning and exploring it, building core visualizations, and sharing insights through a Streamlit mini-app.

## 📋 Overview

The `metadata.csv` file from the CORD-19 dataset contains titles, abstracts, publication dates, authors, journals, and source information for COVID-19 research papers. The project covers:

- Part 1: Data loading and basic exploration
- Part 2: Data cleaning and preparation
- Part 3: Exploratory analysis and plots
- Part 4: Streamlit application
- Part 5: Documentation and reflection prompts

## 🚀 Getting Started

### Prerequisites

- Python 3.8+ (3.11 recommended)
- pip

### Installation

```bash
git clone <your-repo-url>
cd Frameworks_Assignment
pip install -r requirements.txt
```

### Download the Dataset

1. Visit the [CORD-19 Research Challenge](https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge).
2. Download only the `metadata.csv` file.
3. Place `metadata.csv` in the project root (next to this README).

## 📊 Usage

### Step 1: Run the Offline Analysis

```bash
python data_analysis.py
```

This script:

- Inspects shape, schema, and missing values
- Cleans the data and adds helper columns
- Creates summary statistics
- Saves plots plus `metadata_cleaned.csv`

### Step 2: Launch the Streamlit App

```bash
streamlit run streamlit_app.py
```

Open the link shown in the terminal (defaults to `http://localhost:8501`) to explore the interactive dashboard.

## 📁 Project Structure

```
Frameworks_Assignment/
├── data_analysis.py         # Parts 1–3: loading, cleaning, EDA, plots
├── streamlit_app.py         # Part 4: Streamlit dashboard
├── requirements.txt         # Dependencies
├── README.md                # Documentation (this file)
├── metadata.csv             # Raw dataset (downloaded from Kaggle)
├── metadata_cleaned.csv     # Cleaned dataset (generated)
└── figures/                 # (Optional) Store generated PNGs here
```

Generated figures:

- `publications_by_year.png`
- `top_journals.png`
- `title_wordcloud.png`
- `top_title_words.png`
- `papers_by_source.png`

## 🔍 Features Covered

- Dataset inspection (`shape`, `info`, missing values, stats)
- Cleaning: datetime conversion, year extraction, word counts, dropping empty rows
- EDA: publications over time, top journals, title word frequencies, sources
- Visual storytelling with Matplotlib/Seaborn + WordCloud
- Interactive dashboard with filters, tabs, KPIs, downloads

## 🧪 Tips & Notes

- The full CSV is large; you can work on a sample by adding `nrows=10000` inside `pd.read_csv`.
- Run `python data_analysis.py` before the Streamlit app so it has the cleaned file.
- All plots save automatically; feel free to move them into a `figures/` folder.

## 📝 Reflection Prompts

- What were the most challenging parts of working with a real-world dataset?
- Which visualization gave you the most insight?
- How could this project be extended (e.g., topic modeling, keyword search)?

## 📜 License

Educational use only. Cite the Allen Institute for AI for the CORD-19 dataset.

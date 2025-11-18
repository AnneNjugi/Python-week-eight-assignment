"""
CORD-19 Dataset Analysis
Part 1-3: Data Loading, Cleaning, and Visualization
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import numpy as np

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================================================
# PART 1: DATA LOADING AND BASIC EXPLORATION
# ============================================================================

def load_data(filepath='metadata.csv'):
    """Load the CORD-19 metadata CSV file"""
    print("Loading data...")
    try:
        df = pd.read_csv(filepath, low_memory=False)
        print(f"Data loaded successfully! Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: {filepath} not found. Please download it from Kaggle.")
        return None

def basic_exploration(df):
    """Perform basic data exploration"""
    print("\n" + "="*60)
    print("PART 1: BASIC EXPLORATION")
    print("="*60)
    
    # DataFrame dimensions
    print(f"\nDataFrame Dimensions:")
    print(f"  Rows: {df.shape[0]:,}")
    print(f"  Columns: {df.shape[1]}")
    
    # Column names and data types
    print(f"\nColumn Information:")
    print(df.info())
    
    # First few rows
    print(f"\nFirst 5 rows:")
    print(df.head())
    
    # Missing values
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Percentage': missing_pct
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    print(missing_df)
    
    # Basic statistics for numerical columns
    print(f"\nNumerical Statistics:")
    print(df.describe())
    
    return missing_df

# ============================================================================
# PART 2: DATA CLEANING AND PREPARATION
# ============================================================================

def clean_data(df):
    """Clean and prepare the data for analysis"""
    print("\n" + "="*60)
    print("PART 2: DATA CLEANING")
    print("="*60)
    
    df_clean = df.copy()
    
    # Convert publish_time to datetime
    print("\nConverting publish_time to datetime...")
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    
    # Extract year from publication date
    print("Extracting year from publication date...")
    df_clean['year'] = df_clean['publish_time'].dt.year
    
    # Create abstract word count column
    print("Creating abstract word count...")
    df_clean['abstract_word_count'] = df_clean['abstract'].apply(
        lambda x: len(str(x).split()) if pd.notna(x) else 0
    )
    
    # Create title word count column
    print("Creating title word count...")
    df_clean['title_word_count'] = df_clean['title'].apply(
        lambda x: len(str(x).split()) if pd.notna(x) else 0
    )
    
    # Remove rows where both title and abstract are missing (not useful for analysis)
    print("\nRemoving rows with missing title and abstract...")
    initial_rows = len(df_clean)
    df_clean = df_clean[df_clean['title'].notna() | df_clean['abstract'].notna()]
    removed = initial_rows - len(df_clean)
    print(f"  Removed {removed:,} rows ({removed/initial_rows*100:.2f}%)")
    
    print(f"\nCleaned dataset shape: {df_clean.shape}")
    
    return df_clean

# ============================================================================
# PART 3: DATA ANALYSIS AND VISUALIZATION
# ============================================================================

def analyze_publications_by_year(df):
    """Count papers by publication year"""
    print("\n" + "="*60)
    print("PART 3: ANALYSIS - Publications by Year")
    print("="*60)
    
    year_counts = df['year'].value_counts().sort_index()
    year_counts = year_counts[year_counts.index.notna()]
    
    print("\nPublications by Year:")
    print(year_counts)
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.bar(year_counts.index.astype(int), year_counts.values, color='steelblue')
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Number of Publications', fontsize=12)
    plt.title('Number of COVID-19 Research Papers by Publication Year', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('publications_by_year.png', dpi=300, bbox_inches='tight')
    print("\nSaved: publications_by_year.png")
    plt.close()
    
    return year_counts

def analyze_top_journals(df, top_n=10):
    """Identify top journals publishing COVID-19 research"""
    print("\n" + "="*60)
    print("PART 3: ANALYSIS - Top Journals")
    print("="*60)
    
    # Count papers by journal
    journal_counts = df['journal'].value_counts().head(top_n)
    
    print(f"\nTop {top_n} Journals:")
    print(journal_counts)
    
    # Visualization
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(journal_counts)), journal_counts.values, color='coral')
    plt.yticks(range(len(journal_counts)), journal_counts.index)
    plt.xlabel('Number of Publications', fontsize=12)
    plt.ylabel('Journal', fontsize=12)
    plt.title(f'Top {top_n} Journals Publishing COVID-19 Research', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('top_journals.png', dpi=300, bbox_inches='tight')
    print("\nSaved: top_journals.png")
    plt.close()
    
    return journal_counts

def analyze_title_words(df):
    """Find most frequent words in titles"""
    print("\n" + "="*60)
    print("PART 3: ANALYSIS - Most Frequent Words in Titles")
    print("="*60)
    
    # Combine all titles
    all_titles = ' '.join(df['title'].dropna().astype(str))
    
    # Simple word frequency (excluding common stop words)
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                  'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be', 
                  'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 
                  'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 
                  'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
                  'covid', '19', 'sars', 'cov', '2', 'coronavirus', 'pandemic'}
    
    words = all_titles.lower().split()
    words = [w.strip('.,!?;:()[]{}"\'-') for w in words if len(w) > 3 and w.lower() not in stop_words]
    
    word_freq = pd.Series(words).value_counts().head(20)
    
    print("\nTop 20 Most Frequent Words in Titles:")
    print(word_freq)
    
    # Word Cloud
    print("\nGenerating word cloud...")
    wordcloud_text = ' '.join(words)
    wordcloud = WordCloud(width=1200, height=600, background_color='white',
                         max_words=100, colormap='viridis').generate(wordcloud_text)
    
    plt.figure(figsize=(15, 8))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud of Paper Titles', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('title_wordcloud.png', dpi=300, bbox_inches='tight')
    print("Saved: title_wordcloud.png")
    plt.close()
    
    # Bar chart of top words
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(word_freq)), word_freq.values, color='mediumseagreen')
    plt.yticks(range(len(word_freq)), word_freq.index)
    plt.xlabel('Frequency', fontsize=12)
    plt.ylabel('Words', fontsize=12)
    plt.title('Top 20 Most Frequent Words in Paper Titles', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('top_title_words.png', dpi=300, bbox_inches='tight')
    print("Saved: top_title_words.png")
    plt.close()
    
    return word_freq

def analyze_papers_by_source(df):
    """Plot distribution of paper counts by source"""
    print("\n" + "="*60)
    print("PART 3: ANALYSIS - Papers by Source")
    print("="*60)
    
    source_counts = df['source_x'].value_counts().head(15)
    
    print("\nTop 15 Sources:")
    print(source_counts)
    
    # Visualization
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(source_counts)), source_counts.values, color='mediumpurple')
    plt.yticks(range(len(source_counts)), source_counts.index)
    plt.xlabel('Number of Papers', fontsize=12)
    plt.ylabel('Source', fontsize=12)
    plt.title('Distribution of Papers by Source', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('papers_by_source.png', dpi=300, bbox_inches='tight')
    print("\nSaved: papers_by_source.png")
    plt.close()
    
    return source_counts

def main():
    """Main function to run the analysis"""
    # Load data
    df = load_data('metadata.csv')
    if df is None:
        return
    
    # Part 1: Basic exploration
    missing_df = basic_exploration(df)
    
    # Part 2: Data cleaning
    df_clean = clean_data(df)
    
    # Part 3: Analysis and visualization
    year_counts = analyze_publications_by_year(df_clean)
    journal_counts = analyze_top_journals(df_clean, top_n=10)
    word_freq = analyze_title_words(df_clean)
    source_counts = analyze_papers_by_source(df_clean)
    
    # Save cleaned data
    print("\n" + "="*60)
    print("Saving cleaned dataset...")
    df_clean.to_csv('metadata_cleaned.csv', index=False)
    print("Saved: metadata_cleaned.csv")
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    print("  - metadata_cleaned.csv")
    print("  - publications_by_year.png")
    print("  - top_journals.png")
    print("  - title_wordcloud.png")
    print("  - top_title_words.png")
    print("  - papers_by_source.png")

if __name__ == "__main__":
    main()
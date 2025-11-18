"""
CORD-19 Data Explorer - Streamlit Application
Part 4: Interactive Web Application
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import numpy as np

# Page configuration
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="📊",
    layout="wide"
)

# Set style
sns.set_style("whitegrid")

# ============================================================================
# LOAD DATA
# ============================================================================

@st.cache_data
def load_data(filepath='metadata_cleaned.csv'):
    """Load the cleaned dataset"""
    try:
        df = pd.read_csv(filepath, low_memory=False)
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time'].dt.year
        return df
    except FileNotFoundError:
        st.error("Error: metadata_cleaned.csv not found. Please run data_analysis.py first.")
        return None

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    st.title("📊 CORD-19 Data Explorer")
    st.markdown("### Simple exploration of COVID-19 research papers")
    st.markdown("---")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Sidebar
    st.sidebar.header("🔧 Filters and Controls")
    
    # Year range filter
    min_year = int(df['year'].min()) if df['year'].notna().any() else 2019
    max_year = int(df['year'].max()) if df['year'].notna().any() else 2022
    
    year_range = st.sidebar.slider(
        "Select Year Range",
        min_value=min_year,
        max_value=max_year,
        value=(2020, max_year),
        step=1
    )
    
    # Filter data by year range
    df_filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    
    # Journal filter
    journals = ['All'] + sorted(df_filtered['journal'].dropna().unique().tolist())[:50]
    selected_journal = st.sidebar.selectbox("Filter by Journal", journals)
    
    if selected_journal != 'All':
        df_filtered = df_filtered[df_filtered['journal'] == selected_journal]
    
    # Display statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Papers", f"{len(df_filtered):,}")
    
    with col2:
        unique_journals = df_filtered['journal'].nunique()
        st.metric("Unique Journals", f"{unique_journals:,}")
    
    with col3:
        avg_abstract_length = df_filtered['abstract_word_count'].mean()
        st.metric("Avg Abstract Length", f"{avg_abstract_length:.0f} words")
    
    with col4:
        papers_with_abstract = df_filtered['abstract'].notna().sum()
        st.metric("Papers with Abstract", f"{papers_with_abstract:,}")
    
    st.markdown("---")
    
    # Tabs for different visualizations
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Publications Over Time",
        "📚 Top Journals",
        "☁️ Word Cloud",
        "📄 Sample Data",
        "📊 Additional Stats"
    ])
    
    # Tab 1: Publications Over Time
    with tab1:
        st.header("Publications by Year")
        
        year_counts = df_filtered['year'].value_counts().sort_index()
        year_counts = year_counts[year_counts.index.notna()]
        
        if len(year_counts) > 0:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.bar(year_counts.index.astype(int), year_counts.values, color='steelblue')
            ax.set_xlabel('Year', fontsize=12)
            ax.set_ylabel('Number of Publications', fontsize=12)
            ax.set_title('Number of COVID-19 Research Papers by Publication Year', 
                        fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.warning("No data available for the selected filters.")
    
    # Tab 2: Top Journals
    with tab2:
        st.header("Top Publishing Journals")
        
        top_n = st.slider("Number of top journals to show", 5, 20, 10)
        
        journal_counts = df_filtered['journal'].value_counts().head(top_n)
        
        if len(journal_counts) > 0:
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.barh(range(len(journal_counts)), journal_counts.values, color='coral')
            ax.set_yticks(range(len(journal_counts)))
            ax.set_yticklabels(journal_counts.index)
            ax.set_xlabel('Number of Publications', fontsize=12)
            ax.set_ylabel('Journal', fontsize=12)
            ax.set_title(f'Top {top_n} Journals Publishing COVID-19 Research', 
                        fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Display as table
            st.subheader("Journal Statistics")
            st.dataframe(journal_counts.reset_index().rename(
                columns={'index': 'Journal', 'journal': 'Count'}
            ), use_container_width=True)
        else:
            st.warning("No data available for the selected filters.")
    
    # Tab 3: Word Cloud
    with tab3:
        st.header("Word Cloud of Paper Titles")
        
        if df_filtered['title'].notna().sum() > 0:
            # Combine all titles
            all_titles = ' '.join(df_filtered['title'].dropna().astype(str))
            
            # Process words
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                          'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be', 
                          'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 
                          'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 
                          'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
                          'covid', '19', 'sars', 'cov', '2', 'coronavirus', 'pandemic'}
            
            words = all_titles.lower().split()
            words = [w.strip('.,!?;:()[]{}"\'-') for w in words 
                    if len(w) > 3 and w.lower() not in stop_words]
            
            if len(words) > 0:
                wordcloud_text = ' '.join(words)
                wordcloud = WordCloud(width=1200, height=600, background_color='white',
                                     max_words=100, colormap='viridis').generate(wordcloud_text)
                
                fig, ax = plt.subplots(figsize=(15, 8))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                ax.set_title('Word Cloud of Paper Titles', fontsize=16, fontweight='bold', pad=20)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                # Top words table
                word_freq = pd.Series(words).value_counts().head(20)
                st.subheader("Top 20 Most Frequent Words")
                st.dataframe(word_freq.reset_index().rename(
                    columns={'index': 'Word', 0: 'Frequency'}
                ), use_container_width=True)
            else:
                st.warning("Not enough words to generate word cloud.")
        else:
            st.warning("No titles available for the selected filters.")
    
    # Tab 4: Sample Data
    with tab4:
        st.header("Sample Data")
        
        num_rows = st.slider("Number of rows to display", 10, 100, 20)
        
        # Select columns to display
        columns_to_show = ['title', 'authors', 'journal', 'publish_time', 'year', 'abstract']
        available_columns = [col for col in columns_to_show if col in df_filtered.columns]
        
        st.dataframe(
            df_filtered[available_columns].head(num_rows),
            use_container_width=True
        )
        
        # Download button
        csv = df_filtered[available_columns].to_csv(index=False)
        st.download_button(
            label="Download filtered data as CSV",
            data=csv,
            file_name="cord19_filtered.csv",
            mime="text/csv"
        )
    
    # Tab 5: Additional Statistics
    with tab5:
        st.header("Additional Statistics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Papers by Source")
            source_counts = df_filtered['source_x'].value_counts().head(10)
            if len(source_counts) > 0:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.barh(range(len(source_counts)), source_counts.values, color='mediumpurple')
                ax.set_yticks(range(len(source_counts)))
                ax.set_yticklabels(source_counts.index)
                ax.set_xlabel('Number of Papers', fontsize=12)
                ax.set_ylabel('Source', fontsize=12)
                ax.set_title('Top 10 Sources', fontsize=14, fontweight='bold')
                ax.invert_yaxis()
                ax.grid(axis='x', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
        
        with col2:
            st.subheader("Abstract Length Distribution")
            if df_filtered['abstract_word_count'].notna().sum() > 0:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.hist(df_filtered['abstract_word_count'], bins=50, color='skyblue', edgecolor='black')
                ax.set_xlabel('Word Count', fontsize=12)
                ax.set_ylabel('Frequency', fontsize=12)
                ax.set_title('Distribution of Abstract Word Counts', fontsize=14, fontweight='bold')
                ax.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
        
        # Missing data summary
        st.subheader("Data Completeness")
        missing_data = df_filtered.isnull().sum()
        missing_pct = (missing_data / len(df_filtered)) * 100
        completeness_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Missing Percentage': missing_pct.values
        })
        completeness_df = completeness_df[completeness_df['Missing Count'] > 0].sort_values(
            'Missing Count', ascending=False
        )
        st.dataframe(completeness_df, use_container_width=True)

if __name__ == "__main__":
    main()
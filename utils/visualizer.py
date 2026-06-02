import os
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

def create_charts_dir(charts_dir="charts"):
    os.makedirs(charts_dir, exist_ok=True)

def plot_retrieval_plotly(df):
    """
    Generates a Plotly bar chart for retrieval metrics (Precision@K, Recall@K, MRR).
    """
    avg_precision = df["precision_at_k"].mean()
    avg_recall = df["recall_at_k"].mean()
    avg_mrr = df["mrr"].mean()
    
    fig = go.Figure(data=[
        go.Bar(
            x=["Precision@K", "Recall@K", "MRR"],
            y=[avg_precision, avg_recall, avg_mrr],
            text=[f"{avg_precision:.2f}", f"{avg_recall:.2f}", f"{avg_mrr:.2f}"],
            textposition='auto',
            marker_color=['#1F77B4', '#FF7F0E', '#2CA02C'],
            opacity=0.85
        )
    ])
    
    fig.update_layout(
        title="Average Retrieval Accuracy",
        yaxis=dict(title="Score", range=[0, 1.05]),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#E0E0E0"),
        height=350,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_quality_plotly(df):
    """
    Generates a Plotly bar chart for answer quality metrics (Faithfulness, Relevancy, Context Precision, Answer Similarity).
    """
    avg_faith = df["faithfulness"].mean()
    avg_rel = df["relevancy"].mean()
    avg_prec = df["context_precision"].mean()
    avg_sim = df["answer_similarity"].mean()
    
    fig = go.Figure(data=[
        go.Bar(
            x=["Faithfulness", "Relevancy", "Context Precision", "Answer Similarity"],
            y=[avg_faith, avg_rel, avg_prec, avg_sim],
            text=[f"{avg_faith:.2f}", f"{avg_rel:.2f}", f"{avg_prec:.2f}", f"{avg_sim:.2f}"],
            textposition='auto',
            marker_color=['#9467BD', '#8C564B', '#E377C2', '#BCBD22'],
            opacity=0.85
        )
    ])
    
    fig.update_layout(
        title="Average Answer Quality Scores",
        yaxis=dict(title="Score", range=[0, 1.05]),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#E0E0E0"),
        height=350,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_latency_plotly(df):
    """
    Generates a Plotly scatter/line chart for query latency.
    """
    fig = px.line(
        df, 
        x="query_id", 
        y="latency_sec",
        labels={"query_id": "Query ID", "latency_sec": "Latency (seconds)"},
        title="Query Latency Performance",
        markers=True
    )
    fig.update_traces(line_color="#17BECF", marker=dict(size=8, color="#D62728"))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#E0E0E0"),
        height=300,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_all_matplotlib_and_save(df, save_dir="charts"):
    """
    Generates a high-quality static dashboard using Matplotlib
    and saves it as a PNG file for PDF reports.
    """
    create_charts_dir(save_dir)
    
    # 2x2 Subplots
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("RAG Evaluation Metrics Dashboard", fontsize=16, fontweight='bold')
    
    # Theme configuration
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['axes.edgecolor'] = '#CCCCCC'
    
    # 1. Retrieval Accuracy
    avg_precision = df["precision_at_k"].mean()
    avg_recall = df["recall_at_k"].mean()
    avg_mrr = df["mrr"].mean()
    
    axs[0, 0].bar(["Precision@K", "Recall@K", "MRR"], [avg_precision, avg_recall, avg_mrr], color=['#1F77B4', '#FF7F0E', '#2CA02C'])
    axs[0, 0].set_title("Retrieval Accuracy", fontweight='bold')
    axs[0, 0].set_ylim(0, 1.1)
    for index, value in enumerate([avg_precision, avg_recall, avg_mrr]):
        axs[0, 0].text(index, value + 0.02, f"{value:.2f}", ha='center', fontweight='bold')
        
    # 2. Answer Quality
    avg_faith = df["faithfulness"].mean()
    avg_rel = df["relevancy"].mean()
    avg_prec = df["context_precision"].mean()
    avg_sim = df["answer_similarity"].mean()
    
    axs[0, 1].bar(["Faith", "Relevancy", "Ctx Prec", "Ans Sim"], [avg_faith, avg_rel, avg_prec, avg_sim], color=['#9467BD', '#8C564B', '#E377C2', '#BCBD22'])
    axs[0, 1].set_title("Answer Quality Scores", fontweight='bold')
    axs[0, 1].set_ylim(0, 1.1)
    for index, value in enumerate([avg_faith, avg_rel, avg_prec, avg_sim]):
        axs[0, 1].text(index, value + 0.02, f"{value:.2f}", ha='center', fontweight='bold')

    # 3. Latency Line
    axs[1, 0].plot(df["query_id"], df["latency_sec"], marker='o', color='#17BECF', linewidth=2, markersize=6)
    axs[1, 0].set_title("Query Latency (seconds)", fontweight='bold')
    axs[1, 0].set_xlabel("Query ID")
    axs[1, 0].set_ylabel("Seconds")
    axs[1, 0].grid(True, linestyle='--', alpha=0.5)

    # 4. Score distribution (Box plot)
    score_data = [df["faithfulness"], df["relevancy"], df["answer_similarity"]]
    axs[1, 1].boxplot(score_data, labels=["Faithfulness", "Relevancy", "Similarity"])
    axs[1, 1].set_title("Score Distributions", fontweight='bold')
    axs[1, 1].set_ylim(0, 1.1)
    axs[1, 1].grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "summary_metrics.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path

import matplotlib
matplotlib.use("Agg")  # Prevents GUI/threading crashes in Gradio
import matplotlib.pyplot as plt
import gradio as gr
import pandas as pd
import seaborn as sns
import ollama


def eda_analysis(file_path):
    # Auto-detect comma vs semicolon delimiter (bank.csv uses ';')
    df = pd.read_csv(file_path, sep=None, engine="python")

    for col in df.select_dtypes(include=["number"]).columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include=["object"]).columns:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])

    # Cleaner, compact summary for faster LLM processing
    num_summary = df.describe().round(2).to_string()
    cat_summary = df.describe(include=["object"]).to_string()
    summary = f"Shape: {df.shape}\n\nNumeric:\n{num_summary}\n\nCategorical:\n{cat_summary}"

    # Generate plots first so they appear immediately
    plot_paths = generate_visualizations(df)
    yield "Generating AI insights... (charts ready below)", plot_paths

    # Generate LLM insights
    insights = generate_ai_insights(summary)
    report = f"Data Loaded Successfully! ({df.shape[0]} rows, {df.shape[1]} columns)\n\nAI Insights:\n{insights}\n\nSummary:\n{summary}"
    yield report, plot_paths


def generate_ai_insights(df_summary):
    prompt = (
        "Provide 5 concise, high-impact bullet points of EDA insights "
        f"for this dataset summary:\n\n{df_summary}"
    )

    response = ollama.chat(
        model="qwen3:4B",
        messages=[{"role": "user", "content": prompt}],
        think=False,  # Disables slow Qwen3 internal reasoning loop
        options={"num_predict": 450}
    )

    return response["message"]["content"]


def generate_visualizations(df):
    plot_paths = []

    # Histograms for Numeric Columns (kde=False is 5x faster)
    for col in df.select_dtypes(include=["number"]).columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df[col], bins=30, kde=False, ax=ax)
        ax.set_title(f"Distribution of {col}")
        path = f"{col}_distribution.png"
        fig.savefig(path, bbox_inches="tight")
        plot_paths.append(path)
        plt.close(fig)

    # Bar Charts for Categorical Columns
    for col in df.select_dtypes(include=["object"]).columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        df[col].value_counts().head(15).plot(kind="bar", edgecolor="black", ax=ax)
        ax.set_title(f"Bar Chart - {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        plt.xticks(rotation=45)
        path = f"{col}_barchart.png"
        fig.savefig(path, bbox_inches="tight")
        plot_paths.append(path)
        plt.close(fig)

    return plot_paths


demo = gr.Interface(
    fn=eda_analysis,
    inputs=gr.File(type="filepath"),
    outputs=[
        gr.Textbox(label="EDA Report", lines=15),
        gr.Gallery(label="Data Visualization", columns=3)
    ],
    title="LLM-Powered EDA",
    description="Upload CSV file and get automated EDA insights"
)

demo.launch(share=True)
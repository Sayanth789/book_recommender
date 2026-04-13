import pandas as pd
import numpy as np
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

import gradio as gr

load_dotenv()

# -------------------------
# Load data
# -------------------------
books = pd.read_csv("books_with_emotions.csv")

books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
books["large_thumbnail"] = np.where(
    books["large_thumbnail"].isna(),
    "cover-not-found.jpg",
    books["large_thumbnail"],
)

# -------------------------
# Create documents (IMPORTANT FIX)
# -------------------------
documents = []

for _, row in books.iterrows():
    contents = str(row["description"])  # ensure string

    doc = Document(
        page_content=contents,
        metadata={"isbn13": row["isbn13"]}
    )

    documents.append(doc)

# -------------------------
# Embeddings
# -------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------
# Vector DB
# -------------------------
db_books = Chroma.from_documents(documents, embeddings)

# -------------------------
# Recommendation logic
# -------------------------
def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
):

    recs = db_books.similarity_search(query, k=initial_top_k)

    # ✅ FIX: use metadata instead of parsing text
    books_list = [rec.metadata["isbn13"] for rec in recs]

    book_recs = books[books["isbn13"].isin(books_list)].head(initial_top_k)

    if category != "All":
        book_recs = book_recs[
            book_recs["simple_categories"] == category
        ].head(final_top_k)
    else:
        book_recs = book_recs.head(final_top_k)

    if tone != "All":
        if tone == "Happy":
            book_recs.sort_values(by="joy", ascending=False, inplace=True)
        elif tone == "Surprising":
            book_recs.sort_values(by="surprise", ascending=False, inplace=True)
        elif tone == "Angry":
            book_recs.sort_values(by="anger", ascending=False, inplace=True)
        elif tone == "Suspenseful":
            book_recs.sort_values(by="fear", ascending=False, inplace=True)
        elif tone == "Sad":
            book_recs.sort_values(by="sadness", ascending=False, inplace=True)

    return book_recs


def recommend_books(query: str, category: str, tone: str):

    docs = db_books.similarity_search(query, k=5)

    debug_text = "\n\n".join(
        [f"{i+1}. {doc.page_content[:200]}" for i, doc in enumerate(docs)]
    )

    recommendations = retrieve_semantic_recommendations(query, category, tone)

    results = []

    for _, row in recommendations.iterrows():
        description = str(row["description"])
        truncated_description = " ".join(description.split()[:30]) + "..."

        authors_split = row["authors"].split(";")
        if len(authors_split) == 2:
            authors_str = f"{authors_split[0]} and {authors_split[1]}"
        elif len(authors_split) > 2:
            authors_str = f"{', '.join(authors_split[:-1])}, and {authors_split[-1]}"
        else:
            authors_str = row["authors"]

        caption = f"{row['title']} by {authors_str}: {truncated_description}"
        results.append((row["large_thumbnail"], caption))

    return results, debug_text


# -------------------------
# UI
# -------------------------
categories = ["All"] + sorted(books["simple_categories"].unique())
tones = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

with gr.Blocks() as dashboard:   # removed deprecated theme warning
    gr.Markdown("# Semantic Book Recommender")

    with gr.Row():
        user_query = gr.Textbox(
            label="Describe a book:",
            placeholder="e.g., A story about forgiveness"
        )
        category_dropdown = gr.Dropdown(
            choices=categories, label="Category", value="All"
        )
        tone_dropdown = gr.Dropdown(
            choices=tones, label="Tone", value="All"
        )
        submit_button = gr.Button("Find recommendations")

    gr.Markdown("## Recommendations")
    output_gallery = gr.Gallery(label="Recommended books", columns=8, rows=2)
    debug_output = gr.Textbox(label="Retrieved Chunks", lines=10)

    submit_button.click(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=[output_gallery, debug_output]
    )

# -------------------------
# Run app
# -------------------------
if __name__ == "__main__":
    dashboard.launch()

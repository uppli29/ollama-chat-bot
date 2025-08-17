from memory import MemoryStore
import numpy as np
import umap.umap_ as umap
import matplotlib.pyplot as plt
import seaborn as sns

# Initialize memory store
memory = MemoryStore(persist_dir=".memory_store")

# Sample texts with different topics
texts = [
    "Dogs are loyal pets",
    "Cats love to sleep",
    "Python is a programming language",
    "JavaScript is used for web development",
    "Dogs like to play fetch",
    "Cats are independent animals",
    "Ruby is an object-oriented language",
    "TypeScript adds types to JavaScript"
]

# Get embeddings for all texts
embeddings = []
for text in texts:
    # Use the embedding function directly
    embedding = memory.embedding_fn([text])[0]
    embeddings.append(embedding)

# Convert to numpy array
embeddings_array = np.array(embeddings)

# Reduce dimensions for visualization using UMAP
reducer = umap.UMAP(n_components=2, random_state=42)
embeddings_2d = reducer.fit_transform(embeddings_array)

# Create plot
plt.figure(figsize=(10, 8))
sns.scatterplot(x=embeddings_2d[:, 0], y=embeddings_2d[:, 1])

# Add labels for each point
for i, text in enumerate(texts):
    plt.annotate(text[:20] + "...", (embeddings_2d[i, 0], embeddings_2d[i, 1]))

plt.title("2D Visualization of Text Embeddings")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")

# Add a tight layout and display
plt.tight_layout()
plt.show()

import numpy as np
import faiss

"""
1. Create 20 vectors.
2. Add them to a FAISS `IndexFlatL2` index.
3. Execute a search query.
4. Return the top 3 results.
5. Save the index to disk.
6. Reload it and repeat the search.
7. Then, do the same using `IndexFlatIP`.
8. Observe the differences in the results and scores.
"""

dimension = 4

# 4 dimensional vectors
vectors = np.random.rand(20, dimension).astype('float32')

# build the index
index = faiss.IndexFlatL2(dimension)

index.add(vectors)

print("Number of vectors in index:")
print(index.ntotal)

query=np.random.rand(1, dimension).astype('float32')

k = 3
distances, indices = index.search(query, k)

faiss.write_index(index, "vectors.index")
print("Index saved. Vectors in index:", index.ntotal)

loaded_index = faiss.read_index("vectors.index")
print("Loaded index. Vectors in loaded index:", loaded_index.ntotal)

query2 = np.random.rand(1, dimension).astype('float32')
distances2, indices2 = loaded_index.search(query2, k)

index_ip = faiss.IndexFlatIP(dimension)

index_ip.add(vectors)

scores, indices_ip = index_ip.search(query, k)

print("\n--- IndexFlatIP ---")
print("Indices (IP):", indices_ip)
print("Scores (IP):", scores)

"""
Additional Task
Create a simple Metadata Store:
metadata = {
0: "Diabetes is a chronic condition.",
1: "Treatment includes medication.",
2: "Healthy diet is important.",
}
After a FAISS search (Indices: [1, 0, 2]), print the corresponding texts.
"""

metadata = {
    0: "Diabetes is a chronic condition.",
    1: "Treatment includes medication.",
    2: "Healthy diet is important.",
}

retrieved_indices = [1, 0, 2]

print("\n--- Metadata Store ---")
for idx in retrieved_indices:
    print(f"Index {idx}: {metadata[idx]}")
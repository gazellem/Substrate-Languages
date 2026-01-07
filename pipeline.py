import pandas as pd
import numpy as np
import networkx as nx
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr
import community as community_louvain

# =========================
# Load datasets
# =========================

INV  = pd.read_csv("data/phoneme_inventory.csv")
META = pd.read_csv("data/languages_metadata.csv")
SEQ  = pd.read_csv("data/phoneme_sequences.csv")

# =========================
# 1. Inventory Vector Space
# =========================

print("Building phoneme vector space...")

mat = pd.crosstab(INV["lang_id"], INV["phoneme"])
X = normalize(mat.values)
langs = mat.index.tolist()
sim = cosine_similarity(X)

SIM = pd.DataFrame(sim, index=langs, columns=langs)

# =========================
# 2. Build Similarity Network
# =========================

print("Building similarity network...")

G = nx.Graph()
for i,a in enumerate(langs):
    for j,b in enumerate(langs):
        if j > i and SIM.loc[a,b] > 0.35:
            G.add_edge(a,b,weight=float(SIM.loc[a,b]))

print("Nodes:",G.number_of_nodes(),"Edges:",G.number_of_edges())

# =========================
# 3. Community Detection
# =========================

print("Detecting phonological communities...")
partition = community_louvain.best_partition(G)
META["community"] = META["lang_id"].map(partition)

print(META[["name","lang_id","community"]])

# =========================
# 4. Phonotactic n-grams
# =========================

print("Training phonotactic models...")

def ngrams(seq,n=3):
    s = seq.split()
    s = ["<s>"]*(n-1)+s+["</s>"]
    return [tuple(s[i:i+n]) for i in range(len(s)-n+1)]

models = {}
for lid,grp in SEQ.groupby("lang_id"):
    counts = {}
    for s in grp["sequence"]:
        for ng in ngrams(s):
            counts[ng] = counts.get(ng,0)+1
    total = sum(counts.values())
    models[lid] = {k:v/total for k,v in counts.items()}

# =========================
# 5. KL distance
# =========================

print("Computing phonotactic KL distances...")

def KL(p,q):
    eps=1e-9
    return sum(p[k]*np.log((p[k]+eps)/(q.get(k,eps)+eps)) for k in p)

KLmat = pd.DataFrame(index=langs,columns=langs)

for a in langs:
    for b in langs:
        if a!=b:
            KLmat.loc[a,b] = (KL(models[a],models[b]) + KL(models[b],models[a]))/2

print(KLmat)

# =========================
# 6. Geography correlation
# =========================

META["deg"] = META["lang_id"].map(nx.degree_centrality(G))
rho,p = spearmanr(META["deg"], META["lat"])
print("Centrality vs Latitude Spearman:",rho,p)

print("\nPipeline finished.")

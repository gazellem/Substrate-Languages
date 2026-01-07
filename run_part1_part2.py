from pathlib import Path
import pandas as pd

from src.distance_model import (
    build_language_feature_matrix,
    cosine_distance,
    jaccard_distance,
    phonotactic_kl_distance,
    optimize_weights_by_group_cv,
)

from src.network_models import (
    genetic_network_from_distance,
    add_substrate_layer,
    louvain_partition_and_modularity,
    compute_network_metrics,
)

DATA = Path("data")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def main():
    # Inputs you already created earlier
    inv = pd.read_csv(DATA / "phoneme_inventory_numeric.csv")
    meta = pd.read_csv(DATA / "languages_metadata.csv")
    seq = pd.read_csv(DATA / "phoneme_sequences.csv")

    # Needed for substrate network variant
    sub_edges = pd.read_csv(DATA / "substrate_edges.csv")

    # Keep only tokenized sequences (contains spaces)
    seq = seq[seq["sequence"].astype(str).str.contains(" ")].copy()

    # ---------------------------
    # Part 1: Full distance model + weight optimization
    # ---------------------------
    print("== Part 1: Building distance components ==")

    lang_feat = build_language_feature_matrix(inv)
    D_feat = cosine_distance(lang_feat)
    D_jac = jaccard_distance(inv)
    D_kl  = phonotactic_kl_distance(seq, n=3, alpha=0.5)

    print("Optimizing weights via group CV (branch → fallback family)...")
    res = optimize_weights_by_group_cv(
        meta=meta,
        D_feat=D_feat,
        D_jac=D_jac,
        D_kl=D_kl,
        group_col_primary="branch",
        group_col_fallback="family",
        n_splits=3,
        seed=7,
    )

    print(f"Best weights: (feat, jaccard, kl) = {res.best_weights} with CV AUC = {res.best_cv_auc:.3f}")

    res.per_weight_auc.to_csv(OUT / "weight_search_results.csv", index=False)
    res.combined_distance.to_csv(OUT / "combined_distance.csv")

    # ---------------------------
    # Part 2: Two networks + metrics + modularity comparison
    # ---------------------------
    print("\n== Part 2: Building networks ==")

    G_gen = genetic_network_from_distance(res.combined_distance, top_k=10)
    part_gen, Q_gen = louvain_partition_and_modularity(G_gen)
    print(f"Genetic-only modularity: {Q_gen:.3f}")

    G_sub = add_substrate_layer(G_gen, sub_edges)
    part_sub, Q_sub = louvain_partition_and_modularity(G_sub)
    print(f"Substrate-inclusive modularity: {Q_sub:.3f}")

    # modularity comparison (exactly as you asked)
    delta_Q = Q_sub - Q_gen
    pd.DataFrame([{
        "Q_genetic": Q_gen,
        "Q_substrate": Q_sub,
        "delta_Q": delta_Q
    }]).to_csv(OUT / "modularity_comparison.csv", index=False)

    # metrics tables
    m_gen = compute_network_metrics(G_gen)
    m_sub = compute_network_metrics(G_sub)

    m_gen.to_csv(OUT / "network_metrics_genetic.csv", index=False)
    m_sub.to_csv(OUT / "network_metrics_substrate.csv", index=False)

    # communities
    pd.Series(part_gen, name="community").to_csv(OUT / "communities_genetic.csv")
    pd.Series(part_sub, name="community").to_csv(OUT / "communities_substrate.csv")

    print("\nDONE. Check outputs/:")
    print("- combined_distance.csv")
    print("- weight_search_results.csv")
    print("- network_metrics_genetic.csv / network_metrics_substrate.csv")
    print("- modularity_comparison.csv")
    print("- communities_genetic.csv / communities_substrate.csv")

if __name__ == "__main__":
    main()

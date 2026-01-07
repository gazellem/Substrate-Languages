"""
Part 3: Statistical Testing
Runs hypothesis tests for substrate effects on network structure
"""

from pathlib import Path
import pandas as pd
import networkx as nx

from src.statistical_tests import (
    run_all_statistical_tests,
    permutation_test_modularity,
    compute_phonological_complexity_score,
    spearman_centrality_correlation
)

from src.network_models import (
    genetic_network_from_distance,
    add_substrate_layer,
    louvain_partition_and_modularity
)

DATA = Path("data")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def main():
    print("=" * 70)
    print("PART 3: STATISTICAL TESTING")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    inv = pd.read_csv(DATA / "phoneme_inventory_numeric.csv")
    seq = pd.read_csv(DATA / "phoneme_sequences.csv")
    sub_edges = pd.read_csv(DATA / "substrate_edges.csv")
    combined_dist = pd.read_csv(OUT / "combined_distance.csv", index_col=0)
    network_metrics_genetic = pd.read_csv(OUT / "network_metrics_genetic.csv")
    network_metrics_substrate = pd.read_csv(OUT / "network_metrics_substrate.csv")
    
    # Rebuild networks (needed for permutation test)
    print("Rebuilding networks...")
    G_gen = genetic_network_from_distance(combined_dist, top_k=10)
    G_sub = add_substrate_layer(G_gen, sub_edges)
    
    # ---------------------------
    # Test 1: Permutation Test for Modularity
    # ---------------------------
    print("\n" + "=" * 70)
    print("TEST 1: PERMUTATION TEST - Modularity Improvement")
    print("=" * 70)
    print("Hypothesis: Substrate contacts significantly improve modularity")
    print(f"Running {1000} permutations...")
    
    perm_result = permutation_test_modularity(
        G_gen, G_sub, sub_edges, n_permutations=1000, seed=42
    )
    
    print(f"\nObserved modularity improvement: {perm_result.observed_difference:.4f}")
    print(f"P-value: {perm_result.p_value:.4f}")
    print(f"Null distribution mean: {perm_result.null_distribution.mean():.4f}")
    print(f"Null distribution std: {perm_result.null_distribution.std():.4f}")
    
    if perm_result.p_value < 0.05:
        print("✓ SIGNIFICANT: Substrate effect is NOT due to random chance (p < 0.05)")
    else:
        print("✗ NOT SIGNIFICANT: Cannot reject null hypothesis (p >= 0.05)")
    
    # Save results
    perm_df = pd.DataFrame([{
        'observed_difference': perm_result.observed_difference,
        'p_value': perm_result.p_value,
        'n_permutations': perm_result.n_permutations,
        'null_mean': perm_result.null_distribution.mean(),
        'null_std': perm_result.null_distribution.std()
    }])
    perm_df.to_csv(OUT / "permutation_test_results.csv", index=False)
    
    # Save null distribution
    null_df = pd.DataFrame({
        'permutation': range(len(perm_result.null_distribution)),
        'modularity_difference': perm_result.null_distribution
    })
    null_df.to_csv(OUT / "permutation_null_distribution.csv", index=False)
    
    # ---------------------------
    # Test 2: Phonological Complexity Scores
    # ---------------------------
    print("\n" + "=" * 70)
    print("TEST 2: PHONOLOGICAL COMPLEXITY SCORES")
    print("=" * 70)
    
    complexity = compute_phonological_complexity_score(inv, seq)
    print("\nComplexity scores by language:")
    print(complexity.sort_values('complexity_score', ascending=False))
    
    complexity.to_csv(OUT / "phonological_complexity_scores.csv")
    
    # ---------------------------
    # Test 3: Spearman Correlation (Centrality vs Complexity)
    # ---------------------------
    print("\n" + "=" * 70)
    print("TEST 3: CENTRALITY-COMPLEXITY CORRELATION")
    print("=" * 70)
    print("Hypothesis: Network centrality correlates with phonological complexity")
    
    corr_result = spearman_centrality_correlation(
        network_metrics_substrate,
        complexity,
        'betweenness_centrality',
        'complexity_score'
    )
    
    print(f"\nSpearman ρ: {corr_result.correlation:.3f}")
    print(f"P-value: {corr_result.p_value:.4f}")
    print(f"N samples: {corr_result.n_samples}")
    
    if corr_result.p_value < 0.05:
        if corr_result.correlation > 0:
            print("✓ SIGNIFICANT POSITIVE: Higher centrality → higher complexity")
        else:
            print("✓ SIGNIFICANT NEGATIVE: Higher centrality → lower complexity")
    else:
        print("✗ NOT SIGNIFICANT: No clear correlation (p >= 0.05)")
    
    # Save correlation results
    corr_df = pd.DataFrame([{
        'correlation': corr_result.correlation,
        'p_value': corr_result.p_value,
        'n_samples': corr_result.n_samples,
        'method': corr_result.method
    }])
    corr_df.to_csv(OUT / "centrality_complexity_correlation.csv", index=False)
    
    # ---------------------------
    # Summary
    # ---------------------------
    print("\n" + "=" * 70)
    print("STATISTICAL TESTING SUMMARY")
    print("=" * 70)
    
    summary = []
    summary.append(f"1. Permutation Test: p = {perm_result.p_value:.4f} {'✓ SIGNIFICANT' if perm_result.p_value < 0.05 else '✗ NOT SIG'}")
    summary.append(f"2. Centrality-Complexity: ρ = {corr_result.correlation:.3f}, p = {corr_result.p_value:.4f} {'✓ SIGNIFICANT' if corr_result.p_value < 0.05 else '✗ NOT SIG'}")
    
    for line in summary:
        print(line)
    
    print("\n" + "=" * 70)
    print("OUTPUT FILES SAVED:")
    print("=" * 70)
    print("- permutation_test_results.csv")
    print("- permutation_null_distribution.csv")
    print("- phonological_complexity_scores.csv")
    print("- centrality_complexity_correlation.csv")
    print("\nDone!")

if __name__ == "__main__":
    main()
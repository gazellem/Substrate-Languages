"""
Generate all visualizations for the phylogenetic network analysis.
Saves publication-quality plots to visuals/ directory.
"""

from pathlib import Path
import pandas as pd
import numpy as np

from src.visualizations import (
    plot_distance_heatmap,
    plot_modularity_comparison,
    plot_network_centrality,
    plot_complexity_scores,
    plot_substrate_vs_complexity,
    plot_feature_importance,
    plot_chomsky_distribution,
    plot_permutation_test,
    plot_cv_scores
)

DATA = Path("data")
OUT = Path("outputs")
VIS = Path("visuals")
VIS.mkdir(exist_ok=True)

def main():
    print("=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)
    print(f"\nSaving all plots to: {VIS}/")
    
    # ---------------------------
    # 1. Distance Heatmap
    # ---------------------------
    print("\n[1/9] Creating distance heatmap...")
    try:
        dist_matrix = pd.read_csv(OUT / "combined_distance.csv", index_col=0)
        plot_distance_heatmap(dist_matrix, VIS / "01_distance_heatmap.png")
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # 2. Modularity Comparison
    # ---------------------------
    print("\n[2/9] Creating modularity comparison...")
    try:
        modularity = pd.read_csv(OUT / "modularity_comparison.csv")
        plot_modularity_comparison(modularity, VIS / "02_modularity_comparison.png")
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # 3. Network Centrality - Betweenness
    # ---------------------------
    print("\n[3/9] Creating betweenness centrality plot...")
    try:
        network_metrics = pd.read_csv(OUT / "network_metrics_substrate.csv")
        plot_network_centrality(
            network_metrics, 
            VIS / "03_betweenness_centrality.png",
            metric='betweenness_centrality'
        )
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # 4. Network Centrality - Degree
    # ---------------------------
    print("\n[4/9] Creating degree centrality plot...")
    try:
        plot_network_centrality(
            network_metrics, 
            VIS / "04_degree_centrality.png",
            metric='degree_centrality'
        )
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # 5. Phonological Complexity Scores
    # ---------------------------
    print("\n[5/9] Creating complexity scores plot...")
    try:
        complexity = pd.read_csv(OUT / "phonological_complexity_scores.csv", index_col='lang_id')
        plot_complexity_scores(complexity, VIS / "05_complexity_scores.png")
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # 6. Substrate vs Complexity
    # ---------------------------
    print("\n[6/9] Creating substrate vs complexity scatter plot...")
    try:
        chomsky_sub = pd.read_csv(OUT / "chomsky_with_substrates.csv")
        plot_substrate_vs_complexity(chomsky_sub, VIS / "06_substrate_vs_complexity.png")
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # 7. ML Feature Importance
    # ---------------------------
    print("\n[7/9] Creating ML feature importance plot...")
    try:
        feature_imp = pd.read_csv(OUT / "ml_feature_importance_v2.csv")
        plot_feature_importance(feature_imp, VIS / "07_ml_feature_importance.png", top_n=9)
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # 8. Chomsky Rule Distribution
    # ---------------------------
    print("\n[8/9] Creating Chomsky rule distribution plot...")
    try:
        chomsky = pd.read_csv(OUT / "chomsky_classifications.csv")
        plot_chomsky_distribution(chomsky, VIS / "08_chomsky_rule_distribution.png")
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # 9. Permutation Test
    # ---------------------------
    print("\n[9/9] Creating permutation test plot...")
    try:
        perm_null = pd.read_csv(OUT / "permutation_null_distribution.csv")
        perm_results = pd.read_csv(OUT / "permutation_test_results.csv")
        
        null_dist = perm_null['modularity_difference'].values
        observed = perm_results['observed_difference'].iloc[0]
        
        plot_permutation_test(null_dist, observed, VIS / "09_permutation_test.png")
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # ---------------------------
    # Bonus: CV Scores (if exists)
    # ---------------------------
    print("\n[Bonus] Creating cross-validation scores plot...")
    try:
        cv_scores = pd.read_csv(OUT / "ml_cv_scores_v2.csv")
        plot_cv_scores(cv_scores, VIS / "10_cv_scores.png")
    except Exception as e:
        print(f"  Note: CV scores plot skipped (file not found)")
    
    # ---------------------------
    # Summary
    # ---------------------------
    print("\n" + "=" * 70)
    print("VISUALIZATION SUMMARY")
    print("=" * 70)
    
    # Count generated files
    vis_files = list(VIS.glob("*.png"))
    print(f"\nGenerated {len(vis_files)} visualizations in {VIS}/")
    print("\nFiles created:")
    for f in sorted(vis_files):
        print(f"  - {f.name}")
    
    print("\n" + "=" * 70)
    print("All visualizations complete!")
    print("=" * 70)

if __name__ == "__main__":
    main()
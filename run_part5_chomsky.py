"""
Part 5: Chomsky Hierarchy Classification
Classifies phonological systems by grammatical complexity (Type-1, Type-2, Type-3)
Uses complexity scores for finer-grained analysis
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

from src.chomsky_classifier import (
    classify_all_languages,
    classify_language_chomsky,
    get_rule_details
)

DATA = Path("data")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def main():
    print("=" * 70)
    print("PART 5: CHOMSKY HIERARCHY CLASSIFICATION")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    meta = pd.read_csv(DATA / "languages_metadata.csv")
    sub_edges = pd.read_csv(DATA / "substrate_edges.csv")
    network_metrics = pd.read_csv(OUT / "network_metrics_substrate.csv")
    complexity_scores = pd.read_csv(OUT / "phonological_complexity_scores.csv")
    
    # Get language list
    language_ids = meta['lang_id'].tolist()
    
    # ---------------------------
    # Step 1: Classify All Languages
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 1: CHOMSKY HIERARCHY CLASSIFICATION")
    print("=" * 70)
    
    chomsky_results = classify_all_languages(language_ids)
    
    print("\nClassification Results:")
    print(chomsky_results[['lang_id', 'chomsky_type', 'complexity_score', 'n_context_sensitive', 'n_context_free']].to_string(index=False))
    
    # Summary statistics
    print("\n" + "-" * 70)
    print("DISTRIBUTION BY TYPE:")
    print("-" * 70)
    type_counts = chomsky_results['chomsky_type'].value_counts()
    for ctype, count in type_counts.items():
        print(f"  {ctype}: {count} languages ({count/len(chomsky_results)*100:.1f}%)")
    
    print("\n" + "-" * 70)
    print("COMPLEXITY SCORE STATISTICS:")
    print("-" * 70)
    print(f"  Mean: {chomsky_results['complexity_score'].mean():.2f}")
    print(f"  Std Dev: {chomsky_results['complexity_score'].std():.2f}")
    print(f"  Range: {chomsky_results['complexity_score'].min():.1f} - {chomsky_results['complexity_score'].max():.1f}")
    
    # Save classifications
    chomsky_results.to_csv(OUT / "chomsky_classifications.csv", index=False)
    
    # ---------------------------
    # Step 2: Detailed Rule Breakdown
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 2: PHONOLOGICAL RULE DETAILS")
    print("=" * 70)
    
    all_rules = []
    for lang_id in language_ids:
        rules = get_rule_details(lang_id)
        if not rules.empty:
            rules['lang_id'] = lang_id
            all_rules.append(rules)
    
    if all_rules:
        rules_df = pd.concat(all_rules, ignore_index=True)
        rules_df = rules_df[['lang_id', 'rule_name', 'rule_type', 'context_required', 'description']]
        rules_df.to_csv(OUT / "phonological_rules_detailed.csv", index=False)
        
        print(f"\nTotal phonological rules catalogued: {len(rules_df)}")
        print(f"Type-1 (Context-Sensitive): {(rules_df['rule_type'] == 'Type-1').sum()}")
        print(f"Type-2 (Context-Free): {(rules_df['rule_type'] == 'Type-2').sum()}")
    
    # ---------------------------
    # Step 3: Substrate vs Complexity Score
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 3: SUBSTRATE INFLUENCE ON COMPLEXITY")
    print("=" * 70)
    print("Hypothesis: Languages with more substrate contacts have higher complexity scores")
    
    # Count substrates per language
    substrate_counts = sub_edges.groupby('target').size().to_dict()
    chomsky_results['substrate_count'] = chomsky_results['lang_id'].map(lambda x: substrate_counts.get(x, 0))
    
    print("\nSubstrate Count vs Complexity Score:")
    print(chomsky_results[['lang_id', 'substrate_count', 'complexity_score']].sort_values('complexity_score', ascending=False).to_string(index=False))
    
    # Correlation: substrate count vs complexity score
    if chomsky_results['complexity_score'].std() > 0:
        corr_sub, p_sub = spearmanr(chomsky_results['substrate_count'], chomsky_results['complexity_score'])
        
        print(f"\nSpearman correlation (substrate count vs complexity score):")
        print(f"  Correlation: {corr_sub:.3f}")
        print(f"  P-value: {p_sub:.4f}")
        
        if p_sub < 0.05:
            if corr_sub > 0:
                print("  SIGNIFICANT: More substrates correlate with higher complexity")
            else:
                print("  SIGNIFICANT: More substrates correlate with lower complexity")
        else:
            print("  NOT SIGNIFICANT: No clear correlation (p >= 0.05)")
    else:
        print("\nCorrelation SKIPPED: No variance in complexity scores")
        corr_sub = np.nan
        p_sub = np.nan
    
    # ---------------------------
    # Step 4: Network Centrality vs Complexity
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 4: NETWORK POSITION VS COMPLEXITY")
    print("=" * 70)
    print("Hypothesis: Central languages have higher grammatical complexity")
    
    # Merge with network metrics
    language_metrics = network_metrics[network_metrics['kind'] == 'language'].copy()
    merged = chomsky_results.merge(
        language_metrics[['node', 'betweenness_centrality', 'degree_centrality']],
        left_on='lang_id',
        right_on='node',
        how='inner'
    )
    
    # Correlation: betweenness vs complexity score
    if len(merged) >= 3 and merged['complexity_score'].std() > 0:
        corr_bet, p_bet = spearmanr(merged['betweenness_centrality'], merged['complexity_score'])
        print(f"\nBetweenness Centrality vs Complexity Score:")
        print(f"  Spearman rho: {corr_bet:.3f}")
        print(f"  P-value: {p_bet:.4f}")
        
        if p_bet < 0.05:
            print(f"  SIGNIFICANT: Network centrality predicts complexity")
        else:
            print(f"  NOT SIGNIFICANT: No clear relationship")
        
        # Correlation: degree vs complexity score
        corr_deg, p_deg = spearmanr(merged['degree_centrality'], merged['complexity_score'])
        print(f"\nDegree Centrality vs Complexity Score:")
        print(f"  Spearman rho: {corr_deg:.3f}")
        print(f"  P-value: {p_deg:.4f}")
    else:
        print("\nCorrelation analysis SKIPPED: Insufficient variance")
        corr_bet = np.nan
        p_bet = np.nan
        corr_deg = np.nan
        p_deg = np.nan
    
    # ---------------------------
    # Save Analysis Results
    # ---------------------------
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)
    
    # Save merged data with all info
    chomsky_results.to_csv(OUT / "chomsky_with_substrates.csv", index=False)
    
    if len(merged) > 0:
        merged.to_csv(OUT / "chomsky_with_network_metrics.csv", index=False)
    
    # Summary statistics
    summary = pd.DataFrame([{
        'n_languages': len(chomsky_results),
        'n_type1': (chomsky_results['chomsky_level'] == 1).sum(),
        'n_type2': (chomsky_results['chomsky_level'] == 2).sum(),
        'n_type3': (chomsky_results['chomsky_level'] == 3).sum(),
        'mean_complexity_score': chomsky_results['complexity_score'].mean(),
        'std_complexity_score': chomsky_results['complexity_score'].std(),
        'correlation_substrate_complexity': corr_sub if not np.isnan(corr_sub) else None,
        'p_value_substrate_complexity': p_sub if not np.isnan(p_sub) else None,
        'correlation_centrality_complexity': corr_bet if 'corr_bet' in locals() and not np.isnan(corr_bet) else None,
        'p_value_centrality_complexity': p_bet if 'p_bet' in locals() and not np.isnan(p_bet) else None,
    }])
    summary.to_csv(OUT / "chomsky_summary.csv", index=False)
    
    print("\nFiles saved:")
    print("- chomsky_classifications.csv")
    print("- phonological_rules_detailed.csv")
    print("- chomsky_with_substrates.csv")
    print("- chomsky_with_network_metrics.csv")
    print("- chomsky_summary.csv")
    
    # ---------------------------
    # Final Summary
    # ---------------------------
    print("\n" + "=" * 70)
    print("CHOMSKY HIERARCHY ANALYSIS SUMMARY")
    print("=" * 70)
    
    print(f"\nLanguages classified: {len(chomsky_results)}")
    print(f"Complexity scores: {chomsky_results['complexity_score'].min():.1f} - {chomsky_results['complexity_score'].max():.1f}")
    print(f"Mean complexity: {chomsky_results['complexity_score'].mean():.2f}")
    
    if not np.isnan(corr_sub):
        print(f"\nSubstrate correlation: {corr_sub:.3f} (p = {p_sub:.4f})")
    
    if 'corr_bet' in locals() and not np.isnan(corr_bet):
        print(f"Centrality correlation: {corr_bet:.3f} (p = {p_bet:.4f})")
    
    print("\nChomsky Hierarchy classification complete!")
    print("All core analyses from your proposal are now finished.")

if __name__ == "__main__":
    main()
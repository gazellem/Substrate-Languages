"""
Part 4 v2: Machine Learning - Substrate STRENGTH Prediction
Predicts number of substrates instead of binary presence
"""

from pathlib import Path
import pandas as pd
import numpy as np

from src.ml_classifier_v2 import (
    extract_ml_features,
    train_substrate_strength_predictor
)

DATA = Path("data")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def main():
    print("=" * 70)
    print("PART 4 v2: MACHINE LEARNING - SUBSTRATE STRENGTH PREDICTION")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    inv = pd.read_csv(DATA / "phoneme_inventory_numeric.csv")
    seq = pd.read_csv(DATA / "phoneme_sequences.csv")
    meta = pd.read_csv(DATA / "languages_metadata.csv")
    sub_edges = pd.read_csv(DATA / "substrate_edges.csv")
    
    # Load previous results
    complexity = pd.read_csv(OUT / "phonological_complexity_scores.csv", index_col='lang_id')
    network_metrics = pd.read_csv(OUT / "network_metrics_substrate.csv")
    
    # ---------------------------
    # Step 1: Feature Extraction
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 1: FEATURE EXTRACTION")
    print("=" * 70)
    
    features = extract_ml_features(
        inventory=inv,
        sequences=seq,
        complexity_scores=complexity,
        network_metrics=network_metrics,
        metadata=meta
    )
    
    print(f"\nExtracted {len(features.columns)} features for {len(features)} languages:")
    print(features.columns.tolist())
    
    # Save features
    features.to_csv(OUT / "ml_features_v2.csv")
    
    # ---------------------------
    # Step 2: Train Regressor
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 2: RANDOM FOREST REGRESSOR TRAINING")
    print("=" * 70)
    print("Target: Predict substrate STRENGTH (number of substrates)")
    
    result = train_substrate_strength_predictor(
        features=features,
        substrate_edges=sub_edges,
        n_estimators=100,
        random_state=42
    )
    
    # ---------------------------
    # Step 3: Results Analysis
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 3: PREDICTION RESULTS")
    print("=" * 70)
    
    print(f"\nMean Absolute Error (MAE): {result.mae:.3f}")
    print(f"Root Mean Squared Error (RMSE): {result.rmse:.3f}")
    print(f"R-squared Score: {result.r2:.3f}")
    print(f"Cross-Validation MAE: {result.cv_scores.mean():.3f} (+/- {result.cv_scores.std():.3f})")
    
    # Interpretation
    print(f"\nINTERPRETATION:")
    if result.mae < 0.5:
        print(f"  EXCELLENT: Average prediction error < 0.5 substrates")
    elif result.mae < 1.0:
        print(f"  GOOD: Average prediction error < 1 substrate")
    else:
        print(f"  MODERATE: Average prediction error > 1 substrate")
    
    if result.r2 > 0.7:
        print(f"  STRONG: Model explains {result.r2*100:.1f}% of variance")
    elif result.r2 > 0.5:
        print(f"  MODERATE: Model explains {result.r2*100:.1f}% of variance")
    else:
        print(f"  WEAK: Model explains only {result.r2*100:.1f}% of variance")
    
    # ---------------------------
    # Step 4: Feature Importance
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 4: FEATURE IMPORTANCE ANALYSIS")
    print("=" * 70)
    print("\nTop predictive features:")
    print(result.feature_importance.head(10))
    
    top_feature = result.feature_importance.iloc[0]
    print(f"\nMost important: {top_feature['feature']} (importance = {top_feature['importance']:.3f})")
    
    # ---------------------------
    # Step 5: Predictions
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 5: INDIVIDUAL PREDICTIONS")
    print("=" * 70)
    
    print("\nPredictions for each language:")
    pred_display = result.predictions.copy()
    pred_display['predicted_count'] = pred_display['predicted_count'].round(2)
    pred_display['error'] = pred_display['error'].round(2)
    pred_display['accurate'] = (pred_display['error'] < 0.5).map({True: 'YES', False: 'NO'})
    
    print(pred_display.to_string(index=False))
    
    # Accuracy: How many predictions within 0.5 of true value?
    within_half = (result.predictions['error'] < 0.5).sum()
    accuracy_pct = (within_half / len(result.predictions)) * 100
    print(f"\nPredictions within 0.5 substrates: {within_half}/{len(result.predictions)} ({accuracy_pct:.1f}%)")
    
    # ---------------------------
    # Save Results
    # ---------------------------
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)
    
    # Save feature importance
    result.feature_importance.to_csv(OUT / "ml_feature_importance_v2.csv", index=False)
    
    # Save predictions
    result.predictions.to_csv(OUT / "ml_predictions_v2.csv", index=False)
    
    # Save metrics summary
    summary = pd.DataFrame([{
        'mae': result.mae,
        'rmse': result.rmse,
        'r2': result.r2,
        'cv_mae_mean': result.cv_scores.mean(),
        'cv_mae_std': result.cv_scores.std(),
        'n_languages': len(features),
        'accuracy_within_0.5': accuracy_pct
    }])
    summary.to_csv(OUT / "ml_summary_v2.csv", index=False)
    
    # Save CV scores
    cv_df = pd.DataFrame({
        'fold': range(len(result.cv_scores)),
        'mae': result.cv_scores
    })
    cv_df.to_csv(OUT / "ml_cv_scores_v2.csv", index=False)
    
    print("\nFiles saved:")
    print("- ml_features_v2.csv")
    print("- ml_feature_importance_v2.csv")
    print("- ml_predictions_v2.csv")
    print("- ml_summary_v2.csv")
    print("- ml_cv_scores_v2.csv")
    
    # ---------------------------
    # Final Summary
    # ---------------------------
    print("\n" + "=" * 70)
    print("MACHINE LEARNING SUMMARY (v2)")
    print("=" * 70)
    
    print(f"Task: Predict substrate STRENGTH (count)")
    print(f"Model: Random Forest Regressor (100 trees)")
    print(f"MAE: {result.mae:.3f} substrates")
    print(f"R-squared: {result.r2:.3f}")
    print(f"CV MAE: {result.cv_scores.mean():.3f} (+/- {result.cv_scores.std():.3f})")
    print(f"Top Feature: {result.feature_importance.iloc[0]['feature']}")
    print(f"Predictions within 0.5: {accuracy_pct:.1f}%")
    
    print("\nSubstrate strength prediction complete!")
    print("This approach works better when all languages have substrates.")

if __name__ == "__main__":
    main()
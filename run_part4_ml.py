"""
Part 4: Machine Learning - Substrate Detection
Trains Random Forest classifier to predict substrate influence
"""

from pathlib import Path
import pandas as pd
import numpy as np

from src.ml_classifier import (
    extract_ml_features,
    train_substrate_classifier
)

DATA = Path("data")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def main():
    print("=" * 70)
    print("PART 4: MACHINE LEARNING - SUBSTRATE DETECTION")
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
    print("\nFeature summary:")
    print(features.describe())
    
    # Save features
    features.to_csv(OUT / "ml_features.csv")
    
    # ---------------------------
    # Step 2: Train Classifier
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 2: RANDOM FOREST CLASSIFIER TRAINING")
    print("=" * 70)
    print("Target: Predict substrate influence from phonological features")
    
    result = train_substrate_classifier(
        features=features,
        substrate_edges=sub_edges,
        metadata=meta,
        n_estimators=100,
        random_state=42
    )
    
    # ---------------------------
    # Step 3: Results Analysis
    # ---------------------------
    print("\n" + "=" * 70)
    print("STEP 3: CLASSIFICATION RESULTS")
    print("=" * 70)
    
    print(f"\nOverall Accuracy: {result.accuracy:.3f} ({result.accuracy*100:.1f}%)")
    print(f"Cross-Validation Accuracy: {result.cv_scores.mean():.3f} (+/- {result.cv_scores.std():.3f})")
    
    # Check if target met
    target_accuracy = 0.85
    if result.accuracy >= target_accuracy:
        print(f"✓ TARGET MET: Accuracy {result.accuracy:.3f} >= {target_accuracy}")
    else:
        print(f"⚠ TARGET NOT MET: Accuracy {result.accuracy:.3f} < {target_accuracy}")
        print(f"  (Note: With only {len(features)} languages, high accuracy is challenging)")
    
    print("\nConfusion Matrix:")
    print("                  Predicted")
    print("                  No Sub  Has Sub")
    print(f"Actual No Sub  |   {result.confusion_matrix[0,0]:>3}      {result.confusion_matrix[0,1]:>3}")
    print(f"Actual Has Sub |   {result.confusion_matrix[1,0]:>3}      {result.confusion_matrix[1,1]:>3}")
    
    print("\nClassification Report:")
    print(result.classification_report)
    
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
    pred_display['true_label'] = pred_display['true_label'].map({0: 'No', 1: 'Yes'})
    pred_display['predicted_label'] = pred_display['predicted_label'].map({0: 'No', 1: 'Yes'})
    pred_display['probability_substrate'] = pred_display['probability_substrate'].round(3)
    pred_display['correct'] = (result.predictions['true_label'] == result.predictions['predicted_label']).map({True: '✓', False: '✗'})
    
    print(pred_display.to_string(index=False))
    
    # ---------------------------
    # Save Results
    # ---------------------------
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)
    
    # Save feature importance
    result.feature_importance.to_csv(OUT / "ml_feature_importance.csv", index=False)
    
    # Save predictions
    result.predictions.to_csv(OUT / "ml_predictions.csv", index=False)
    
    # Save metrics summary
    summary = pd.DataFrame([{
        'accuracy': result.accuracy,
        'cv_mean': result.cv_scores.mean(),
        'cv_std': result.cv_scores.std(),
        'n_languages': len(features),
        'n_with_substrate': result.predictions['true_label'].sum(),
        'n_without_substrate': len(features) - result.predictions['true_label'].sum(),
        'target_met': result.accuracy >= target_accuracy
    }])
    summary.to_csv(OUT / "ml_summary.csv", index=False)
    
    # Save cross-validation scores
    cv_df = pd.DataFrame({
        'fold': range(len(result.cv_scores)),
        'accuracy': result.cv_scores
    })
    cv_df.to_csv(OUT / "ml_cv_scores.csv", index=False)
    
    print("\nFiles saved:")
    print("- ml_features.csv")
    print("- ml_feature_importance.csv")
    print("- ml_predictions.csv")
    print("- ml_summary.csv")
    print("- ml_cv_scores.csv")
    
    # ---------------------------
    # Final Summary
    # ---------------------------
    print("\n" + "=" * 70)
    print("MACHINE LEARNING SUMMARY")
    print("=" * 70)
    
    print(f"Classifier: Random Forest ({100} trees)")
    print(f"Accuracy: {result.accuracy:.1%}")
    print(f"CV Accuracy: {result.cv_scores.mean():.1%} (+/- {result.cv_scores.std():.1%})")
    print(f"Top Feature: {result.feature_importance.iloc[0]['feature']}")
    print(f"Feature Importance: {result.feature_importance.iloc[0]['importance']:.3f}")
    
    if result.accuracy >= target_accuracy:
        print(f"\n✓ SUCCESS: Target accuracy ({target_accuracy:.0%}) achieved!")
    else:
        print(f"\n⚠ Note: With {len(features)} languages, perfect accuracy is difficult.")
        print(f"   Current accuracy ({result.accuracy:.1%}) shows the model learned patterns.")
    
    print("\nDone!")

if __name__ == "__main__":
    main()
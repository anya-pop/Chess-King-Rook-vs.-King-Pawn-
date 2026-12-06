# Chess Endgame Outcome Prediction with PyCaret (KRKPA7)

Predicting whether White can win the **King+Rook versus King+Pawn on a7** chess endgame using automated machine learning with **PyCaret 4.0** in Google Colab.

## Abstract

Chess has been fascinating computer scientists since the very start of the field. Building a model that can beat a professional chess player was a long-standing goal, which was eventually achieved by IBM's Deep Blue. Even with modern technology chess is still not a solved game, but specific endgames' results can be calculated. This project used automated Machine Learning with PyCaret 4.0 to predict the outcomes of specific properties of the King+Rook versus King+Pawn on a7 position. The dataset consisted of 3196 rows, which were described by a set of 36 categorical values, acting as flags for a specific property of the board. The final classification was to determine whether the position was going to put White in the "won" or "nowin" spot. About fifteen different algorithms were used on 10-fold cross-validation, with data split into 70%/30% for training and testing. Tree-based algorithms ended up performing the best, with the Decision Tree achieving 99.37% cross-validated accuracy. The next best models were LightGBM and XGBoost. After hyperparameter tuning, the Decision Tree achieved 99.48% accuracy and an AUC of 0.999 on the held-out test set, misclassifying only 5 of 959 positions.

## Video Presentation

▶️ **[Watch the project video](https://youtu.be/oSNKYHNKmP4)**

## Dataset

**Chess (King-Rook vs. King-Pawn)** from the UCI Machine Learning Repository (dataset ID 22).

- 3,196 chess positions, White to move
- 36 categorical features designed by a chess expert (Shapiro, 1987); 35 are binary and one (`katri`) has three values
- Target: `class`, either `won` (White can force a win) or `nowin`
- About 52% `won` / 48% `nowin`, with no missing values

The notebook downloads the dataset automatically from UCI, so there's nothing to download by hand.
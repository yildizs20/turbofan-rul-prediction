# Predictive Maintenance: Remaining Useful Life (RUL) Prediction

End-to-end machine learning project that predicts the **Remaining Useful Life (RUL)** of machines from multivariate sensor time-series, using NASA's **C-MAPSS** turbofan engine degradation dataset (FD001). The goal: given an engine's sensor history up to a certain point, estimate how many operational cycles remain before failure — the core problem of condition-based predictive maintenance.

This was the term project for **MYZ-302E – AI for Mechanical Engineering** at Istanbul Technical University.

---

## Problem

- **Training data:** 100 engines run to failure (full life histories).
- **Test data:** 100 engines stopped at a random point *before* failure — the task is to predict each one's remaining life.
- Each engine: 3 operational settings + 21 sensors, recorded once per cycle.
- This is a **regression** problem (continuous target: cycles remaining).

## Approach

1. **Exploratory Data Analysis** — variance analysis (6 of 21 sensors are constant and dropped), correlation analysis, and detection of a **single operating regime** (so no regime-based normalization or clustering is needed). A **piecewise-linear RUL target capped at 125** is defined, following standard prognostics practice (Heimes 2008; Li et al. 2018), because a healthy engine's remaining life is not distinguishable from its sensors.
2. **Feature engineering** — per-machine **rolling-window statistics** (5-cycle mean and standard deviation) to expose degradation trends to the tabular models, with a machine-grouped design and trailing windows that prevent data leakage.
3. **Evaluation protocol** — **GroupKFold** cross-validation (grouped by engine, training data only) so validation always means predicting an unseen machine. Four metrics: RMSE, MAE, R², and the **NASA asymmetric prognostic score** (Saxena et al. 2008), which penalizes dangerous *late* predictions more heavily.
4. **Modeling** — five models, all tuned (GridSearchCV / RandomizedSearch) and cross-validated under the same protocol.

## Results

| Model | Test RMSE | MAE | R² | NASA Score |
|---|---|---|---|---|
| Linear Regression | 21.95 | 17.64 | 0.721 | 1386 |
| Ridge (tuned) | 21.95 | 17.65 | 0.721 | 1376 |
| Random Forest (tuned) | 18.15 | 13.03 | 0.809 | 875 |
| Gradient Boosting (tuned) | 18.46 | 13.30 | 0.803 | 940 |
| **LSTM (tuned)** | **15.79** | **11.99** | **0.856** | **408** |

The **LSTM wins on all four metrics**, roughly halving the safety-weighted NASA score of the best tree ensemble. Model accuracy increased in step with how much temporal structure each model could access (linear < trees < LSTM). The result sits within the published LSTM range for this dataset.

## Engineering questions answered

- **Most detrimental operational setting:** none — the settings are inert in this single-regime dataset, confirmed independently by EDA and by two models' feature-importance analyses.
- **Recommended maintenance strategy:** a two-layer condition-based approach — a streaming health-indicator alarm (early warning) plus LSTM-based RUL scheduling for fleet-level planning — which avoids the ~38% of useful life wasted by a fixed time-based schedule.
- **Fault onset detection:** a per-machine health indicator with a 3σ + persistence rule detected fault onset in **100/100 engines**, on average **44 cycles before failure** (minimum 12).

## Tech stack

Python · pandas · NumPy · scikit-learn · TensorFlow / Keras (LSTM) · Matplotlib

## How to run

1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn tensorflow
   ```
2. Place the dataset files (`Training.txt`, `Testing.txt`, `Safe-life.txt` from NASA's public C-MAPSS FD001 set) in the same folder as the notebook.
3. Open the notebook and run **Kernel → Restart & Run All**. Full end-to-end runtime is roughly 10–20 minutes (the hyper-parameter searches and LSTM training are the slow parts; long searches log intermediate results so an interrupted run can resume).

## References

- Saxena et al. (2008), *Damage propagation modeling for aircraft engine run-to-failure simulation*, IEEE PHM. DOI: 10.1109/PHM.2008.4711414
- Heimes (2008), *Recurrent neural networks for remaining useful life estimation*, IEEE PHM.
- Li, Ding & Sun (2018), *Remaining useful life estimation in prognostics using deep convolution neural networks*.

## Acknowledgment

Term project for **MYZ-302E – AI for Mechanical Engineering**, Istanbul Technical University.
Instructors: Prof. Dr. Ersan Üstündağ, Assist. Prof. Dr. Hülya Yalçın.

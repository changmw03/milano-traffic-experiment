# Calendar Features for GRU-Based Cellular Traffic Forecasting
## A Single-Grid Case Study in Milan

Myoung Woo Chang

Department of Information and Communication Engineering, Incheon National University

### Abstract

Calendar variables may help a forecasting model distinguish similar activity levels observed at different times. This study evaluates their use in gated recurrent unit (GRU) forecasts of cellular Internet activity. Daily records for a single grid cell in Milan, Italy, were aggregated into 4,032 ten-minute observations covering November 1-28, 2013. A traffic-only GRU was compared with a GRU receiving the same traffic history together with cyclical time-of-day, cyclical day-of-week, and weekend features. Both models used a 24-hour input window and separate direct forecasts at lead times of 1, 3, 6, 12, and 24 hours. Chronological training, validation, and test partitions were used, with scaling fitted to the training partition alone. Across three random seeds, the calendar-feature model reduced mean root mean squared error (RMSE) by 8.85-13.54% relative to the traffic-only model. The largest reduction occurred at six hours, where mean RMSE decreased from 2.0988 to 1.8146. Calendar-feature forecasts also had lower RMSE than last-observation persistence at every lead time. The comparison concerns one grid cell, one evaluation split, and a short test period. It supports calendar-feature augmentation under these conditions but does not isolate individual feature effects or establish generalization to other locations or periods.

**Keywords:** cellular traffic; time-series forecasting; gated recurrent unit; calendar features; Milan

## 1 Introduction

Cellular Internet activity varies over time. When activity rises or falls partly with recurring daily and weekly routines, the meaning of a recent observation may depend on when it was recorded. Similar activity levels on a weekday morning and a weekend evening need not be followed by similar changes. A forecasting model can infer some recurring structure from the activity history, but an explicit calendar representation may provide a useful additional cue.

Eom and Wie [1] compared LSTM, GRU, Bi-LSTM, Transformer, and CNN-LSTM models using Milan and Barcelona datasets. Their reported short-term 4G results identified a practical balance between accuracy and training efficiency for GRU, whereas performance depended on the dataset and forecast setting. This motivated the choice of a compact GRU as the reference architecture in the present study. The objective here is a feature-set comparison, rather than a reproduction of the complete model benchmark or a numerical comparison with its published scores.

The research question is whether adding calendar features to a traffic-only GRU reduces held-out forecasting error when the location, observation period, input history, training settings, and evaluation targets are fixed. The proposed change is limited to the input representation: time-of-day, day-of-week, and weekend status are appended to past Internet activity. A chronological evaluation compares the two GRUs with a last-observation persistence baseline at five lead times.

## 2 Data and forecasting task

### 2.1 Source data and quality checks

The observations were obtained from the Telecom Italia Milan telecommunications dataset [3], described in the multi-source urban dataset publication by Barlacchi et al. [2]. The selected area is Square ID 1. The study period extends from November 1, 2013 at 00:00 to November 28, 2013 at 23:50 in Europe/Rome time. Internet activity is the dataset's activity indicator; it is not throughput in Mbps or a direct measurement of transferred bytes.

The 28 daily source files were checked for missing dates, duplicate files, and agreement with official MD5 checksums. Structural checks covered tab-separated field counts, numeric validity, non-finite and negative observations, file-date ranges, and alignment to ten-minute intervals. Within the selected grid cell, duplicate timestamp-country-code keys were checked before aggregation. This duplicate-key check was restricted to Square 1 rather than every cell in the source files.

The selected cell contained 10,990 country-specific rows. Nonblank Internet activity values sharing the same timestamp were summed. A timestamp with no records, or with all activity entries blank, would have remained missing. Although 5,332 country-specific activity fields were blank, the aggregate series had neither missing timestamps nor missing activity values. It contained 4,032 observations at regular ten-minute intervals. No interpolation, replacement, or outlier removal was applied. The analysis does not assume that a blank country-specific field necessarily means zero activity.

### 2.2 Forecast definition

Let y(t) denote the Internet activity associated with the ten-minute bin starting at time t. The forecast origin refers to the last observed bin; its value is assumed to be available after that bin has ended. Each input contains the latest 144 bins, equivalent to 24 hours. The target is the activity of one future bin, not the sum or mean of activity over the intervening period.

> y_hat(t + k) = f_k(X_t),    k in {6, 18, 36, 72, 144}.    (1)

Here k is measured in ten-minute steps, corresponding to lead times of 1, 3, 6, 12, and 24 hours. For example, if the final input bin starts at 10:00, the six-hour forecast targets the bin starting at 16:00. A separate model is fitted for each lead time. Intermediate predicted values are not fed back into the input.

### 2.3 Chronological partitioning

The complete time axis was partitioned into 2,822 training observations, 605 validation observations, and 605 test observations, approximately 70%, 15%, and 15% of the series. Validation begins on November 20 at 14:20 and testing begins on November 24 at 19:10, both in local time. Training targets must lie within the training partition. Validation and test examples require both the forecast origin and target to belong to their respective partitions; forecasts crossing these boundaries are excluded.

Past input observations may extend into an earlier partition, provided they are available at the forecast origin. During testing, newly observed test values are available to subsequent forecasts, while model parameters and scaling remain fixed. This is a rolling-origin evaluation, rather than a forecast of the entire test period from its first instant. Because boundary exclusion depends on lead time, evaluation sets have different sizes across lead times. Within a lead time, every model and seed is evaluated at the same target timestamps.

**Table 1. Usable forecast examples after lookback and boundary restrictions**

| Lead time | Training | Validation | Test |
| --- | --- | --- | --- |
| 1 h | 2,673 | 599 | 599 |
| 3 h | 2,661 | 587 | 587 |
| 6 h | 2,643 | 569 | 569 |
| 12 h | 2,607 | 533 | 533 |
| 24 h | 2,535 | 461 | 461 |

## 3 Forecasting models and evaluation

### 3.1 Input representation and standardization

The traffic-only model receives a 144-by-1 input sequence. Activity values are standardized using the mean and population standard deviation of the training observations. The training mean is 10.26206440 and the standard deviation is 3.66256871. These quantities are held fixed for validation and testing. Predicted values are transformed back to the original activity scale before scoring.

> z(t) = [y(t) - μ_train] / σ_train.    (2)

The calendar-feature model receives a 144-by-6 sequence. In addition to z(t), each past observation is accompanied by two time-of-day coordinates, two day-of-week coordinates, and a weekend flag. For minutes m after local midnight and weekday d with Monday equal to 0, the coordinates are defined as follows.

> time(t) = [sin(2πm/1440), cos(2πm/1440)].    (3)

> weekday(t) = [sin(2πd/7), cos(2πd/7)].    (4)

The weekend flag equals 1 on Saturday or Sunday and 0 otherwise. Cyclical encoding preserves adjacency across midnight and the weekly boundary. Calendar variables are computed in Europe/Rome time for the observed input bins. The target time's calendar variables are not supplied as an additional input. The daily and weekly coordinates have fixed ranges and are not standardized from sample statistics.

### 3.2 GRU architecture and optimization

A GRU updates a hidden state using gated combinations of the current input and the preceding hidden state [4]. Both models use one GRU layer with 32 hidden units, followed by a linear layer mapping the final hidden state to one scalar forecast. Adding the five calendar variables changes the number of trainable parameters from 3,393 to 3,873, a difference of 480 parameters. Thus, the recurrent depth and hidden dimension are matched, but total model capacity is not identical.

Both models minimize mean squared error on standardized targets using Adam with a learning rate of 0.001 and a batch size of 64. The gradient norm is clipped at 1.0. Training is limited to 100 epochs, with early stopping after ten consecutive epochs without improvement in validation MSE. The checkpoint with the lowest validation MSE is restored for testing. Training minibatches are shuffled; the chronological partition boundaries are not. No test observations are used for optimization, early stopping, or seed selection.

The models are fitted with random seeds 42, 43, and 44 under the same settings. Computation uses deterministic CPU operations and one PyTorch thread per fit. Five lead times, two feature sets, and three seeds yield 30 GRU fits. The study does not tune hyperparameters separately for the two models.

### 3.3 Persistence and error measures

Persistence predicts the most recently observed activity at every lead time: y_hat(t + k) = y(t). It is evaluated on exactly the same target timestamps as the GRUs. Its forecast does not depend on a random seed, so one result is reported per lead time.

Let y_i and p_i be the actual and predicted values for N test targets. RMSE is the square root of the mean squared error; MAE is the mean absolute error. R² compares squared error with the variation around the mean of the evaluated targets.

> RMSE = sqrt[(1/N) Σ_i (y_i - p_i)²];    MAE = (1/N) Σ_i |y_i - p_i|.    (5)

> R² = 1 - Σ_i (y_i - p_i)² / Σ_i (y_i - y_mean)².    (6)

Lower RMSE and MAE indicate smaller errors; higher R² indicates better performance relative to the constant test-mean reference. GRU scores are summarized by the mean and sample standard deviation across the three seeds. These standard deviations describe initialization variability, not confidence intervals. Relative error reductions are calculated from the means of the two models, rather than by averaging seed-specific percentages.

## 4 Results

### 4.1 Forecasting performance

Table 2 reports scores in the original activity scale. The calendar-feature GRU has lower mean RMSE and MAE and higher mean R² than the traffic-only GRU at every lead time. Both GRUs also have lower RMSE than persistence in all five settings. The test target set is shared within each lead time, but differs between lead times as shown in Table 1.

**Table 2. Test performance at each lead time**

| Lead time | Model | R² | RMSE | MAE |
| --- | --- | --- | --- | --- |
| 1 h | Persistence | 0.3489 | 2.9018 | 1.8204 |
| 1 h | Traffic-only GRU | 0.6447 ± 0.0159 | 2.1433 ± 0.0481 | 1.3261 ± 0.0313 |
| 1 h | Calendar-feature GRU | 0.7110 ± 0.0065 | 1.9333 ± 0.0218 | 1.1242 ± 0.0287 |
| 3 h | Persistence | -0.4594 | 4.1542 | 2.9658 |
| 3 h | Traffic-only GRU | 0.6261 ± 0.0613 | 2.0982 ± 0.1700 | 1.3872 ± 0.1457 |
| 3 h | Calendar-feature GRU | 0.7122 ± 0.0026 | 1.8447 ± 0.0085 | 1.0796 ± 0.0280 |
| 6 h | Persistence | -1.5042 | 5.4750 | 4.0631 |
| 6 h | Traffic-only GRU | 0.6318 ± 0.0222 | 2.0988 ± 0.0637 | 1.4505 ± 0.0662 |
| 6 h | Calendar-feature GRU | 0.7249 ± 0.0064 | 1.8146 ± 0.0211 | 1.0469 ± 0.0184 |
| 12 h | Persistence | -1.7841 | 5.6885 | 4.8144 |
| 12 h | Traffic-only GRU | 0.6146 ± 0.0297 | 2.1155 ± 0.0815 | 1.4322 ± 0.1002 |
| 12 h | Calendar-feature GRU | 0.6831 ± 0.0230 | 1.9184 ± 0.0690 | 1.1042 ± 0.0877 |
| 24 h | Persistence | 0.3994 | 2.7862 | 1.5574 |
| 24 h | Traffic-only GRU | 0.6249 ± 0.0012 | 2.2020 ± 0.0035 | 1.3444 ± 0.0085 |
| 24 h | Calendar-feature GRU | 0.6883 ± 0.0059 | 2.0071 ± 0.0191 | 1.1330 ± 0.0193 |

GRU entries are mean ± sample standard deviation over seeds 42, 43, and 44. Persistence is deterministic and is not replicated as independent seed trials.

![Figure 1. Mean test scores by lead time. Error bars for the GRUs show one sample standard deviation across three seeds, not confidence intervals.](figures/horizon_performance.png)

### 4.2 Change relative to the traffic-only GRU

Table 3 quantifies the feature-set difference. The largest relative RMSE reduction occurs at six hours: mean RMSE decreases from 2.0988 to 1.8146, or 13.54%. At the same lead time, MAE decreases from 1.4505 to 1.0469 and R² increases from 0.6318 to 0.7249. Across all lead times, relative RMSE reductions range from 8.85% to 13.54%, while relative MAE reductions range from 15.22% to 27.83%.

**Table 3. Changes relative to the traffic-only GRU**

| Lead time | ΔR² | RMSE reduction | MAE reduction |
| --- | --- | --- | --- |
| 1 h | +0.0663 | 9.80% | 15.22% |
| 3 h | +0.0862 | 12.08% | 22.18% |
| 6 h | +0.0931 | 13.54% | 27.83% |
| 12 h | +0.0685 | 9.32% | 22.90% |
| 24 h | +0.0634 | 8.85% | 15.72% |

ΔR² is the calendar-feature mean minus the traffic-only mean. Error reductions use (traffic-only mean - calendar-feature mean) / traffic-only mean × 100. Positive values indicate improvement.

The calendar-feature model has lower RMSE in each of the 15 comparisons pairing the same lead time and seed. These repeated fits provide evidence of consistency across the selected initializations, but they do not constitute 15 independent datasets. No statistical significance claim is made. The percentages in Table 3 compare the two models fitted in this experiment; they are not improvements over the scores published by Eom and Wie [1].

![Figure 2. Actual activity, both GRUs, and persistence for seed 42 across all lead times. Each panel shows the complete target series available at its lead time; x-axis labels use Europe/Rome local time.](figures/actual_vs_predictions_seed42.png)

## 5 Discussion

### 5.1 Interpretation of the feature-set comparison

Explicit calendar coordinates may help the recurrent model interpret a similar activity level differently depending on its position in the day or week. The traffic-only model must infer these distinctions from the 24-hour activity sequence, whereas the calendar-feature model receives them directly for every input bin. The reduction in errors is compatible with this explanation. However, the experiment measures the joint change in input representation and parameter count; it does not establish a causal contribution for any individual calendar feature.

Persistence performs relatively poorly at three to twelve hours and improves at 24 hours. For a 24-hour lead time, the forecast-origin bin and target bin share the same local time on adjacent days, making daily recurrence a plausible explanation. This interpretation remains tentative because the evaluated target sets also change with lead time. In particular, the results should not be read as evidence that six-hour forecasts are inherently easier than one-hour forecasts.

The prediction traces show that both GRUs follow parts of the recurring trajectory, while abrupt high peaks are not fully reproduced. Calendar information represents scheduled time; it does not directly describe unusual events or other causes of sudden activity changes. The average reductions therefore do not imply reliable prediction of every high-activity episode.

### 5.2 Limitations and next experiments

The study uses one grid cell, 28 days, and a single chronological split. The test partition spans approximately 4.2 days, and usable targets are fewer for longer lead times. Adjacent examples share much of their input history and may have correlated errors. Three random seeds quantify optimization variability on this fixed split but do not demonstrate robustness to new time periods, nor do they provide confidence intervals for a population of locations.

Calendar inputs were introduced as one group. Time-of-day, day-of-week, and weekend status were not tested separately, and weekend status is already derivable from day-of-week. A feature ablation is needed to identify useful components and redundancy. A capacity-matched comparison would also help separate the benefit of the calendar representation from the additional 480 parameters. Moreover, the observation window contains only four weekly cycles, which limits the available evidence about weekly behavior.

Last-observation persistence is only one simple baseline. A daily seasonal-naive forecast using the value one day before the target, and a calendar-only predictor, would provide stronger tests of what the GRU adds beyond recurring schedules. These models were not evaluated in this study. Further work should also compare multiple chronological splits and grid cells, and examine error separately during peaks and ordinary activity. Such extensions should retain validation-based selection rather than choosing locations or periods for favorable test scores.

## 6 Conclusion

This study augmented the inputs of a traffic-only GRU with cyclical time-of-day, cyclical day-of-week, and weekend features while retaining the recurrent depth and hidden size. Under a fixed chronological evaluation on Milan Square 1, the calendar-feature model reduced mean RMSE by 8.85-13.54% across five lead times. The largest relative reduction was at six hours, from 2.0988 to 1.8146, and every paired lead-time/seed comparison favored the calendar-feature model. It also outperformed last-observation persistence at each lead time.

The supported improvement is an input-representation result within this experiment. It does not establish superiority over published models or identify which calendar feature caused the reduction. The remaining tasks are to isolate individual features, compare with seasonal baselines, and test whether the same pattern holds across other cells and observation periods.

## Data and code availability

The original observations are available from Harvard Dataverse [3]. The repository contains the aggregated series, quality checks, fixed configuration, training code, seed-specific forecasts, model checkpoints, and scoring outputs. The reported experiment uses NumPy 2.3.5, pandas 3.0.1, and PyTorch 2.14.0 as recorded in its saved dependency lock file. No additional model training was performed to prepare this manuscript.

Repository: https://github.com/changmw03/milano-traffic-experiment

## References

[1] S. Eom and S. Wie, "Comparative study of Deep Learning Models for Cellular Traffic Prediction in 4G/5G Networks," Journal of the Korea Institute of Information and Communication Engineering, vol. 30, no. 7, pp. 1287-1294, 2026. https://doi.org/10.6109/jkiice.2026.30.7.1287

[2] G. Barlacchi et al., "A multi-source dataset of urban life in the city of Milan and the Province of Trentino," Scientific Data, vol. 2, article 150055, 2015. https://doi.org/10.1038/sdata.2015.55

[3] Telecom Italia, Telecommunications - SMS, Call, Internet - MI, Harvard Dataverse, 2015. https://doi.org/10.7910/DVN/EGZHFV

[4] K. Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation," Proceedings of EMNLP 2014, pp. 1724-1734, 2014. https://aclanthology.org/D14-1179/

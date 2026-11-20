data <- read.csv("Japanese_Pokemon_s1310117.csv", fileEncoding = "shift-jis")

library(ggplot2)
library(caret)
library(xgboost)
library(SHAPforxgboost)
library(pROC)

phoneme_vars <- names(data)[which(names(data) == "f"): which(names(data) =="c")]
vowels <- c("a", "i", "u", "e", "o")
consonant_vars <- phoneme_vars[!phoneme_vars %in% vowels]
consonant_vars

x_all_bst <- data[, phoneme_vars]
y_all_bst <- data$Total_Stats

set.seed(123)
train_idx_bst <- createDataPartition(y_all_bst, p = 0.8, list = FALSE)

X_train_bst <- x_all_bst[train_idx_bst, ]
y_train_bst <- y_all_bst[train_idx_bst]
X_test_bst <- x_all_bst[-train_idx_bst, ]
y_test_bst <- y_all_bst[-train_idx_bst]

tuned_regression_grid <- expand.grid(
  nrounds = c(3000),
  max_depth = c(2),
  eta = c(0.01),
  gamma = c(0.1),
  colsample_bytree = c(0.5),
  min_child_weight = c(10),
  subsample = c(1.0)
)

train_control_bst <- trainControl(
  method = "cv",
  number = 5
)

set.seed(123)
xgb_model_bst <- train(
  x = X_train_bst,
  y = y_train_bst,
  method = "xgbTree",
  trControl = train_control_bst,
  tuneGrid = tuned_regression_grid,
  metric = "RMSE"
)

xgb_model_bst
xgb_model_bst$bestTune

pred_bst <- predict(xgb_model_bst, newdata = X_test_bst)

postResample(pred = pred_bst, obs = y_test_bst)

var_imp_bst <- varImp(xgb_model_bst)
var_imp_bst
plot(var_imp_bst)

xgb_final_bst <- xgb_model_bst$finalModel
X_train_matrix_bst <- as.matrix(X_train_bst)

shap_values_bst <- shap.values(xgb_model = xgb_final_bst, X_train = X_train_matrix_bst)
shap_long_bst <- shap.prep(xgb_model = xgb_final_bst, X_train = X_train_matrix_bst)

top6_vars_bst <- shap_values_bst$mean_shap_score |> sort(decreasing = TRUE) |> names() |> head(6)
shap_long_top6_bst <- shap_long_bst[shap_long_bst$variable %in% top6_vars_bst, ]

shap.plot.summary(shap_long_top6_bst)
shap.plot.summary.wrap1(xgb_final_bst, X_train_matrix_bst, top_n = 6)

quantile(
  data$Total_Stats,
  probs = c(0, 0.25, 0.50, 0.75, 1),
  na.rm = TRUE
)

data$Stats_Class <- cut(
  data$Total_Stats,
  breaks = c(175, 320, 435, 500, 720),
  include.lowest = TRUE,
  labels = c("Low", "MidLow", "MidHigh", "High")
)

table(data$Stats_Class)

data$Low_Stats <- ifelse(data$Stats_Class == "Low", "yes", "no")
data$MidLow_Stats <- ifelse(data$Stats_Class == "MidLow", "yes", "no")
data$MidHigh_Stats <- ifelse(data$Stats_Class == "MidHigh", "yes", "no")
data$High_Stats <- ifelse(data$Stats_Class =="High", "yes", "no")

data$Low_Stats <- factor(data$Low_Stats, levels = c("yes", "no"))
data$MidLow_Stats <- factor(data$MidLow_Stats, levels = c("yes", "no"))
data$MidHigh_Stats <- factor(data$MidHigh_Stats, levels = c("yes", "no"))
data$High_Stats <- factor(data$High_Stats, levels = c("yes", "no"))

table(data$Low_Stats)
table(data$MidLow_Stats)
table(data$MidHigh_Stats)
table(data$High_Stats)

set.seed(123)
yes_data_highStats <- data[data$High_Stats == "yes", ]
no_data_highStats <- data[data$High_Stats == "no", ]

min_n_highStats <- min(nrow(yes_data_highStats), nrow(no_data_highStats))

yes_sample_highStats <- yes_data_highStats[sample(nrow(yes_data_highStats), min_n_highStats), ]
no_sample_highStats <- no_data_highStats[sample(nrow(no_data_highStats), min_n_highStats), ]

data_balanced_highStats <- rbind(yes_sample_highStats, no_sample_highStats)

table(data_balanced_highStats$High_Stats)

x_all_highStats <- data_balanced_highStats[, consonant_vars]
y_all_highStats <- data_balanced_highStats$High_Stats

set.seed(123)
train_idx_highStats <- createDataPartition(y_all_highStats, p = 0.8, list = FALSE)

X_train_highStats <- x_all_highStats[train_idx_highStats, ]
y_train_highStats <- y_all_highStats[train_idx_highStats]
X_test_highStats <- x_all_highStats[-train_idx_highStats, ]
y_test_highStats <- y_all_highStats[-train_idx_highStats]

tuned_grid <- expand.grid(
  nrounds = c(3000),
  max_depth = c(8),
  eta = c(0.1),
  gamma = c(5),
  colsample_bytree = c(0.8),
  min_child_weight = c(3),
  subsample = c(0.7)
)

train_control_highStats <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE
)

set.seed(123)
xgb_model_highStats <- train(
  x = X_train_highStats,
  y = y_train_highStats,
  method = "xgbTree",
  trControl = train_control_highStats,
  tuneGrid = tuned_grid,
  metric = "Accuracy"
)

xgb_model_highStats

pred_class_highStats <- predict(xgb_model_highStats, newdata = X_test_highStats)
pred_prob_highStats <- predict(xgb_model_highStats, newdata = X_test_highStats, type = "prob")

conf_mat_highStats <- confusionMatrix(pred_class_highStats, y_test_highStats, positive = "yes")
conf_mat_highStats

var_imp_highStats <- varImp(xgb_model_highStats)
var_imp_highStats
plot(var_imp_highStats)

xgb_model_highStats
xgb_model_highStats$results
xgb_model_highStats$finalModel

roc_obj_highStats <- roc(response = y_test_highStats, predictor = pred_prob_highStats$yes, levels = c("no", "yes"))
roc_obj_highStats
plot(roc_obj_highStats, main = "ROC Curve (High_Stats)")
auc(roc_obj_highStats)

xgb_final_highStats <- xgb_model_highStats$finalModel
X_train_matrix_highStats <- as.matrix(X_train_highStats)

shap_values_highStats <- shap.values(xgb_model = xgb_final_highStats, X_train = X_train_matrix_highStats)
shap_long_highStats <- shap.prep(xgb_model = xgb_final_highStats, X_train = X_train_matrix_highStats)

top6_vars_highStats <- shap_values_highStats$mean_shap_score |> sort(decreasing = TRUE) |> names() |> head(6)
shap_long_top6_highStats <- shap_long_highStats[shap_long_highStats$variable %in% top6_vars_highStats, ]

shap.plot.summary(shap_long_top6_highStats)
shap.plot.summary.wrap1(xgb_final_highStats, X_train_matrix_highStats, top_n = 6)
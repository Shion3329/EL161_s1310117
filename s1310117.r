data <- read.csv("Japanese_Pokemon_s1310117.csv", fileEncoding = "shift-jis")

library(ggplot2)
library(caret)
library(xgboost)
library(SHAPforxgboost)
library(pROC)

data$Voiced_Obs <- shion$b + shion$d + shion$g + shion$z

cor.test(
  data$Voiced_Obs,
  data$Total_Stats,
  method = "spearman"
)

plot(
  data$Voiced_Obs,
  data$Total_Stats,
  pch = 16,
  xlab = "Voiced Obstruents Count",
  ylab = "Total Status",
  main = "Voiced Obstruents and Total Status"
)

abline(
  lm(Total_Stats ~ Voiced_Obs, data = data),
  col = "red",
  lwd = 2
)



phoneme_vars <- names(data)[which(names(data) == "f"): which(names(data) =="c")]

stats_upper <- quantile(data$Total_Stats, 0.75, na.rm = TRUE)
stats_lower <- quantile(data$Total_Stats, 0.25, na.rm = TRUE)

data$Stats_C <- ifelse(data$Total_Stats >= stats_upper, "high", ifelse(data$Total_Stats <= stats_lower, "low", ""))

table(data$Stats_C)

data_sc <- data[data$Stats_C %in% c("high", "low"), ]
data_sc$Stats_C <- factor(data_sc$Stats_C, levels = c("low", "high"))

table(data_sc$Stats_C)

x_all_sc <- data_sc[, phoneme_vars]
y_all_sc <- data_sc$Stats_C

set.seed(123)
train_idx_sc <- createDataPartition(y_all_sc, p = 0.8, list = FALSE)

X_train_sc <- x_all_sc[train_idx_sc, ]
y_train_sc <- y_all_sc[train_idx_sc]
X_test_sc <- x_all_sc[-train_idx_sc, ]
y_test_sc <- y_all_sc[-train_idx_sc]

table(y_train_sc)
table(y_test_sc)

tuned_classification_grid <- expand.grid(
  nrounds = 3000,
  max_depth = 8,
  eta = 0.1,
  gamma = 5,
  colsample_bytree = 0.8,
  min_child_weight = 3,
  subsample = 0.7
)

train_control_classification <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE
)

set.seed(123)
xgb_model_sc <- train(
  x = X_train_sc,
  y = y_train_sc,
  method = "xgbTree",
  trControl = train_control_classification,
  tuneGrid = tuned_classification_grid,
  metric = "Accuracy"
)

xgb_model_sc

pred_class_sc <- predict(xgb_model_sc, newdata = X_test_sc)
pred_prob_sc <- predict(xgb_model_sc, newdata = X_test_sc, type = "prob")

conf_mat_sc <- confusionMatrix(pred_class_sc, y_test_sc, positive = "high")
conf_mat_sc

var_imp_sc <- varImp(xgb_model_sc)
var_imp_sc
plot(var_imp_sc)

roc_obj_sc <- roc(response = y_test_sc, predictor = pred_prob_sc$high, levels = c("low", "high"))
roc_obj_sc
plot(roc_obj_sc, main = "ROC Curve (Test Set) - Stats_C")
auc(roc_obj_sc)

xgb_final_sc <- xgb_model_sc$finalModel
X_train_matrix_sc <- as.matrix(X_train_sc)

shap_values_sc <- shap.values(xgb_model = xgb_final_sc, X_train = X_train_matrix_sc)
shap_long_sc   <- shap.prep(xgb_model = xgb_final_sc, X_train = X_train_matrix_sc)

top6_vars_sc <- shap_values_sc$mean_shap_score |> sort(decreasing = TRUE) |> names() |> head(6)
shap_long_top6_sc <- shap_long_sc[shap_long_sc$variable %in% top6_vars_sc, ]

shap.plot.summary(shap_long_top6_sc)
shap.plot.summary.wrap1(xgb_final_sc, X_train_matrix_sc, top_n = 6)



x_all_lmc <- data_sc[, feature_vars_len_mora]
y_all_lmc <- data_sc$Stats_C

set.seed(123)
train_idx_lmc <- createDataPartition(y_all_lmc, p = 0.8, list = FALSE)

X_train_lmc <- x_all_lmc[train_idx_lmc, ]
y_train_lmc <- y_all_lmc[train_idx_lmc]
X_test_lmc <- x_all_lmc[-train_idx_lmc, ]
y_test_lmc <- y_all_lmc[-train_idx_lmc]

table(y_train_lmc)
table(y_test_lmc)

set.seed(123)
xgb_model_lmc <- train(
  x = X_train_lmc,
  y = y_train_lmc,
  method = "xgbTree",
  trControl = train_control_classification,
  tuneGrid = tuned_classification_grid,
  metric = "Accuracy"
)

xgb_model_lmc

pred_class_lmc <- predict(xgb_model_lmc, newdata = X_test_lmc)
pred_prob_lmc <- predict(xgb_model_lmc, newdata = X_test_lmc, type = "prob")

conf_mat_lmc <- confusionMatrix(pred_class_lmc, y_test_lmc, positive = "high")
conf_mat_lmc

var_imp_lmc <- varImp(xgb_model_lmc)
var_imp_lmc
plot(var_imp_lmc)

roc_obj_lmc <- roc(response = y_test_lmc, predictor = pred_prob_lmc$high, levels = c("low", "high"))
roc_obj_lmc
plot(roc_obj_lmc, main = "ROC Curve (Test Set) - Stats_C")
auc(roc_obj_lmc)

xgb_final_lmc <- xgb_model_lmc$finalModel
X_train_matrix_lmc <- as.matrix(X_train_lmc)

shap_values_lmc <- shap.values(xgb_model = xgb_final_lmc, X_train = X_train_matrix_lmc)
shap_long_lmc   <- shap.prep(xgb_model = xgb_final_lmc, X_train = X_train_matrix_lmc)

top6_vars_lmc <- shap_values_lmc$mean_shap_score |> sort(decreasing = TRUE) |> names() |> head(6)
shap_long_top6_lmc <- shap_long_lmc[shap_long_lmc$variable %in% top6_vars_lmc, ]

shap.plot.summary(shap_long_top6_lmc)
shap.plot.summary.wrap1(xgb_final_lmc, X_train_matrix_lmc, top_n = 6)



x_all_voc <- data_sc[, voiced_obs]
y_all_voc <- data_sc$Stats_C

set.seed(123)
train_idx_voc <- createDataPartition(y_all_voc, p = 0.8, list = FALSE)

X_train_voc <- x_all_voc[train_idx_voc, ]
y_train_voc <- y_all_voc[train_idx_voc]
X_test_voc <- x_all_voc[-train_idx_voc, ]
y_test_voc <- y_all_voc[-train_idx_voc]

table(y_train_voc)
table(y_test_voc)

set.seed(123)
xgb_model_voc <- train(
  x = X_train_voc,
  y = y_train_voc,
  method = "xgbTree",
  trControl = train_control_classification,
  tuneGrid = tuned_classification_grid,
  metric = "Accuracy"
)

xgb_model_voc

pred_class_voc <- predict(xgb_model_voc, newdata = X_test_voc)
pred_prob_voc <- predict(xgb_model_voc, newdata = X_test_voc, type = "prob")

conf_mat_voc <- confusionMatrix(pred_class_voc, y_test_voc, positive = "high")
conf_mat_voc

var_imp_voc <- varImp(xgb_model_voc)
var_imp_voc
plot(var_imp_voc)

roc_obj_voc <- roc(response = y_test_voc, predictor = pred_prob_voc$high, levels = c("low", "high"))
roc_obj_voc
plot(roc_obj_voc, main = "ROC Curve (Test Set) - Stats_C")
auc(roc_obj_voc)

xgb_final_voc <- xgb_model_voc$finalModel
X_train_matrix_voc <- as.matrix(X_train_voc)

shap_values_voc <- shap.values(xgb_model = xgb_final_voc, X_train = X_train_matrix_voc)
shap_long_voc   <- shap.prep(xgb_model = xgb_final_voc, X_train = X_train_matrix_voc)

top6_vars_voc <- shap_values_voc$mean_shap_score |> sort(decreasing = TRUE) |> names() |> head(6)
shap_long_top6_voc <- shap_long_voc[shap_long_voc$variable %in% top6_vars_voc, ]

shap.plot.summary(shap_long_top6_voc)
shap.plot.summary.wrap1(xgb_final_voc, X_train_matrix_voc, top_n = 4)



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

train_control_regression <- trainControl(
  method = "cv",
  number = 5
)

set.seed(123)
xgb_model_bst <- train(
  x = X_train_bst,
  y = y_train_bst,
  method = "xgbTree",
  trControl = train_control_regression,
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



feature_vars_len_mora <- c(phoneme_vars, "Length", "Mora")

x_all_len_mora <- data[, feature_vars_len_mora]
y_all_len_mora <- data$Total_Stats

set.seed(123)
train_idx_len_mora <- createDataPartition(y_all_len_mora, p = 0.8, list = FALSE)

X_train_len_mora <- x_all_len_mora[train_idx_len_mora, ]
y_train_len_mora <- y_all_len_mora[train_idx_len_mora]
X_test_len_mora <- x_all_len_mora[-train_idx_len_mora, ]
y_test_len_mora <- y_all_len_mora[-train_idx_len_mora]

set.seed(123)
xgb_model_len_mora <- train(
  x = X_train_len_mora,
  y = y_train_len_mora,
  method = "xgbTree",
  trControl = train_control_regression,
  tuneGrid = tuned_regression_grid,
  metric = "RMSE"
)

xgb_model_len_mora
xgb_model_len_mora$bestTune

pred_len_mora <- predict(xgb_model_len_mora, newdata = X_test_len_mora)

postResample(pred = pred_len_mora, obs = y_test_len_mora)

var_imp_len_mora <- varImp(xgb_model_len_mora)
var_imp_len_mora
plot(var_imp_len_mora)

xgb_final_len_mora <- xgb_model_len_mora$finalModel
X_train_matrix_len_mora <- as.matrix(X_train_len_mora)

shap_values_len_mora <- shap.values(xgb_model = xgb_final_len_mora, X_train = X_train_matrix_len_mora)
shap_long_len_mora <- shap.prep(xgb_model = xgb_final_len_mora, X_train = X_train_matrix_len_mora)

top6_vars_len_mora <- shap_values_len_mora$mean_shap_score |> sort(decreasing = TRUE) |> names() |> head(6)
shap_long_top6_len_mora <- shap_long_len_mora[shap_long_len_mora$variable %in% top6_vars_len_mora, ]

shap.plot.summary(shap_long_top6_len_mora)
shap.plot.summary.wrap1(xgb_final_len_mora, X_train_matrix_len_mora, top_n = 6)



voiced_obs <- names(shion)[names(shion) %in% c("b", "d", "g", "z")]

x_all_stats_obs <- data[, voiced_obs]
y_all_stats_obs <- data$Total_Stats

set.seed(123)
train_idx_stats_obs <- createDataPartition(y_all_stats_obs, p = 0.8, list = FALSE)

X_train_stats_obs <- x_all_stats_obs[train_idx_stats_obs, ]
y_train_stats_obs <- y_all_stats_obs[train_idx_stats_obs]
X_test_stats_obs <- x_all_stats_obs[-train_idx_stats_obs, ]
y_test_stats_obs <- y_all_stats_obs[-train_idx_stats_obs]

set.seed(123)
xgb_model_stats_obs <- train(
  x = X_train_stats_obs,
  y = y_train_stats_obs,
  method = "xgbTree",
  trControl = train_control_regression,
  tuneGrid = tuned_regression_grid,
  metric = "RMSE"
)

xgb_model_stats_obs
xgb_model_stats_obs$bestTune

pred_stats_obs <- predict(xgb_model_stats_obs, newdata = X_test_stats_obs)

postResample(pred = pred_stats_obs, obs = y_test_stats_obs)

var_imp_stats_obs <- varImp(xgb_model_stats_obs)
var_imp_stats_obs
plot(var_imp_stats_obs)

xgb_final_stats_obs <- xgb_model_stats_obs$finalModel
X_train_matrix_stats_obs <- as.matrix(X_train_stats_obs)

shap_values_stats_obs <- shap.values(xgb_model = xgb_final_stats_obs, X_train = X_train_matrix_stats_obs)
shap_long_stats_obs <- shap.prep(xgb_model = xgb_final_stats_obs, X_train = X_train_matrix_stats_obs)

top6_vars_stats_obs <- shap_values_stats_obs$mean_shap_score |> sort(decreasing = TRUE) |> names() |> head(6)
shap_long_top6_stats_obs <- shap_long_stats_obs[shap_long_stats_obs$variable %in% top6_vars_stats_obs, ]

shap.plot.summary(shap_long_top6_stats_obs)
shap.plot.summary.wrap1(xgb_final_stats_obs, X_train_matrix_stats_obs, top_n = 4)
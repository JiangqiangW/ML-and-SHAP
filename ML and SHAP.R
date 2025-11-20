library(caret)  
library(pROC)   
library(ggplot2) 
library(shapviz)
library(kernelshap)
library(dplyr)
library(rmda)
library(catboost)
library(lightgbm)
library(DALEX)

setwd("C:\\R\\...")

# 1. Data Loading
train_data <- read.csv('train_study3.csv', header = T, row.names = 1)
test_data <- read.csv('test_study3.csv', header = T, row.names = 1)

# 2. Specify the response variable name
response_var <- "Group"


train_data$Group <- gsub("(.+)\\_(.+)\\_(.+)", '\\3', rownames(train_data))
table(train_data$Group)
test_group <- gsub("(.+)\\_(.+)\\_(.+)", '\\3', rownames(test_data))
test_group  <- ifelse(test_group  == 'Control', '0','1')
table(test_group)
set.seed(12345)

# 3. Set the cross-validation parameters.

cv_control <- trainControl(
  method = "repeatedcv",
  number = 10,
  savePredictions = "final",
  classProbs = TRUE
)

# === Performance metric calculation function ==========================================
calculate_metrics <- function(truth, probs, threshold = 0.5) {
  # Convert probabilities to predicted labels
  pred <- factor(ifelse(probs >= threshold, "Positive", "Negative"), 
                 levels = c("Negative", "Positive"))
  

  truth_fct <- factor(ifelse(truth == 1, "Positive", "Negative"), 
                      levels = c("Negative", "Positive"))
  

  cm <- confusionMatrix(pred, truth_fct, positive = "Positive")
  
  # Extract various indicators
  metrics <- c(
     cm$byClass["Sensitivity"], 
     cm$byClass["Specificity"], 
    cm$overall["Accuracy"],       
    cm$byClass["Pos Pred Value"],   
    cm$byClass["Neg Pred Value"], 
    cm$byClass["F1"]     
  )
   return(metrics)
}
# ===============================================================



# Validate data format
if(!response_var %in% colnames(train_data)) {
  stop(paste("Response variable", response_var, "Does not exist in the training data"))
}


train_data[[response_var]] <- factor(train_data[[response_var]], 
                                     levels = c("Control", "DN"))
formula <- as.formula(paste(response_var, "~ ."))

model_settings <- data.frame(
  AlgorithmName = c("RandomForest", "GradientBoosting", "SVM_Kernel",
                     "NeighborMethod","NeuralNet","BoostingMethod","PLSModel", 
                     "BayesMethod"),
  Implementation = c("rf", "xgbTree",  "svmRadial", 
                      "knn","nnet","gbm","pls", 
                     "nb")
)


# Create a list to store results

# Model Performance Information Storage:
train_metrics <- list()
test_metrics <- list()

train_roc_list <- list()  
test_roc_list <- list() 

modelContainer <- list()
AUCresults <- c()
training_times <- numeric()

# Add a residual calculation list in the model training loop
residuals_train_list <- list()
residuals_test_list <- list()

#Add a list of hyperparameters for the record grid.
best_tune_params <- list() 
# Start total timer
total_start <- Sys.time()

cat("===== Start model training ", format(total_start, "%Y-%m-%d %H:%M:%S"), " =====\n")


for (idx in seq_len(nrow(model_settings))) {
  algoName <- model_settings$AlgorithmName[idx]
  algoImpl <- model_settings$Implementation[idx]
  
  
  start_time <- Sys.time()
  cat(sprintf("\n[%d/%d] Start Training %s: %s\n", idx, nrow(model_settings), algoName, format(start_time, "%H:%M:%S")))
  
  tryCatch({
   
    slow_models <- c("SVM_Kernel", "NeuralNet", "GradientBoosting")
    if (algoName %in% slow_models) {
      cat(" \n")
    }
    
   
    cat("  - Start model training...\n")
    
    # Apply specific settings according to different algorithms
    if (algoName == "SVM_Kernel") {
      # SVM
      svm_tuneGrid <- expand.grid(
        sigma = c(0.01, 0.1, 1),
        C = c(0.25, 0.5, 1, 2)
      )
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   prob.model = TRUE, trControl = cv_control,
                                   tuneGrid = svm_tuneGrid)
    } else if (algoName == "GradientBoosting") {
      # XGBoost
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   trControl = cv_control,
                                   tuneGrid = expand.grid(nrounds=100, max_depth=3, eta=0.1,
                                                          gamma=0, colsample_bytree=0.7,
                                                          min_child_weight=1, subsample=0.7))
    } else if (algoName == "RandomForest") {
      # rf
      rf_tuneGrid <- expand.grid(mtry = c(2, 4, 6, 8, 10))
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   trControl = cv_control,
                                   tuneGrid = rf_tuneGrid)
    } else if (algoName == "NeighborMethod") {
      # KNN 
      knn_tuneGrid <- expand.grid(k = c(3, 5, 7, 9, 11, 13, 15))
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   trControl = cv_control,
                                   tuneGrid = knn_tuneGrid)
    } else if (algoName == "PLSModel") {
      # PLS 
      pls_tuneGrid <- expand.grid(ncomp = c(1, 2, 3, 4, 5))
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   trControl = cv_control,
                                   tuneGrid = pls_tuneGrid)
    } else if (algoName == "BoostingMethod") {
      # GBM
      gbm_tuneGrid <- expand.grid(
        n.trees = c(50, 100, 150),
        interaction.depth = c(1, 3, 5),
        shrinkage = c(0.01, 0.1),
        n.minobsinnode = c(5, 10)
      )
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   trControl = cv_control,
                                   tuneGrid = gbm_tuneGrid)
    } else if (algoName == "NeuralNet") {
      # NN
      nnet_tuneGrid <- expand.grid(
        size = c(3, 5, 7),
        decay = c(0, 0.001, 0.01)
      )
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   trControl = cv_control,
                                   tuneGrid = nnet_tuneGrid)
    } else if (algoName == "BayesMethod") {
      # NB
      nb_tuneGrid <- expand.grid(
        fL = c(0, 0.5, 1),
        usekernel = c(TRUE, FALSE),
        adjust = c(0.5, 1, 1.5)
      )
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   trControl = cv_control,
                                   tuneGrid = nb_tuneGrid)
    }   else {
      
      trainedModel <- caret::train(formula, data = train_data, method = algoImpl, 
                                   trControl = cv_control)
    }
    
   
    model_time <- round(as.numeric(difftime(Sys.time(), start_time, units = "secs")), 1)
    cat(sprintf("  - Training complete \n", model_time))
    
    # +++ Extract and output the best parameters +++
    cat("  - Optimal parameter combination:\n")
    print(trainedModel$bestTune)
    
    
    best_tune_params[[algoName]] <- trainedModel$bestTune
    
    
    cat("  - Start model evaluation...\n")
    
    # ===Training set performance metrics =========================================
    
    cv_probs <- trainedModel$pred[trainedModel$pred$rowIndex, "DN"]
    cv_indices <- trainedModel$pred[trainedModel$pred$rowIndex, "rowIndex"]
    
   
    truth_train <- ifelse(train_data[[response_var]][cv_indices] == "DN", 1, 0)
    
    
    train_metrics[[algoName]] <- calculate_metrics(truth_train, cv_probs)
    
    
    roc_train <- roc(truth_train, cv_probs)
    train_roc_list[[algoName]] <- roc_train
    
    # === Test set performance metrics =========================================
    test_probs <- predict(trainedModel, newdata = test_data, type = "prob")[, "DN"]
    
    
    test_metrics[[algoName]] <- calculate_metrics(test_group, test_probs)
    
    
    roc_test <- roc(test_group, test_probs)
    test_roc_list[[algoName]] <- roc_test
    
    
    modelContainer[[algoImpl]] <- trainedModel
    AUCresults <- c(AUCresults, paste0(algoName, ": ", 
                                       sprintf("%.03f", roc_test$auc)))  
    
   
    train_probs_full <- rep(NA, nrow(train_data))
    train_probs_full[trainedModel$pred$rowIndex] <- trainedModel$pred$DN
    train_probs_list[[algoName]] <- train_probs_full
    
   
    test_probs_list[[algoName]] <- test_probs
    
   
    cat(sprintf("  - Training set AUC: %.3f\n", auc(roc_train)))
    cat(sprintf("  - Test set AUC: %.3f\n", auc(roc_test)))
    
    
    training_times[algoName] <- model_time
    
  }, error = function(e) {
    
    error_time <- round(as.numeric(difftime(Sys.time(), start_time, units = "secs")), 1)
    cat(sprintf("  !  ( %s秒)\n", e$message, error_time))
    
    
    train_metrics[[algoName]] <- rep(NA, 7)
    test_metrics[[algoName]] <- rep(NA, 7)
    training_times[algoName] <- error_time
    
    best_tune_params[[algoName]] <- NA
  })
  
  # Display the completion status of a single model
  cat(sprintf("[%d/%d] Completed %s | Total time spent: %.1f秒\n", idx, nrow(model_settings), algoName, 
              as.numeric(difftime(Sys.time(), total_start, units = "secs"))))
  
  
  cat("-----------------------------------------\n")
}

total_time <- round(as.numeric(difftime(Sys.time(), total_start, units = "mins")), 1)
cat("\n===== Completed  ", total_time, "=====\n")




# === CatBoost ========================
cat("\n=====  CatBoost  =====\n")

# 1. Prepare the data format required for CatBoost
train_features <- train_data[, -which(names(train_data) == response_var)]
train_labels <- ifelse(train_data[[response_var]] == "DN", 1, 0)

test_features <- test_data
test_labels <- test_group  

# CatBoost Pool
train_features <- as.matrix(train_features)
mode(train_features) <- "numeric"
train_pool <- catboost.load_pool(data = train_features, label = as.numeric(train_labels))
test_features <- as.matrix(test_features)
mode(test_features) <- "numeric"
test_labels <- as.numeric(test_labels)
test_pool <- catboost.load_pool(data = test_features, label = test_labels)


# 2. Define parameter grid
catboost_grid <- expand.grid(
  depth = c(4, 6, 8),         
  learning_rate = c(0.01, 0.05, 0.1),  
  l2_leaf_reg = c(1, 3, 5)    
)

# Initialize optimal parameters and performance
best_auc <- 0
best_params <- NULL
best_iter <- NULL

# 3. Grid Search
cat("-- Start grid search to find the best parameters --\n")
for (i in 1:nrow(catboost_grid)) {
  params <- as.list(catboost_grid[i, ])
  
  
  cv_params <- list(
    iterations = 500,
    learning_rate = params$learning_rate,
    depth = params$depth,
    l2_leaf_reg = params$l2_leaf_reg,
    loss_function = 'Logloss',
    eval_metric = 'AUC',
    early_stopping_rounds = 50,
    random_seed = 42
  )
  
  
  cv_results <- catboost.cv(
    pool = train_pool,
    params = cv_params,
    fold_count = 10,
    partition_random_seed = 42,
    shuffle = TRUE
  )
  
 
  iter <- which.max(cv_results$test.AUC.mean)
  auc_value <- max(cv_results$test.AUC.mean)
  
  cat(sprintf(" %d/%d: depth=%d, lr=%.3f, l2=%.1f | : %d, AUC: %.4f\n",
              i, nrow(catboost_grid), params$depth, params$learning_rate, 
              params$l2_leaf_reg, iter, auc_value))
  
  # Update the best parameters
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_params <- cv_params
    best_iter <- iter
  }
}

# 4.Train the final model using the best parameters
cat(sprintf("\n Optimal parameters: depth=%d, lr=%.3f, l2=%.1f | Best iteration: %d, AUC: %.4f\n",
            best_params$depth, best_params$learning_rate, 
            best_params$l2_leaf_reg, best_iter, best_auc))

catboost_best_params <- data.frame(
  depth = best_params$depth,
  learning_rate = best_params$learning_rate,
  l2_leaf_reg = best_params$l2_leaf_reg,
  iterations = best_iter
)
best_tune_params[["CATBoost"]] <- catboost_best_params


catboost_params <- best_params
catboost_params$iterations <- best_iter

# 5. CatBoost
start_time_catboost <- Sys.time()
cat(sprintf(" CatBoost: %s\n", format(start_time_catboost, "%H:%M:%S")))

catboost_model <- catboost.train(
  learn_pool = train_pool,
  test_pool = test_pool,
  params = catboost_params
)


catboost_train_time <- round(as.numeric(difftime(Sys.time(), start_time_catboost, units = "secs")), 1)
cat(sprintf("CatBoost training completed \n", catboost_train_time))

# 4. Get predicted probability
train_catboost_preds <- catboost.predict(catboost_model, train_pool, prediction_type = "Probability")

test_catboost_preds <- catboost.predict(catboost_model, test_pool, prediction_type = "Probability")

algoName <- "CATBoost"


train_truth <- ifelse(train_data[[response_var]] == "DN", 1, 0)
train_metrics[[algoName]] <- calculate_metrics(train_truth, train_catboost_preds)

test_metrics[[algoName]] <- calculate_metrics(as.numeric(test_labels), test_catboost_preds)


roc_train_catboost <- roc(train_truth, train_catboost_preds)
roc_test_catboost <- roc(as.numeric(test_labels), test_catboost_preds)


train_roc_list[[algoName]] <- roc_train_catboost
test_roc_list[[algoName]] <- roc_test_catboost


modelContainer[["catboost"]] <- catboost_model
AUCresults <- c(AUCresults, paste0(algoName, ": ", sprintf("%.03f", roc_test_catboost$auc)))


train_probs_list[[algoName]] <- train_catboost_preds
test_probs_list[[algoName]] <- test_catboost_preds

# === Add CatBoost residual calculation ===
train_residuals_catboost <- train_truth - train_catboost_preds

test_residuals_catboost <- as.numeric(test_labels) - test_catboost_preds


residuals_train_list[[algoName]] <- train_residuals_catboost
residuals_test_list[[algoName]] <- test_residuals_catboost

training_times[algoName] <- catboost_train_time


cat(sprintf("  - CatBoost Training AUC: %.3f\n", auc(roc_train_catboost)))
cat(sprintf("  - CatBoost Testing AUC: %.3f\n", auc(roc_test_catboost)))


# === LightGBM ======================
cat("\n===== LightGBM  =====\n")
# 1. Prepare the data format required for LightGBM
train_features_lgb <- train_data[, -which(names(train_data) == response_var)]
train_labels_lgb <- ifelse(train_data[[response_var]] == "DN", 1, 0)

test_features_lgb <- test_data
test_labels_lgb <- as.numeric(test_group)

# Handling categorical variables
categorical_cols <- names(train_features_lgb)[sapply(train_features_lgb, is.factor)]

# Convert to matrix format
train_matrix_lgb <- as.matrix(train_features_lgb)
test_matrix_lgb <- as.matrix(test_features_lgb)

# 2. Create LightGBM dataset
dtrain_lgb <- lgb.Dataset(
  data = train_matrix_lgb,
  label = train_labels_lgb,
  categorical_feature = categorical_cols
)

dtest_lgb <- lgb.Dataset(
  data = test_matrix_lgb,
  label = test_labels_lgb,
  reference = dtrain_lgb,
  categorical_feature = categorical_cols
)

# 3. Define parameter grid
lgb_grid <- expand.grid(
  num_leaves = c(15, 31, 63),         
  learning_rate = c(0.01, 0.05, 0.1),  
  min_data_in_leaf = c(5, 10, 20),     
  lambda_l2 = c(0, 0.1, 0.5),        
  feature_pre_filter= F
)

# Initialize optimal parameters and performance
best_auc <- 0
best_params <- NULL
best_iter <- NULL

# 4. Grid Search
cat("-- Start grid search to find the best parameters --\n")
for (i in 1:nrow(lgb_grid)) {
  params <- as.list(lgb_grid[i, ])
  
  lgb_params <- list(
    objective = "binary",
    metric = "auc",
    num_leaves = params$num_leaves,
    learning_rate = params$learning_rate,
    min_data_in_leaf = params$min_data_in_leaf,
    lambda_l2 = params$lambda_l2,
    feature_fraction = 0.8,
    bagging_fraction = 0.8,
    bagging_freq = 5,
    verbosity = -1,
    seed = 42,
    feature_pre_filter = FALSE 
  )
  
  
  cv_model <- lgb.cv(
    params = lgb_params,
    data = dtrain_lgb,
    nrounds = 500,
    nfold = 10,
    stratified = TRUE,
    early_stopping_rounds = 50,
    eval_freq = 10
  )
  
  
  iter <- cv_model$best_iter
  auc_value <- max(unlist(cv_model$record_evals$valid$auc$eval))
  
  cat(sprintf(" %d/%d: leaves=%d, lr=%.3f, min_data=%d, l2=%.1f | : %d, AUC: %.4f\n",
              i, nrow(lgb_grid), params$num_leaves, params$learning_rate, 
              params$min_data_in_leaf, params$lambda_l2, iter, auc_value))
  
  # Update the best parameters
  if (auc_value > best_auc) {
    best_auc <- auc_value
    best_params <- lgb_params
    best_iter <- iter
  }
}

# 5. Train the final model using the best parameters
cat(sprintf("\n: leaves=%d, lr=%.3f, min_data=%d, l2=%.1f | : %d, AUC: %.4f\n",
            best_params$num_leaves, best_params$learning_rate, 
            best_params$min_data_in_leaf, best_params$lambda_l2, best_iter, best_auc))


lightgbm_best_params <- data.frame(
  num_leaves = best_params$num_leaves,
  learning_rate = best_params$learning_rate,
  min_data_in_leaf = best_params$min_data_in_leaf,
  lambda_l2 = best_params$lambda_l2,
  nrounds = best_iter
)
best_tune_params[["LightGBM"]] <- lightgbm_best_params

# 6. Training LightGBM
start_time_lgb <- Sys.time()
cat(sprintf("Start Training LightGBM: %s\n", format(start_time_lgb, "%H:%M:%S")))

lgb_model <- lgb.train(
  params = lgb_params,
  data = dtrain_lgb,
  valids = list(test = dtest_lgb),
  nrounds = 500,
  early_stopping_rounds = 50,
  eval_freq = 10
)


lgb_train_time <- round(as.numeric(difftime(Sys.time(), start_time_lgb, units = "secs")), 1)
cat(sprintf("LightGBM Training complete\n", lgb_train_time))

# 7. Get predicted probability
train_lgb_preds <- predict(lgb_model, train_matrix_lgb)

test_lgb_preds <- predict(lgb_model, test_matrix_lgb)

algoName <- "LightGBM"

train_metrics[[algoName]] <- calculate_metrics(train_labels_lgb, train_lgb_preds)


test_metrics[[algoName]] <- calculate_metrics(test_labels_lgb, test_lgb_preds)


roc_train_lgb <- roc(train_labels_lgb, train_lgb_preds)
roc_test_lgb <- roc(test_labels_lgb, test_lgb_preds)


train_roc_list[[algoName]] <- roc_train_lgb
test_roc_list[[algoName]] <- roc_test_lgb


modelContainer[["lightgbm"]] <- lgb_model
AUCresults <- c(AUCresults, paste0(algoName, ": ", sprintf("%.03f", roc_test_lgb$auc)))


# === Add LightGBM residual calculation ===
train_residuals_lgb <- train_labels_lgb - train_lgb_preds
test_residuals_lgb <- test_labels_lgb - test_lgb_preds

residuals_train_list[[algoName]] <- train_residuals_lgb
residuals_test_list[[algoName]] <- test_residuals_lgb

training_times[algoName] <- lgb_train_time


cat(sprintf("  - LightGBM Training AUC: %.3f\n", auc(roc_train_lgb)))
cat(sprintf("  - LightGBM Testing AUC: %.3f\n", auc(roc_test_lgb)))


cat("\Summary of Model Training Time:\n")
print(data.frame(
  Model = names(training_times),
  Train_time_seconds = unlist(training_times)
))


color_mapping <- c(
  BayesMethod = "#20B2AA",
  BoostingMethod = "#FFA500",
  CATBoost = 'green',
  GradientBoosting = "#98FB98",
  LightGBM = 'purple',
  NeighborMethod = "#FFFF00", 
  NeuralNet = "#0000FF",
  PLSModel = "#808000",
  RandomForest = "#FF00FF",
  SVM_Kernel = "#FA8072"
)

allcolour <- data.frame(color_mapping)$color_mapping

# === Performance ==============================================
library(gridExtra)
library(grid)

train_results <- bind_rows(train_metrics, .id = "Model")

colnames(train_results) <- c("Models", 
                             "Sensitivity", "Specificity", "Accuracy", 
                             "PPV", "NPV", 'F1')


write.csv(train_results, "2a_Train_Performance_Metrics.csv", row.names = FALSE)


pdf("2a_Train_Performance_Table.pdf", width = 12, height = 10)
grid.table(train_results, 
           rows = NULL,
           theme = ttheme_default(
             core = list(bg_params = list(fill = c("#F7F7F7", "#FFFFFF"), col = "gray"),
                         fg_params = list(cex = 0.8)),
             colhead = list(fg_params = list(cex = 0.9, fontface = "bold"))
           ))
dev.off()

# === Draw a line chart of training set metrics ===
library(ggplot2)
library(tidyr)


train_long <- gather(train_results, key = "Metric", value = "Value", -Models)


train_plot <- ggplot(train_long, aes(x = Metric, y = Value, group = Models, color = Models)) +
  geom_line(size = 1) +
  geom_point(size = 3) +
  labs(title = "Training Set Performance Metrics", 
       x = "Performance Metrics", 
       y = "Value") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(size = 12),
        legend.position = "bottom",
        legend.title = element_text(size = 12, face = "bold"),
        legend.text = element_text(size = 11),
        plot.title = element_text(hjust = 0.5, size = 16, face = "bold")) +
  scale_y_continuous(limits = c(0, 1)) +
  scale_color_manual(values = color_mapping)
train_plot 

ggsave("Train_Metrics_LinePlot.pdf", train_plot, width = 10, height = 8)
dev.off()

test_results <- bind_rows(test_metrics, .id = "Model")

colnames(test_results) <- c("Models", 
                            "Sensitivity", "Specificity", "Accuracy", 
                            "PPV", "NPV", 'F1')

write.csv(test_results, "Test_Performance_Metrics.csv", row.names = FALSE)

pdf("Test_Performance_Table.pdf", width = 12, height = 10)
grid.table(test_results, 
           rows = NULL,
           theme = ttheme_default(
             core = list(bg_params = list(fill = c("#F7F7F7", "#FFFFFF"), col = "gray"),
                         fg_params = list(cex = 0.8)),
             colhead = list(fg_params = list(cex = 0.9, fontface = "bold"))
           ))
dev.off()

test_long <- gather(test_results, key = "Metric", value = "Value", -Models)

test_plot <- ggplot(test_long, aes(x = Metric, y = Value, group = Models, color = Models)) +
  geom_line(size = 1) +
  geom_point(size = 3) +
  labs(title = "Validation Set Performance Metrics", 
       x = "Performance Metrics", 
       y = "Value") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(size = 12),
        legend.position = "bottom",
        legend.title = element_text(size = 12, face = "bold"),
        legend.text = element_text(size = 11),
        plot.title = element_text(hjust = 0.5, size = 16, face = "bold")) +
  scale_y_continuous(limits = c(-1, 1)) +
  scale_color_manual(values = color_mapping)
test_plot 

ggsave("Test_Metrics_LinePlot.pdf", test_plot, width = 10, height = 8)
dev.off()

# === AUC Confidence Interval ==============================================
train_auc_ci <- data.frame()
for (model_name in names(train_roc_list)) {
  if (!is.null(train_roc_list[[model_name]])) {
    ci <- ci.auc(train_roc_list[[model_name]])
    train_auc_ci <- rbind(train_auc_ci, data.frame(
      Model = model_name,
      AUC = auc(train_roc_list[[model_name]]),
      CI_lower = ci[1],
      CI_upper = ci[3]
    ))
  }
}

train_auc_ci$AUC_CI <- sprintf("%.3f (%.3f-%.3f)", 
                               train_auc_ci$AUC,
                               train_auc_ci$CI_lower,
                               train_auc_ci$CI_upper)

write.csv(train_auc_ci, "Train_AUC_Confidence_Intervals.csv", row.names = FALSE)

test_auc_ci <- data.frame()
for (model_name in names(test_roc_list)) {
  if (!is.null(test_roc_list[[model_name]])) {
    ci <- ci.auc(test_roc_list[[model_name]])
    test_auc_ci <- rbind(test_auc_ci, data.frame(
      Model = model_name,
      AUC = auc(test_roc_list[[model_name]]),
      CI_lower = ci[1],
      CI_upper = ci[3]
    ))
  }
}

test_auc_ci$AUC_CI <- sprintf("%.3f (%.3f-%.3f)", 
                              test_auc_ci$AUC,
                              test_auc_ci$CI_lower,
                              test_auc_ci$CI_upper)

write.csv(test_auc_ci, "Test_AUC_Confidence_Intervals.csv", row.names = FALSE)


# AUC Forest Plot

train_forest_df <- train_auc_ci %>%
  arrange(AUC)%>% # 
  mutate(
    Model = factor(Model, levels = rev(Model)), 
    AUC_label = sprintf("%.3f (%.3f-%.3f)", AUC, CI_lower, CI_upper)
  ) 


ggplot(train_forest_df, aes(x = AUC, y = Model)) +
  geom_point(aes(color = Model), size = 5, shape = 18) +  
  geom_errorbarh(aes(xmin = CI_lower, xmax = CI_upper, color = Model),
                 height = 0.1, size = 1.0) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = "gray", size = 0.8) + 
  geom_text(aes(label = AUC_label), 
            size = 4, hjust = 0.5, nudge_y = 0.3,check_overlap = TRUE, show.legend = FALSE) +  
  

  scale_x_continuous(limits = c(min(train_forest_df$CI_lower) * 0.95, max(train_forest_df$CI_upper) * 1.05),
                     breaks = seq(0.5, 1.0, by = 0.05), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = 0.6)) +
  scale_color_manual(values = color_mapping) +
  

  labs(title = "Forest Plot of Each Model AUC Score in Trainset",
       x = "AUC Score (95% CI)",
       y = "Models") +
  

  theme_minimal(base_size = 14) 

ggsave("Trainset_Forest_Plot_AUC.pdf", width = 12, height = 8, device = "pdf")

test_forest_df <- test_auc_ci %>%
  arrange(AUC)%>% 
  mutate(
    Model = factor(Model, levels = rev(Model)),  
    AUC_label = sprintf("%.3f (%.3f-%.3f)", AUC, CI_lower, CI_upper)
  ) 

ggplot(test_forest_df, aes(x = AUC, y = Model)) +
  geom_point(aes(color = Model), size = 5, shape = 18) +  
  geom_errorbarh(aes(xmin = CI_lower, xmax = CI_upper, color = Model),
                 height = 0.1, size = 1.0) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = "gray", size = 0.8) +
  geom_text(aes(label = AUC_label), 
            size = 4, hjust = 0.5, nudge_y = 0.3,check_overlap = TRUE, show.legend = FALSE) + 
  
  scale_x_continuous(limits = c(min(test_forest_df$CI_lower) * 0.95, max(test_forest_df$CI_upper) * 1.05),
                     breaks = seq(0.5, 1.0, by = 0.05), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = 0.6)) +
  scale_color_manual(values = color_mapping) +
  
  labs(title = "Forest Plot of Each Model AUC Score in Testset",
       x = "AUC Score (95% CI)",
       y = "Models") +
  
  
  theme_minimal(base_size = 14) 

ggsave("Testset_Forest_Plot_AUC.pdf", width = 12, height = 8, device = "pdf")
dev.off()



AUCresults
# ===Find the best model ===
best_model_name <- test_auc_ci$Model[which.max(test_auc_ci$AUC)]
best_model_name <- "CATBoost"
cat(sprintf("Best model: %s (AUC = %.3f)\n", best_model_name, max(test_auc_ci$AUC)))

best_model_name <- tolower(best_model_name)

if (best_model_name == "catboost") {
  final_model <- modelContainer[["catboost"]]
  
  # CatBoost
  predict_catboost <- function(model, newdata) {
    pool <- catboost.load_pool(newdata)
    probs <- catboost.predict(model, pool, prediction_type = "Probability")
    pred_labels <- ifelse(probs > 0.5, "DN", "Control")
    return(list(probs = probs, labels = factor(pred_labels, levels = c("Control", "DN"))))
  }
  
} else if (best_model_name == "lightgbm") {
  final_model <- modelContainer[["lightgbm"]]
  
  # LightGBM
  predict_lightgbm <- function(model, newdata) {
    probs <- predict(model, as.matrix(newdata))
    pred_labels <- ifelse(probs > 0.5, "DN", "Control")
    return(list(probs = probs, labels = factor(pred_labels, levels = c("Control", "DN"))))
  }
  
} else {
  impl <- model_settings$Implementation[
    tolower(model_settings$AlgorithmName) == best_model_name
  ]
  final_model <- train(formula, train_data,
                       method = impl,
                       trControl = cv_control)
  
  # caret
  predict_caret <- function(model, newdata) {
    probs <- predict(model, newdata = newdata, type = "prob")[,"DN"]
    pred_labels <- predict(model, newdata = newdata)
    return(list(probs = probs, labels = pred_labels))
  }
}

predict_catboost <- function(model, newdata) {
  newdata <- as.matrix(newdata)
  mode(newdata) <- "numeric"  
  pool <- catboost.load_pool(newdata)
  probs <- catboost.predict(model, pool, prediction_type = "Probability")
  pred_labels <- ifelse(probs > 0.5, "DN", "Control")
  return(list(probs = probs, labels = factor(pred_labels, levels = c("Control", "DN"))))
}


######SHAP

pred_wrapper <- function(model, model_type, newdata) {
  if (model_type == "caret") {
    return(predict(model, newdata = newdata, type = "prob")[, "DN"])
    
  } else if (model_type == "catboost") {
    newdata <- as.matrix(newdata)
    mode(newdata) <- "numeric"        
    pool <- catboost.load_pool(newdata)
    return(catboost.predict(model, pool, prediction_type = "Probability"))
    
  } else if (model_type == "lightgbm") {
    return(predict(model, as.matrix(newdata)))
    
  } else {
    stop("Unknown model_type: ", model_type)
  }
}


# # Identify the best model type
best_model_type <- case_when(
  best_model_name %in% model_settings$AlgorithmName ~ "caret",
   best_model_name == "catboost" ~ "catboost",
   best_model_name == "LightGBM" ~ "lightgbm"
 )


 
print(class(final_model))
 
 ## ===== SHAP Calculation =====
if (inherits(final_model, "train")) {                # caret 
   shap_values <- kernelshap(
     final_model,
     X = train_data[, -ncol(train_data)],
     pred_fun = function(m, x) predict(m, as.data.frame(x), type = "prob")[, "DN"]
   )
   shap_vis <- shapviz(shap_values, train_data[, -ncol(train_data)])
   
 } else if (inherits(final_model, "catboost.Model")) { # CatBoost
   
   x_train <- as.matrix(train_data[, -which(names(train_data) == response_var)])
   mode(x_train) <- "numeric"
   pool_train <- catboost.load_pool(x_train)
   shap_values_matrix <- catboost.get_feature_importance(
     final_model, pool_train, type = "ShapValues"
   )
   shap_values <- shap_values_matrix[, -ncol(shap_values_matrix)]
   baseline <- shap_values_matrix[1, ncol(shap_values_matrix)]
   colnames(shap_values) <- colnames(x_train)
   shap_vis <- shapviz(shap_values, X = x_train, baseline = baseline)
   cat("CatBoost SHAP \n")
   
 } else if (inherits(final_model, "lgb.Booster")) {   # LightGBM
   if (!requireNamespace("fastshap", quietly = TRUE)) install.packages("fastshap")
   library(fastshap)
   pred_fun <- function(object, newdata) predict(object, as.matrix(newdata))
   shap_values <- fastshap::explain(
     final_model,
     X = as.data.frame(train_data[, -which(names(train_data) == response_var)]),
     pred_wrapper = pred_fun,
     nsim = 10
   )
   shap_vis <- shapviz(shap_values,
                       X = train_data[, -which(names(train_data) == response_var)])
   cat("LightGBM SHAP \n")
   
 } else {
   stop("final_model ：", class(final_model))
 }

 feature_importance <- colMeans(abs(shap_vis$S))
 
 

# # Feature Importance Ranking
sorted_features <- names(sort(feature_importance, decreasing = TRUE))

visualization_theme <- theme_minimal() + 
  theme(plot.title = element_text(face = "bold", size = 14),
        axis.title = element_text(size = 12))

print(best_model_name)   
print(class(final_model)) 
sv_importance
# 1. Feature Importance Bar Chart (Global Explanation)
pdf("13_SHAP_Feature_Importance_Barplot_cat.pdf", width=8, height=10)
sv_importance(shap_vis, kind="bar", show_numbers=TRUE,max_display = 30L) +
  visualization_theme +
  labs(title = "Feature Importance (Mean Absolute SHAP)",
       subtitle = "Average impact magnitude of each feature on model predictions",
       x = "Mean |SHAP value|", y = "Feature",
       caption = "Bar height indicates feature importance, with value showing mean absolute SHAP")
dev.off()

# 2. Bee swarm plot (feature effect distribution)
pdf("14_SHAP_BeeSwarm_Plot_cat.pdf", width=8, height=10)
sv_importance(shap_vis, kind="bee", show_numbers=TRUE,max_display = 30L)+
  scale_color_gradientn(colours = c("#3f4a8b", "white", "#d43a51"))  +
  visualization_theme +
  labs(title = "SHAP Value Distribution (Bee Swarm)",
       subtitle = "Each point represents one sample, color indicates feature value",
       x = "SHAP value (impact on model output)",
       y = "Feature",
       caption = "Red: high feature values | Blue: low feature values | Horizontal spread: direction of effect")
dev.off()

# 3. Feature Dependency Diagram

pdf("15_SHAP_Feature_16.pdf", width = 6, height = 5)

sv_dependence(
  color_var = "auto",
  color     = "#3b528b",
  shap_vis,
  sorted_features[16]
) +
  scale_color_gradientn(colours = c("#3f4a8b", "white", "#d43a51")) +
  geom_smooth(
    method = "loess",
    span = 0.5,
    se     = TRUE,
    color  = "#FFA07A",
    linetype = "solid",
    size   = 0.8
  ) +
  visualization_theme

dev.off()
# Predicting student dropout from higher education
# Author: Baojing Cai
# Original coursework: February 2025
#
# Data: UCI ML Repository - Predict Students' Dropout and Academic Success
#       Realinho et al. (2021), CC BY 4.0, https://doi.org/10.24432/C5MC89
# Run from the repository root.

# Load necessary packages
library(tidyverse)
library(psych)
library(caret)
library(class) # For KNN
library(rpart)# For Decision Tree
library(randomForest) # For Random Forest
library(rpart.plot)
library(nnet)
library(reshape2) # For melt()

# Load dataset (paths are relative to the repository root)
df <- read.csv("data/student_dropout.csv", sep = ";", header = TRUE)

#############################################################################
# Step 1: Data Preprocessing

# Basic exploration
str(df)
summary(df)
head(df, n = 10)

# Missing values
sum(is.na(df)) # Total missing values
df<- na.omit(df) # Removing rows with any missing values

# Descriptive statistics
describe(df)

# Frequency tables and chart
table(df$Target)
prop.table(table(df$Target))

# Plot the Target variable
ggplot(df, aes(x = Target)) +
  geom_bar(fill = "blue") +
  geom_text(aes(label = paste0(..count.., " (", round(..count../sum(..count..)*100, 1), "%)")),
            stat = "count", 
            vjust = -0.5, 
            color = "black", 
            size = 5) +
  labs(title = "Class Distribution", x = "Student Outcome", y = "Frequency") +
  theme_minimal()

#############################################################################
# Step 2: Identifying the Most Influential Variables for Interpretability

# Convert Target variable to factor for classification
df$Target <- as.factor(df$Target) 

# Define control with 10-fold cross-validation
control <- rfeControl(functions = rfFuncs, method = "cv", number = 10)

# Run Recursive Feature Elimination
set.seed(86)
rfe_results <- rfe(df[, -ncol(df)], df$Target, sizes = c(1:10), rfeControl = control)

# Print the summary of RFE results
print(rfe_results)

# Extract top 10 features
top_10_features <- predictors(rfe_results)[1:10]
print(top_10_features)

# Create a sub-dataframe with top 10 features and the target variable
sub_df <- df[, c(top_10_features, "Target")]
print(head(sub_df))

# Transform the feature 'Course' code to integers
sub_df$Course <- as.numeric(as.factor(sub_df$Course))

# Check the mapping
levels(as.factor(sub_df$Course))
table(sub_df$Course)

#############################################################################
# Step 3: Train-Test Split

# Split data into training and testing sets (80%-20%)
index <- createDataPartition(sub_df$Target, p = 0.8, list = FALSE)
train_data <- sub_df[index, ]
test_data <- sub_df[-index, ]

# Check dimensions
dim(train_data)
dim(test_data)

#############################################################################
# Step 4: Model Training

##### a. Train K-Nearest Neighbors (KNN) Model

# Normalize numerical features for KNN
preprocess_model <- preProcess(train_data[, -ncol(train_data)], 
                               method = c("center", "scale")) # z-score
train_norm <- predict(preprocess_model, train_data[, -ncol(train_data)])
test_norm <- predict(preprocess_model, test_data[, -ncol(test_data)])

# Combine normalized top 10 features with Target variable
train_final <- cbind(train_norm, Target = train_data$Target)
test_final <- cbind(test_norm, Target = test_data$Target)

# KNN hyperparameter tuning 
knn_tuned <- train(
  Target ~ ., data = train_final,
  method = "knn",
  tuneGrid = expand.grid(k = seq(3, 15, by = 2)),
  trControl = trainControl(method = "cv", number = 10)
)

# Best k value (k=15)
print(knn_tuned$bestTune)

# Evaluate tuned KNN Model
best_knn_pred <- predict(knn_tuned, test_final)
confusionMatrix(best_knn_pred, test_final$Target)


##### b. Train Decision Tree Model

# Hyper-parameter tuning using cross-validation to find the best cp
dt_pruned <- train(Target ~ .,
                  data = train_final,
                  method = 'rpart',
                  trControl = trainControl(method = "cv", number = 10), 
                  tuneLength  = 10) # Search over 10 potential cp values

# Best complexity parameter (cp = 0.00282)
print(dt_pruned) 

# Train best DT using the best cp
best_dt <- rpart(Target ~ .,
                 data = train_final,
                 method = 'class',
                 control = list(cp = dt_pruned$bestTune$cp))

# Visualize the pruned DT model
rpart.plot(best_dt,
           box.palette = 'Auto',
           yesno = 2)

# Evaluate the pruned DT model
best_dt_pred <- predict(best_dt, test_final, type = "class")
confusionMatrix(best_dt_pred, test_final$Target)

##### c. Train Random Forest Model

rf_tuned <- train(Target ~ ., 
                  data = train_final,
                  method = "rf",
                  tuneGrid = expand.grid(mtry = seq(2, 6, by = 1)),  # Adjust the number of features per tree
                  trControl = trainControl(method = "cv", number = 10))

# Best parameters(mtry=3)
print(rf_tuned$bestTune)

# Evaluate tuned RF model
best_rf_pred <- predict(rf_tuned, test_final)
confusionMatrix(best_rf_pred, test_final$Target)

#############################################################################
# Step 5: Model Comparison and Selection

# Function to extract key performance metrics from confusion matrix
extract_metrics <- function(conf_matrix) {
  list(
    Accuracy = conf_matrix$overall["Accuracy"],
    Precision = mean(conf_matrix$byClass[, "Precision"], na.rm = TRUE),  # Average over all classes
    Recall = mean(conf_matrix$byClass[, "Recall"], na.rm = TRUE),
    F1_Score = mean(conf_matrix$byClass[, "F1"], na.rm = TRUE)
  )
}

# Compute metrics for each model
knn_metrics <- extract_metrics(confusionMatrix(best_knn_pred, test_final$Target))
dt_metrics <- extract_metrics(confusionMatrix(best_dt_pred, test_final$Target))
rf_metrics <- extract_metrics(confusionMatrix(best_rf_pred, test_final$Target))

# Create a data frame to summarize results
model_comparison <- data.frame(
  Model = c("KNN", "Decision Tree", "Random Forest"),
  Accuracy = c(knn_metrics$Accuracy, dt_metrics$Accuracy, rf_metrics$Accuracy),
  Precision = c(knn_metrics$Precision, dt_metrics$Precision, rf_metrics$Precision),
  Recall = c(knn_metrics$Recall, dt_metrics$Recall, rf_metrics$Recall),
  F1_Score = c(knn_metrics$F1_Score, dt_metrics$F1_Score, rf_metrics$F1_Score)
)

# Print model performance comparison
print(model_comparison)

# Create a data frame
model_comparison <- data.frame(
  Model = c("KNN", "Decision Tree", "Random Forest"),
  Accuracy = c(0.7565, 0.7678, 0.7542),
  Precision = c(0.6949, 0.7435, 0.6981),
  Recall = c(0.6545, 0.6582, 0.6607),
  F1_Score = c(0.6613, 0.6717, 0.6699)
)

# Melt data for ggplot
model_comparison_long <- melt(model_comparison, id.vars = "Model")

# Plot the indicators in bar chart
ggplot(model_comparison_long, aes(x = Model, y = value, fill = variable)) +
  geom_bar(stat = "identity", position = "dodge") +
  theme_minimal() +
  labs(title = "Model Performance Comparison",
       x = "Model",
       y = "Score",
       fill = "Metric") +
  scale_y_continuous(breaks = seq(0.65, 0.8, 0.05)) 

# Model Selection
saveRDS(rf_tuned, "best_model.rds")
best_model <- readRDS("best_model.rds")


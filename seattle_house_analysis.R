# Seattle House Price Prediction - Machine Learning Analysis
# Author: Yiqing Qu
# Date: December 26, 2025

# Install and load required packages
if(!require(tidyverse)) install.packages("tidyverse")
if(!require(caret)) install.packages("caret")
if(!require(randomForest)) install.packages("randomForest")
if(!require(gbm)) install.packages("gbm")
if(!require(corrplot)) install.packages("corrplot")
if(!require(ggplot2)) install.packages("ggplot2")
if(!require(gridExtra)) install.packages("gridExtra")

library(tidyverse)
library(caret)
library(randomForest)
library(gbm)
library(corrplot)
library(ggplot2)
library(gridExtra)

# Set seed for reproducibility
set.seed(123)

# Data Loading
cat("Loading Seattle House Price dataset...\n")
data <- read.csv("house_price_data.csv", stringsAsFactors = FALSE)

cat("Dataset loaded successfully!\n")
cat("Dimensions:", dim(data), "\n")
cat("Variables:", names(data), "\n\n")

# Initial data exploration
str(data)
summary(data)

# DATA CLEANING AND PREPROCESSING

# Remove duplicate rows if any
data <- data %>% distinct()

# Check for missing values
cat("\nMissing values per column:\n")
print(colSums(is.na(data)))

# Handle missing values
data <- na.omit(data)

cat("\nAfter removing NA, dimensions:", dim(data), "\n")

# Convert lot_size from acres to sqft where needed
data <- data %>%
  mutate(
    lot_size_sqft = case_when(
      lot_size_units == "acre" ~ lot_size * 43560,  # Convert acres to sqft
      lot_size_units == "sqft" ~ lot_size,
      TRUE ~ lot_size
    )
  )

# Feature Engineering
# Create meaningful derived features
data <- data %>%
  mutate(
    # Price per square foot
    price_per_sqft = price / size,
    
    # Living to lot ratio
    living_lot_ratio = size / lot_size_sqft,
    
    # Total rooms
    total_rooms = beds + baths,
    
    # Bathroom to bedroom ratio
    bath_bed_ratio = baths / beds,
    
    # Size categories
    size_category = cut(size, 
                        breaks = c(0, 1000, 1500, 2000, 3000, Inf),
                        labels = c("Small", "Medium", "Large", "Very Large", "Luxury")),
    
    # Log transformations for skewed variables
    log_price = log(price),
    log_size = log(size),
    log_lot_size = log(lot_size_sqft + 1)  # Add 1 to avoid log(0)
  )

# Convert categorical variables to factors
data$size_category <- as.factor(data$size_category)

# Keep only numeric features for modeling (exclude text columns and engineered categoricals)
data_for_modeling <- data %>%
  select(beds, baths, size, lot_size_sqft, zip_code, price_per_sqft,
         living_lot_ratio, total_rooms, bath_bed_ratio, 
         log_size, log_lot_size, price)

# Remove any remaining NA or infinite values
data_for_modeling <- data_for_modeling %>%
  filter(is.finite(living_lot_ratio) & 
           is.finite(bath_bed_ratio) &
           is.finite(log_lot_size))

cat("\nFinal dataset dimensions:", dim(data_for_modeling), "\n")

# EXPLORATORY DATA ANALYSIS

cat("\n==========================================\n")
cat("EXPLORATORY DATA ANALYSIS\n")
cat("==========================================\n")

# Price distribution
p1 <- ggplot(data, aes(x = price)) +
  geom_histogram(bins = 50, fill = "steelblue", color = "black") +
  scale_x_continuous(labels = scales::dollar) +
  labs(title = "Distribution of House Prices", x = "Price ($)", y = "Count") +
  theme_minimal()

p2 <- ggplot(data, aes(x = log_price)) +
  geom_histogram(bins = 50, fill = "darkgreen", color = "black") +
  labs(title = "Distribution of Log(Price)", x = "Log(Price)", y = "Count") +
  theme_minimal()

# Price by bedrooms
p3 <- ggplot(data, aes(x = as.factor(beds), y = price)) +
  geom_boxplot(fill = "lightblue") +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = "Price by Number of Bedrooms", 
       x = "Number of Bedrooms", y = "Price ($)") +
  theme_minimal()

# Size vs Price
p4 <- ggplot(data, aes(x = size, y = price)) +
  geom_point(alpha = 0.5, color = "steelblue") +
  geom_smooth(method = "lm", color = "red", se = TRUE) +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = "House Size vs Price", 
       x = "Size (sqft)", y = "Price ($)") +
  theme_minimal()

# Correlation analysis
numeric_vars <- data_for_modeling %>% select_if(is.numeric)
correlation_matrix <- cor(numeric_vars, use = "complete.obs")

# Print top correlations with price
price_correlations <- correlation_matrix[, "price"]
price_correlations <- sort(price_correlations, decreasing = TRUE)
cat("\nTop correlations with price:\n")
print(price_correlations)

# Create correlation plot
png("correlation_plot.png", width = 800, height = 800)
corrplot(correlation_matrix, method = "color", type = "upper", 
         tl.cex = 0.8, tl.col = "black", 
         title = "Correlation Matrix of Features")
dev.off()

# Summary statistics
cat("\nSummary Statistics:\n")
cat("Mean Price: $", format(mean(data$price), big.mark = ","), "\n")
cat("Median Price: $", format(median(data$price), big.mark = ","), "\n")
cat("Price Range: $", format(min(data$price), big.mark = ","), 
    " to $", format(max(data$price), big.mark = ","), "\n")
cat("Mean Size: ", round(mean(data$size)), " sqft\n")
cat("Mean Beds: ", round(mean(data$beds), 1), "\n")
cat("Mean Baths: ", round(mean(data$baths), 1), "\n")

# DATA SPLITTING

cat("\n==========================================\n")
cat("DATA SPLITTING\n")
cat("==========================================\n")

# Split data into training (80%) and testing (20%)
train_index <- createDataPartition(data_for_modeling$price, p = 0.8, list = FALSE)
train_data <- data_for_modeling[train_index, ]
test_data <- data_for_modeling[-train_index, ]

cat("Training set size:", nrow(train_data), "\n")
cat("Test set size:", nrow(test_data), "\n")

# MODEL 1: RANDOM FOREST

cat("\n==========================================\n")
cat("TRAINING RANDOM FOREST MODEL\n")
cat("==========================================\n")

# Train Random Forest with cross-validation
rf_control <- trainControl(
  method = "cv", 
  number = 5, 
  verboseIter = TRUE,
  savePredictions = "final"
)

rf_model <- train(
  price ~ .,
  data = train_data,
  method = "rf",
  trControl = rf_control,
  ntree = 100,
  importance = TRUE,
  tuneGrid = data.frame(mtry = c(3, 4, 5))
)

print(rf_model)

# Make predictions
rf_predictions <- predict(rf_model, test_data)

# Calculate metrics
rf_rmse <- RMSE(rf_predictions, test_data$price)
rf_r2 <- R2(rf_predictions, test_data$price)
rf_mae <- MAE(rf_predictions, test_data$price)

cat("\nRandom Forest Results:\n")
cat("RMSE: $", format(rf_rmse, big.mark = ",", scientific = FALSE), "\n")
cat("R-squared:", round(rf_r2, 4), "\n")
cat("MAE: $", format(rf_mae, big.mark = ",", scientific = FALSE), "\n")

# Variable importance
var_importance <- varImp(rf_model)
cat("\nTop 10 Important Variables (Random Forest):\n")
print(var_importance)

# Plot variable importance
png("rf_importance.png", width = 800, height = 600)
plot(var_importance, top = 10, main = "Random Forest: Top 10 Feature Importance")
dev.off()

# MODEL 2: GRADIENT BOOSTING MACHINE (GBM)

cat("\n==========================================\n")
cat("TRAINING GRADIENT BOOSTING MODEL\n")
cat("==========================================\n")

# Train GBM with cross-validation
gbm_control <- trainControl(
  method = "cv", 
  number = 5, 
  verboseIter = TRUE,
  savePredictions = "final"
)

gbm_model <- train(
  price ~ .,
  data = train_data,
  method = "gbm",
  trControl = gbm_control,
  verbose = FALSE,
  tuneGrid = expand.grid(
    n.trees = c(100, 200),
    interaction.depth = c(3, 5),
    shrinkage = c(0.1),
    n.minobsinnode = c(10)
  )
)

print(gbm_model)

# Make predictions
gbm_predictions <- predict(gbm_model, test_data)

# Calculate metrics
gbm_rmse <- RMSE(gbm_predictions, test_data$price)
gbm_r2 <- R2(gbm_predictions, test_data$price)
gbm_mae <- MAE(gbm_predictions, test_data$price)

cat("\nGradient Boosting Results:\n")
cat("RMSE: $", format(gbm_rmse, big.mark = ",", scientific = FALSE), "\n")
cat("R-squared:", round(gbm_r2, 4), "\n")
cat("MAE: $", format(gbm_mae, big.mark = ",", scientific = FALSE), "\n")

# MODEL COMPARISON

cat("\n==========================================\n")
cat("MODEL COMPARISON SUMMARY\n")
cat("==========================================\n")

results_df <- data.frame(
  Model = c("Random Forest", "Gradient Boosting"),
  RMSE = c(rf_rmse, gbm_rmse),
  R_squared = c(rf_r2, gbm_r2),
  MAE = c(rf_mae, gbm_mae)
)

print(results_df)

# Determine best model
best_model_name <- results_df$Model[which.min(results_df$RMSE)]
cat("\nBest performing model:", best_model_name, "\n")

# VISUALIZATION OF RESULTS

cat("\n==========================================\n")
cat("GENERATING VISUALIZATIONS\n")
cat("==========================================\n")

# Actual vs Predicted plots
rf_plot_data <- data.frame(
  Actual = test_data$price, 
  Predicted = rf_predictions,
  Residuals = test_data$price - rf_predictions
)

gbm_plot_data <- data.frame(
  Actual = test_data$price, 
  Predicted = gbm_predictions,
  Residuals = test_data$price - gbm_predictions
)

p5 <- ggplot(rf_plot_data, aes(x = Actual, y = Predicted)) +
  geom_point(alpha = 0.5, color = "steelblue") +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed", size = 1) +
  scale_x_continuous(labels = scales::dollar) +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = paste("Random Forest: Actual vs Predicted (R² =", round(rf_r2, 3), ")"),
       x = "Actual Price ($)", y = "Predicted Price ($)") +
  theme_minimal()

p6 <- ggplot(gbm_plot_data, aes(x = Actual, y = Predicted)) +
  geom_point(alpha = 0.5, color = "darkgreen") +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed", size = 1) +
  scale_x_continuous(labels = scales::dollar) +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = paste("Gradient Boosting: Actual vs Predicted (R² =", round(gbm_r2, 3), ")"),
       x = "Actual Price ($)", y = "Predicted Price ($)") +
  theme_minimal()

# Residuals plots
p7 <- ggplot(rf_plot_data, aes(x = Predicted, y = Residuals)) +
  geom_point(alpha = 0.5, color = "steelblue") +
  geom_hline(yintercept = 0, color = "red", linetype = "dashed", size = 1) +
  scale_x_continuous(labels = scales::dollar) +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = "Random Forest: Residuals Plot",
       x = "Predicted Price ($)", y = "Residuals ($)") +
  theme_minimal()

p8 <- ggplot(gbm_plot_data, aes(x = Predicted, y = Residuals)) +
  geom_point(alpha = 0.5, color = "darkgreen") +
  geom_hline(yintercept = 0, color = "red", linetype = "dashed", size = 1) +
  scale_x_continuous(labels = scales::dollar) +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = "Gradient Boosting: Residuals Plot",
       x = "Predicted Price ($)", y = "Residuals ($)") +
  theme_minimal()

# Save all plots
cat("\nSaving visualizations...\n")

# Save plots as PDF
pdf("analysis_plots.pdf", width = 12, height = 8)
print(p1)
print(p2)
print(p3)
print(p4)
print(p5)
print(p6)
print(p7)
print(p8)
grid.arrange(p1, p2, ncol = 2)
grid.arrange(p3, p4, ncol = 2)
grid.arrange(p5, p6, ncol = 2)
grid.arrange(p7, p8, ncol = 2)
dev.off()

cat("Plots saved as 'analysis_plots.pdf'\n")

# Save additional plots as PNG
png("actual_vs_predicted.png", width = 1200, height = 600)
grid.arrange(p5, p6, ncol = 2)
dev.off()

png("residuals.png", width = 1200, height = 600)
grid.arrange(p7, p8, ncol = 2)
dev.off()

# Save models for future use
saveRDS(rf_model, "random_forest_model.rds")
saveRDS(gbm_model, "gradient_boosting_model.rds")

# Save results to CSV
write.csv(results_df, "model_comparison.csv", row.names = FALSE)
write.csv(rf_plot_data, "rf_predictions.csv", row.names = FALSE)
write.csv(gbm_plot_data, "gbm_predictions.csv", row.names = FALSE)

cat("\n==========================================\n")
cat("ANALYSIS COMPLETE!\n")
cat("==========================================\n")
cat("\nFiles saved:\n")
cat("- analysis_plots.pdf (all visualizations)\n")
cat("- correlation_plot.png\n")
cat("- rf_importance.png\n")
cat("- actual_vs_predicted.png\n")
cat("- residuals.png\n")
cat("- random_forest_model.rds\n")
cat("- gradient_boosting_model.rds\n")
cat("- model_comparison.csv\n")
cat("- rf_predictions.csv\n")
cat("- gbm_predictions.csv\n")

cat("\nProject completed successfully!\n")
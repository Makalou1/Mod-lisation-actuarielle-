install.packages('car')
install.packages('xgboost')
install.packages('statmod')
install.packages("SHAPforxgboost")
install.packages("data.table")

library(CASdatasets)
library(tidyverse)
library(MASS)
library(car)
library(boot)
library(caret)
library(xgboost)
library(statmod)
library(SHAPforxgboost)
library(data.table)

##  

data("freMTPL2freq")
df_Claim <- freMTPL2freq
head(df_Claim)
data("freMTPL2sev")
df_sev <- freMTPL2sev
head(df_sev)
mean(df_Claim$ClaimNb)
sd(df_Claim$ClaimNb)

df_sev[duplicated(df_sev$IDpol), ]

# Préparation des données pour la sévérité
resume_sev <- df_sev %>%
  group_by(IDpol) %>%
  summarise(ClaimAmount = sum(ClaimAmount)) %>%
  ungroup()

dim(resume_sev)
dim(df_Claim)

# Fusion avec des deux datasets  
df_full <- df_Claim %>%
  left_join(df_sev, by = "IDpol") %>%
  mutate(ClaimAmount = ifelse(is.na(ClaimAmount), 0, ClaimAmount))

head(df_full)

min(df_full$BonusMalus)

ggplot(df_severity, aes(x=BonusMalus)) + 
  geom_boxplot()


 df_severity <- df_full %>%
  filter(ClaimAmount > 0) %>%
  mutate(
    Severity = ClaimAmount / ClaimNb, # cela dépend de l'agrégation des données
    
    # Variables catégorielles
    across(c(VehBrand, VehGas, Region, Area), as.factor),
    
    # Variables continues
    #BonusMalus = pmin(BonusMalus, 150),
    BonusMalus = log(BonusMalus),
    Density = log(Density),
    
    # Dichotomisation avec case_when (plus lisible)
    VehAge_classe = case_when(
      VehAge <= 5 ~ "0-5 ans",
      VehAge <= 10 ~ "6-10 ans",
      VehAge <= 15 ~ "11-15 ans",
      TRUE ~ "15+ ans"
    ) %>% factor(levels = c("0-5 ans", "6-10 ans", "11-15 ans", "15+ ans")),
    
    DrivAge_classe = case_when(
      DrivAge <= 25 ~ "Jeune (≤25)",
      DrivAge <= 40 ~ "Adulte (26-40)",
      DrivAge <= 60 ~ "Mature (41-60)",
      TRUE ~ "Senior (61+)"
    ) %>% factor(levels = c("Jeune (≤25)", "Adulte (26-40)", "Mature (41-60)", "Senior (61+)"))
  )

 head(df_severity)
 
 
 
# Statistiques descriptives
summary(df_severity)

# Vérifier la distribution
table(df_severity$VehAge_classe)
table(df_severity$DrivAge_classe)

# Distribution de la sévérité
ggplot(df_severity, aes(x = Severity)) +
  geom_histogram(bins = 50, fill = "steelblue", color = "black") +
  scale_x_log10() +  # Échelle log pour mieux visualiser
  labs(title = "Distribution de la sévérité des sinistres",
       x = "Sévérité (échelle log)", y = "Fréquence") +
  theme_minimal()

# Boxplot par région
ggplot(df_severity, aes(x = Region, y = Severity)) +
  geom_boxplot(fill = "lightblue") +
  scale_y_log10() +
  labs(title = "Sévérité par région", x = "Région", y = "Sévérité (log)") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))



# Distribution des classes d'âge véhicule
ggplot(df_severity, aes(x = VehAge_classe, y = Severity)) +
  geom_boxplot(fill = "lightblue") +
  scale_y_log10() +
  labs(title = "Sévérité par classe d'âge du véhicule",
       x = "Âge du véhicule", y = "Sévérité (log)")

# Distribution des classes d'âge conducteur
ggplot(df_severity, aes(x = DrivAge_classe, y = Severity)) +
  geom_boxplot(fill = "lightgreen") +
  scale_y_log10() +
  labs(title = "Sévérité par classe d'âge du conducteur",
       x = "Âge du conducteur", y = "Sévérité (log)")


## Modélisation
# Séparation train/test
set.seed(123)
train_index <- createDataPartition(df_severity$Severity, p = 0.8, list = FALSE)
sev_train <- df_severity[train_index, ]
sev_test <- df_severity[-train_index, ]



### Modele Gamma
model_gamma <- glm(
  log(Severity) ~ VehAge_classe + DrivAge_classe + BonusMalus + Density + 
    VehBrand + VehGas + Region + Area,
  family = Gamma(link = "log"),
  data = sev_train,
  control = list(maxit = 100)  # Augmenter le nombre d'itérations
)

# Résumé du modèle
summary(model_gamma)

# Test de significativité globale
anova(model_gamma, test = "Chisq")

# Diagnostics classiques
par(mfrow = c(2, 2))
plot(model_gamma)
#Vérification de la dispersion
phi <- sum(residuals(model_gamma, type = "pearson")^2) / df.residual(model_gamma)
cat("Paramètre de dispersion estimé :", phi, "\n")

library(lmtest)
bptest(model_gamma)

# Analyse des résidus
residuals_df <- data.frame(
  fitted = fitted(model_gamma),
  pearson = residuals(model_gamma, type = "pearson"),
  deviance = residuals(model_gamma, type = "deviance")
)

ggplot(residuals_df, aes(x = fitted, y = pearson)) +
  geom_point(alpha = 0.3) +
  geom_hline(yintercept = 0, color = "red", linetype = "dashed") +
  geom_smooth(color = "blue") +
  labs(title = "Résidus de Pearson vs Valeurs ajustées",
       x = "Valeurs ajustées", y = "Résidus de Pearson")

# Sélection pas à pas (stepwise)
model_step <- stepAIC(model_gamma, direction = "both", trace = FALSE)
summary(model_step)

# Comparaison des modèles
anova(model_gamma, model_step, test = "Chisq")

# Prédictions sur l'échantillon test
predictions <- predict(model_step, newdata = sev_test, type = "response")

# Métriques d'évaluation
evaluate_model <- function(observed, predicted) {
  mae <- mean(abs(observed - predicted))
  rmse <- sqrt(mean((observed - predicted)^2))
  mape <- mean(abs((observed - predicted) / observed)) * 100
  
  # Pseudo R² (basé sur la déviance)
  null_dev <- model_step$null.deviance
  resid_dev <- model_step$deviance
  pseudo_r2 <- 1 - resid_dev / null_dev
  
  return(data.frame(
    MAE = mae,
    RMSE = rmse,
    MAPE = mape,
    Pseudo_R2 = pseudo_r2
  ))
}

evaluate_model(sev_test$Severity, predictions)


# Graphique observé vs prédit
ggplot(data.frame(observed = sev_test$Severity, predicted = predictions), 
       aes(x = observed, y = predicted)) +
  geom_point(alpha = 0.3) +
  geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed") +
  scale_x_log10() + scale_y_log10() +
  labs(title = "Observé vs Prédit (échelle log)",
       x = "Sévérité observée", y = "Sévérité prédite") +
  theme_minimal()



##### Modèle Tweedie


model_tweedie <- glm(
  log(Severity) ~ VehAge_classe + DrivAge_classe + BonusMalus + Density + 
    VehBrand + VehGas + Region + Area,
  
  family = tweedie(var.power = 1.5, link.power = 0), # log link
  data = sev_train
)

pred_tweedie <- predict(model_tweedie, sev_test, type = "response")

evaluate_model(sev_test$Severity,pred_tweedie)


### XGBOOST

library(xgboost)

# Vérifiez la taille
dim(sev_train)
object.size(sev_train)

# Identifiez les facteurs avec trop de niveaux
sapply(sev_train, function(x) if(is.factor(x)) nlevels(x) else 0)

# Affichez les colonnes suspectes
names(which(sapply(sev_train, nlevels) > 100))

sev_train_clean <- sev_train[, !names(sev_train) %in% c("Region", "IDpol","ClaimAmount")]
sev_test_clean <- sev_test[, !names(sev_test) %in% c("Region", "IDpol","ClaimAmount")]

# Matrices
X_train <- model.matrix(Severity ~ . -1, data = sev_train_clean)
X_test  <- model.matrix(Severity ~ . -1, data = sev_test_clean)

sapply(sev_train_clean, function(x) if(is.factor(x)) nlevels(x) else 0)

dtrain <- xgb.DMatrix(data = X_train, label = sev_train$Severity)
dtest  <- xgb.DMatrix(data = X_test, label = sev_test$Severity)

params <- list(
  objective = "reg:tweedie",
  tweedie_variance_power = 1.5,
  eval_metric = "rmse",
  eta = 0.05,
  max_depth = 6
)

model_xgb <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 200
)

pred_xgb <- predict(model_xgb, dtest)

rmse <- function(y, yhat) sqrt(mean((y - yhat)^2))
mae  <- function(y, yhat) mean(abs(y - yhat))

rmse(sev_test$Severity,pred_xgb)
mae(sev_test$Severity,pred_xgb)

### les variables importantes 
importance <- xgb.importance(model = model_xgb)
xgb.plot.importance(importance)

### shap



# SHAP values
shap_values <- shap.values(
  xgb_model = model_xgb,
  X_train = X_train
)

# Data pour plots
shap_long <- shap.prep(
  shap_contrib = shap_values$shap_score,
  X_train = X_train
)


shap.plot.summary(shap_long)


#### Modelisation de la frequence des sinistres 

moy <- mean(df_severity$ClaimNb)
variance <- var(df_severity$ClaimNb)

variance/moy

### entraitement avec l"algorithme quasi-  Poison

df_Claim <- df_Claim[, !names(df_Claim) %in% c("Region", "IDpol")]

model_qp <- glm(
  ClaimNb ~ .,
  family = quasipoisson(link = "log"),
  data = df_Claim
)

summary(model_qp)


| Split | Dataset | Classifier | Train Acc | CV Val Acc | Test Acc | Test F1 | Rank | Best Params |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 20/80 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.8855±0.0104 | 0.8665±0.0013 | 0.8687±0.0010 | 0.6952±0.0058 | 1.0 | `{"learning_rate": 0.1, "max_depth": 2, "n_estimators": 300, "subsample": 1.0}` |
| 20/80 | Adult (Census Income) | Random Forest | 0.9115±0.0043 | 0.8593±0.0007 | 0.8599±0.0005 | 0.6709±0.0061 | 2.0 | `{"max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 300}` |
| 20/80 | Adult (Census Income) | MLP (Neural Network) | 0.8623±0.0012 | 0.8539±0.0025 | 0.8532±0.0009 | 0.6620±0.0083 | 3.0 | `{"alpha": 0.0001, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.0003}` |
| 20/80 | Adult (Census Income) | SVM (RBF Kernel) | 0.8576±0.0026 | 0.8522±0.0006 | 0.8521±0.0030 | 0.6476±0.0143 | 4.0 | `{"C": 1.0, "gamma": 0.01}` |
| 20/80 | Adult (Census Income) | Logistic Regression | 0.8547±0.0019 | 0.8517±0.0022 | 0.8495±0.0010 | 0.6512±0.0036 | 5.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 20/80 | Adult (Census Income) | K-Nearest Neighbors | 0.9475±0.0909 | 0.8400±0.0009 | 0.8381±0.0022 | 0.6227±0.0109 | 6.0 | `{"n_neighbors": 31, "p": 2, "weights": "distance"}` |
| 20/80 | Student Performance | Random Forest | 0.9742±0.0448 | 0.8684±0.0234 | 0.8494±0.0022 | 0.9157±0.0012 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300}` |
| 20/80 | Student Performance | Logistic Regression | 0.8760±0.0280 | 0.8503±0.0046 | 0.8449±0.0078 | 0.9136±0.0058 | 2.0 | `{"C": 0.0001, "l1_ratio": 0.0}` |
| 20/80 | Student Performance | XGBoost (Boosted Trees) | 0.9328±0.0796 | 0.8711±0.0239 | 0.8397±0.0164 | 0.9098±0.0111 | 3.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 100, "subsample": 0.8}` |
| 20/80 | Student Performance | MLP (Neural Network) | 0.8811±0.0561 | 0.8501±0.0044 | 0.8391±0.0068 | 0.9115±0.0054 | 4.0 | `{"alpha": 1e-05, "hidden_layer_sizes": [128, 64, 32], "learning_rate_init": 0.001}` |
| 20/80 | Student Performance | SVM (RBF Kernel) | 0.9948±0.0090 | 0.8684±0.0131 | 0.8372±0.0109 | 0.9074±0.0070 | 5.0 | `{"C": 10.0, "gamma": "scale"}` |
| 20/80 | Student Performance | K-Nearest Neighbors | 0.9276±0.0699 | 0.8680±0.0131 | 0.8359±0.0080 | 0.9083±0.0059 | 6.0 | `{"n_neighbors": 3, "p": 2, "weights": "distance"}` |
| 20/80 | Wine Quality | Random Forest | 0.9967±0.0058 | 0.8512±0.0060 | 0.8448±0.0040 | 0.5063±0.0200 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 500}` |
| 20/80 | Wine Quality | K-Nearest Neighbors | 1.0000±0.0000 | 0.8455±0.0082 | 0.8419±0.0021 | 0.4802±0.0273 | 2.0 | `{"n_neighbors": 15, "p": 2, "weights": "distance"}` |
| 20/80 | Wine Quality | XGBoost (Boosted Trees) | 0.9977±0.0013 | 0.8509±0.0087 | 0.8358±0.0049 | 0.5191±0.0202 | 3.0 | `{"learning_rate": 0.01, "max_depth": 8, "n_estimators": 500, "subsample": 1.0}` |
| 20/80 | Wine Quality | SVM (RBF Kernel) | 0.9407±0.0829 | 0.8368±0.0034 | 0.8299±0.0060 | 0.3915±0.0442 | 4.0 | `{"C": 1.0, "gamma": 1.0}` |
| 20/80 | Wine Quality | MLP (Neural Network) | 0.8553±0.0306 | 0.8317±0.0078 | 0.8238±0.0067 | 0.4071±0.1087 | 5.0 | `{"alpha": 1e-05, "hidden_layer_sizes": [128, 64, 32], "learning_rate_init": 0.0003}` |
| 20/80 | Wine Quality | Logistic Regression | 0.8276±0.0034 | 0.8263±0.0043 | 0.8142±0.0049 | 0.2809±0.1199 | 6.0 | `{"C": 0.01, "l1_ratio": 0.0}` |
| 50/50 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.8871±0.0056 | 0.8722±0.0011 | 0.8735±0.0015 | 0.7109±0.0028 | 1.0 | `{"learning_rate": 0.05, "max_depth": 4, "n_estimators": 500, "subsample": 1.0}` |
| 50/50 | Adult (Census Income) | Random Forest | 0.8983±0.0170 | 0.8634±0.0005 | 0.8625±0.0017 | 0.6782±0.0092 | 2.0 | `{"max_features": 0.3, "min_samples_leaf": 5, "n_estimators": 500}` |
| 50/50 | Adult (Census Income) | MLP (Neural Network) | 0.8635±0.0039 | 0.8560±0.0006 | 0.8564±0.0020 | 0.6650±0.0125 | 3.0 | `{"alpha": 0.1, "hidden_layer_sizes": [64], "learning_rate_init": 0.001}` |
| 50/50 | Adult (Census Income) | SVM (RBF Kernel) | 0.8712±0.0061 | 0.8538±0.0044 | 0.8544±0.0012 | 0.6537±0.0019 | 4.0 | `{"C": 1.0, "gamma": "scale"}` |
| 50/50 | Adult (Census Income) | Logistic Regression | 0.8521±0.0014 | 0.8508±0.0018 | 0.8518±0.0007 | 0.6571±0.0020 | 5.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 50/50 | Adult (Census Income) | K-Nearest Neighbors | 0.8483±0.0031 | 0.8422±0.0010 | 0.8419±0.0026 | 0.6369±0.0081 | 6.0 | `{"n_neighbors": 31, "p": 2, "weights": "uniform"}` |
| 50/50 | Student Performance | Random Forest | 0.9671±0.0398 | 0.8704±0.0054 | 0.8451±0.0094 | 0.9127±0.0046 | 1.0 | `{"max_features": 0.3, "min_samples_leaf": 2, "n_estimators": 500}` |
| 50/50 | Student Performance | SVM (RBF Kernel) | 0.9465±0.0472 | 0.8622±0.0099 | 0.8441±0.0047 | 0.9135±0.0035 | 2.0 | `{"C": 1.0, "gamma": "scale"}` |
| 50/50 | Student Performance | XGBoost (Boosted Trees) | 0.9702±0.0464 | 0.8704±0.0092 | 0.8431±0.0092 | 0.9112±0.0047 | 3.0 | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 100, "subsample": 1.0}` |
| 50/50 | Student Performance | MLP (Neural Network) | 0.8735±0.0294 | 0.8612±0.0083 | 0.8359±0.0108 | 0.9094±0.0076 | 4.5 | `{"alpha": 0.1, "hidden_layer_sizes": [128, 64], "learning_rate_init": 0.001}` |
| 50/50 | Student Performance | K-Nearest Neighbors | 0.9249±0.0713 | 0.8652±0.0129 | 0.8359±0.0077 | 0.9088±0.0059 | 4.5 | `{"n_neighbors": 3, "p": 2, "weights": "uniform"}` |
| 50/50 | Student Performance | Logistic Regression | 0.8879±0.0078 | 0.8673±0.0031 | 0.8297±0.0124 | 0.9029±0.0058 | 6.0 | `{"C": 1.0, "l1_ratio": 1.0}` |
| 50/50 | Wine Quality | Random Forest | 1.0000±0.0000 | 0.8715±0.0015 | 0.8703±0.0012 | 0.6101±0.0044 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300}` |
| 50/50 | Wine Quality | K-Nearest Neighbors | 1.0000±0.0000 | 0.8665±0.0028 | 0.8655±0.0029 | 0.5811±0.0232 | 2.0 | `{"n_neighbors": 61, "p": 1, "weights": "distance"}` |
| 50/50 | Wine Quality | XGBoost (Boosted Trees) | 1.0000±0.0000 | 0.8711±0.0012 | 0.8651±0.0039 | 0.6110±0.0145 | 3.0 | `{"learning_rate": 0.05, "max_depth": 8, "n_estimators": 300, "subsample": 0.8}` |
| 50/50 | Wine Quality | SVM (RBF Kernel) | 0.9871±0.0221 | 0.8539±0.0057 | 0.8527±0.0069 | 0.5443±0.0464 | 4.0 | `{"C": 1.0, "gamma": 1.0}` |
| 50/50 | Wine Quality | MLP (Neural Network) | 0.8744±0.0529 | 0.8342±0.0061 | 0.8307±0.0109 | 0.4526±0.1001 | 5.0 | `{"alpha": 0.01, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 50/50 | Wine Quality | Logistic Regression | 0.8175±0.0009 | 0.8180±0.0016 | 0.8170±0.0020 | 0.2718±0.0031 | 6.0 | `{"C": 0.01, "l1_ratio": 0.0}` |
| 80/20 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.8834±0.0036 | 0.8743±0.0001 | 0.8770±0.0010 | 0.7205±0.0019 | 1.0 | `{"learning_rate": 0.3, "max_depth": 2, "n_estimators": 500, "subsample": 1.0}` |
| 80/20 | Adult (Census Income) | Random Forest | 0.9041±0.0012 | 0.8648±0.0007 | 0.8666±0.0010 | 0.6902±0.0008 | 2.0 | `{"max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 300}` |
| 80/20 | Adult (Census Income) | MLP (Neural Network) | 0.8648±0.0033 | 0.8572±0.0006 | 0.8591±0.0004 | 0.6767±0.0074 | 3.0 | `{"alpha": 0.0001, "hidden_layer_sizes": [128, 64], "learning_rate_init": 0.0003}` |
| 80/20 | Adult (Census Income) | SVM (RBF Kernel) | 0.8678±0.0067 | 0.8535±0.0014 | 0.8544±0.0010 | 0.6532±0.0045 | 4.0 | `{"C": 1.0, "gamma": "scale"}` |
| 80/20 | Adult (Census Income) | Logistic Regression | 0.8527±0.0008 | 0.8513±0.0005 | 0.8535±0.0018 | 0.6624±0.0040 | 5.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 80/20 | Adult (Census Income) | K-Nearest Neighbors | 0.9516±0.0837 | 0.8429±0.0006 | 0.8455±0.0010 | 0.6512±0.0005 | 6.0 | `{"n_neighbors": 61, "p": 2, "weights": "distance"}` |
| 80/20 | Student Performance | XGBoost (Boosted Trees) | 0.9383±0.0502 | 0.8671±0.0158 | 0.8513±0.0270 | 0.9159±0.0153 | 1.5 | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 100, "subsample": 1.0}` |
| 80/20 | Student Performance | MLP (Neural Network) | 0.8613±0.0139 | 0.8542±0.0109 | 0.8513±0.0160 | 0.9186±0.0076 | 1.5 | `{"alpha": 1e-05, "hidden_layer_sizes": [128, 64, 32], "learning_rate_init": 0.001}` |
| 80/20 | Student Performance | Random Forest | 0.9531±0.0290 | 0.8651±0.0176 | 0.8308±0.0468 | 0.9034±0.0291 | 3.5 | `{"max_features": 0.3, "min_samples_leaf": 2, "n_estimators": 100}` |
| 80/20 | Student Performance | Logistic Regression | 0.8715±0.0128 | 0.8626±0.0055 | 0.8308±0.0204 | 0.9045±0.0125 | 3.5 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 80/20 | Student Performance | SVM (RBF Kernel) | 0.9165±0.0362 | 0.8632±0.0038 | 0.8256±0.0222 | 0.9015±0.0145 | 5.0 | `{"C": 1.0, "gamma": "scale"}` |
| 80/20 | Student Performance | K-Nearest Neighbors | 1.0000±0.0000 | 0.8581±0.0011 | 0.8231±0.0277 | 0.9010±0.0178 | 6.0 | `{"n_neighbors": 9, "p": 2, "weights": "distance"}` |
| 80/20 | Wine Quality | Random Forest | 0.9999±0.0001 | 0.8835±0.0022 | 0.8869±0.0041 | 0.6692±0.0102 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300}` |
| 80/20 | Wine Quality | XGBoost (Boosted Trees) | 0.9992±0.0007 | 0.8804±0.0033 | 0.8828±0.0031 | 0.6706±0.0045 | 2.0 | `{"learning_rate": 0.05, "max_depth": 8, "n_estimators": 300, "subsample": 0.8}` |
| 80/20 | Wine Quality | K-Nearest Neighbors | 1.0000±0.0000 | 0.8760±0.0023 | 0.8772±0.0056 | 0.6491±0.0079 | 3.0 | `{"n_neighbors": 31, "p": 1, "weights": "distance"}` |
| 80/20 | Wine Quality | SVM (RBF Kernel) | 0.9847±0.0248 | 0.8702±0.0078 | 0.8718±0.0029 | 0.6270±0.0444 | 4.0 | `{"C": 1.0, "gamma": 1.0}` |
| 80/20 | Wine Quality | MLP (Neural Network) | 0.9412±0.0678 | 0.8489±0.0037 | 0.8464±0.0129 | 0.5657±0.0823 | 5.0 | `{"alpha": 0.001, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 80/20 | Wine Quality | Logistic Regression | 0.8197±0.0010 | 0.8195±0.0015 | 0.8200±0.0055 | 0.3688±0.0120 | 6.0 | `{"C": 0.1, "l1_ratio": 0.0}` |

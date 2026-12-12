| Split | Dataset | Classifier | Train Acc | CV Val Acc | Test Acc | Test F1 | Rank | Best Params |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 20/80 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.9373±0.0525 | 0.8547±0.0058 | 0.8320±0.0103 | 0.6029±0.0143 | 1.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 300, "subsample": 0.8}` |
| 20/80 | Adult (Census Income) | SVM (RBF Kernel) | 0.8907±0.0081 | 0.8540±0.0144 | 0.8310±0.0095 | 0.6014±0.0201 | 2.5 | `{"C": 100.0, "gamma": 0.001}` |
| 20/80 | Adult (Census Income) | Logistic Regression | 0.8827±0.0242 | 0.8547±0.0058 | 0.8310±0.0069 | 0.5996±0.0136 | 2.5 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 20/80 | Adult (Census Income) | Random Forest | 1.0000±0.0000 | 0.8533±0.0042 | 0.8273±0.0144 | 0.6058±0.0237 | 4.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 100}` |
| 20/80 | Adult (Census Income) | MLP (Neural Network) | 0.8700±0.0144 | 0.8533±0.0070 | 0.8207±0.0160 | 0.5263±0.0938 | 5.0 | `{"alpha": 0.1, "hidden_layer_sizes": [128, 64], "learning_rate_init": 0.001}` |
| 20/80 | Adult (Census Income) | K-Nearest Neighbors | 1.0000±0.0000 | 0.8340±0.0106 | 0.8165±0.0108 | 0.5534±0.0034 | 6.0 | `{"n_neighbors": 61, "p": 1, "weights": "distance"}` |
| 20/80 | Student Performance | Logistic Regression | 0.8811±0.0350 | 0.8527±0.0078 | 0.8487±0.0029 | 0.9166±0.0005 | 1.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 20/80 | Student Performance | Random Forest | 1.0000±0.0000 | 0.8605±0.0134 | 0.8474±0.0048 | 0.9152±0.0049 | 2.0 | `{"max_features": "log2", "min_samples_leaf": 1, "n_estimators": 300}` |
| 20/80 | Student Performance | XGBoost (Boosted Trees) | 0.8760±0.0537 | 0.8527±0.0134 | 0.8468±0.0011 | 0.9159±0.0014 | 3.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 100, "subsample": 0.8}` |
| 20/80 | Student Performance | MLP (Neural Network) | 0.8424±0.0045 | 0.8424±0.0045 | 0.8423±0.0067 | 0.9143±0.0042 | 4.0 | `{"alpha": 1e-05, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 20/80 | Student Performance | K-Nearest Neighbors | 0.9096±0.0784 | 0.8527±0.0134 | 0.8410±0.0157 | 0.9114±0.0117 | 5.0 | `{"n_neighbors": 9, "p": 1, "weights": "uniform"}` |
| 20/80 | Student Performance | SVM (RBF Kernel) | 0.9483±0.0895 | 0.8605±0.0134 | 0.8397±0.0068 | 0.9109±0.0053 | 6.0 | `{"C": 100.0, "gamma": "scale"}` |
| 20/80 | Wine Quality | SVM (RBF Kernel) | 0.9620±0.0000 | 0.9620±0.0000 | 0.9620±0.0000 | 0.9806±0.0000 | 1.5 | `{"C": 0.01, "gamma": "scale"}` |
| 20/80 | Wine Quality | MLP (Neural Network) | 0.9613±0.0012 | 0.9613±0.0012 | 0.9620±0.0000 | 0.9806±0.0000 | 1.5 | `{"alpha": 1e-05, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 20/80 | Wine Quality | K-Nearest Neighbors | 0.9640±0.0035 | 0.9627±0.0012 | 0.9618±0.0003 | 0.9805±0.0002 | 3.0 | `{"n_neighbors": 9, "p": 1, "weights": "uniform"}` |
| 20/80 | Wine Quality | XGBoost (Boosted Trees) | 0.9780±0.0060 | 0.9653±0.0023 | 0.9617±0.0008 | 0.9804±0.0004 | 4.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 500, "subsample": 0.8}` |
| 20/80 | Wine Quality | Random Forest | 1.0000±0.0000 | 0.9640±0.0020 | 0.9598±0.0028 | 0.9795±0.0014 | 5.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 100}` |
| 20/80 | Wine Quality | Logistic Regression | 0.9653±0.0058 | 0.9633±0.0023 | 0.9595±0.0043 | 0.9793±0.0023 | 6.0 | `{"C": 0.0001, "l1_ratio": 0.0}` |
| 50/50 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.8944±0.0016 | 0.8459±0.0020 | 0.8552±0.0058 | 0.6599±0.0151 | 1.0 | `{"learning_rate": 0.01, "max_depth": 4, "n_estimators": 500, "subsample": 0.8}` |
| 50/50 | Adult (Census Income) | Logistic Regression | 0.8512±0.0055 | 0.8381±0.0058 | 0.8459±0.0114 | 0.6296±0.0259 | 2.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 50/50 | Adult (Census Income) | SVM (RBF Kernel) | 0.8669±0.0081 | 0.8405±0.0072 | 0.8456±0.0076 | 0.6311±0.0151 | 3.0 | `{"C": 100.0, "gamma": 0.001}` |
| 50/50 | Adult (Census Income) | Random Forest | 1.0000±0.0000 | 0.8379±0.0044 | 0.8443±0.0115 | 0.6411±0.0287 | 4.0 | `{"max_features": "log2", "min_samples_leaf": 1, "n_estimators": 300}` |
| 50/50 | Adult (Census Income) | MLP (Neural Network) | 0.8725±0.0501 | 0.8386±0.0038 | 0.8357±0.0149 | 0.6360±0.0160 | 5.0 | `{"alpha": 1e-05, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 50/50 | Adult (Census Income) | K-Nearest Neighbors | 0.9483±0.0896 | 0.8259±0.0061 | 0.8283±0.0178 | 0.5830±0.0336 | 6.0 | `{"n_neighbors": 61, "p": 1, "weights": "distance"}` |
| 50/50 | Student Performance | Random Forest | 1.0000±0.0000 | 0.8652±0.0036 | 0.8503±0.0094 | 0.9158±0.0040 | 1.0 | `{"max_features": "log2", "min_samples_leaf": 1, "n_estimators": 300}` |
| 50/50 | Student Performance | MLP (Neural Network) | 0.8519±0.0107 | 0.8508±0.0018 | 0.8462±0.0000 | 0.9163±0.0007 | 2.0 | `{"alpha": 1e-05, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 50/50 | Student Performance | K-Nearest Neighbors | 0.8683±0.0128 | 0.8549±0.0053 | 0.8451±0.0018 | 0.9152±0.0011 | 3.0 | `{"n_neighbors": 9, "p": 1, "weights": "uniform"}` |
| 50/50 | Student Performance | XGBoost (Boosted Trees) | 0.9578±0.0304 | 0.8591±0.0047 | 0.8441±0.0116 | 0.9120±0.0059 | 4.0 | `{"learning_rate": 0.01, "max_depth": 4, "n_estimators": 500, "subsample": 0.8}` |
| 50/50 | Student Performance | Logistic Regression | 0.8735±0.0062 | 0.8580±0.0031 | 0.8390±0.0218 | 0.9104±0.0128 | 5.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 50/50 | Student Performance | SVM (RBF Kernel) | 0.9516±0.0419 | 0.8621±0.0125 | 0.8379±0.0116 | 0.9097±0.0077 | 6.0 | `{"C": 1.0, "gamma": "scale"}` |
| 50/50 | Wine Quality | Random Forest | 1.0000±0.0000 | 0.9616±0.0029 | 0.9624±0.0008 | 0.9808±0.0004 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 100}` |
| 50/50 | Wine Quality | XGBoost (Boosted Trees) | 0.9621±0.0005 | 0.9621±0.0005 | 0.9619±0.0005 | 0.9806±0.0002 | 4.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 100, "subsample": 0.8}` |
| 50/50 | Wine Quality | SVM (RBF Kernel) | 0.9621±0.0005 | 0.9621±0.0005 | 0.9619±0.0005 | 0.9806±0.0002 | 4.0 | `{"C": 0.01, "gamma": "scale"}` |
| 50/50 | Wine Quality | MLP (Neural Network) | 0.9621±0.0005 | 0.9621±0.0005 | 0.9619±0.0005 | 0.9806±0.0002 | 4.0 | `{"alpha": 1e-05, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 50/50 | Wine Quality | K-Nearest Neighbors | 0.9619±0.0005 | 0.9621±0.0005 | 0.9619±0.0005 | 0.9806±0.0002 | 4.0 | `{"n_neighbors": 9, "p": 1, "weights": "uniform"}` |
| 50/50 | Wine Quality | Logistic Regression | 0.9621±0.0005 | 0.9621±0.0005 | 0.9619±0.0005 | 0.9806±0.0002 | 4.0 | `{"C": 0.0001, "l1_ratio": 0.0}` |
| 80/20 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.8818±0.0040 | 0.8500±0.0043 | 0.8700±0.0144 | 0.6867±0.0358 | 1.0 | `{"learning_rate": 0.01, "max_depth": 4, "n_estimators": 500, "subsample": 0.8}` |
| 80/20 | Adult (Census Income) | Random Forest | 0.9998±0.0003 | 0.8392±0.0039 | 0.8627±0.0242 | 0.6904±0.0548 | 2.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 500}` |
| 80/20 | Adult (Census Income) | SVM (RBF Kernel) | 0.8560±0.0028 | 0.8368±0.0055 | 0.8593±0.0181 | 0.6688±0.0417 | 3.0 | `{"C": 100.0, "gamma": 0.001}` |
| 80/20 | Adult (Census Income) | Logistic Regression | 0.8478±0.0006 | 0.8415±0.0028 | 0.8580±0.0191 | 0.6627±0.0373 | 4.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 80/20 | Adult (Census Income) | MLP (Neural Network) | 0.8602±0.0179 | 0.8383±0.0063 | 0.8520±0.0209 | 0.6591±0.0657 | 5.0 | `{"alpha": 1e-05, "hidden_layer_sizes": [128, 64], "learning_rate_init": 0.001}` |
| 80/20 | Adult (Census Income) | K-Nearest Neighbors | 0.9455±0.0940 | 0.8258±0.0070 | 0.8380±0.0171 | 0.6091±0.0325 | 6.0 | `{"n_neighbors": 61, "p": 1, "weights": "distance"}` |
| 80/20 | Student Performance | XGBoost (Boosted Trees) | 0.8940±0.0033 | 0.8548±0.0029 | 0.8462±0.0335 | 0.9128±0.0209 | 1.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 300, "subsample": 0.8}` |
| 80/20 | Student Performance | Logistic Regression | 0.8632±0.0067 | 0.8587±0.0040 | 0.8436±0.0178 | 0.9135±0.0098 | 2.0 | `{"C": 0.1, "l1_ratio": 1.0}` |
| 80/20 | Student Performance | SVM (RBF Kernel) | 0.9088±0.0241 | 0.8548±0.0029 | 0.8359±0.0044 | 0.9083±0.0031 | 3.5 | `{"C": 1.0, "gamma": "scale"}` |
| 80/20 | Student Performance | MLP (Neural Network) | 0.8683±0.0222 | 0.8516±0.0039 | 0.8359±0.0235 | 0.9091±0.0133 | 3.5 | `{"alpha": 0.001, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 80/20 | Student Performance | Random Forest | 1.0000±0.0000 | 0.8587±0.0059 | 0.8256±0.0424 | 0.9013±0.0283 | 5.0 | `{"max_features": "log2", "min_samples_leaf": 1, "n_estimators": 100}` |
| 80/20 | Student Performance | K-Nearest Neighbors | 0.9037±0.0840 | 0.8510±0.0048 | 0.8179±0.0489 | 0.8981±0.0321 | 6.0 | `{"n_neighbors": 1, "p": 1, "weights": "uniform"}` |
| 80/20 | Wine Quality | Random Forest | 1.0000±0.0000 | 0.9617±0.0010 | 0.9647±0.0012 | 0.9820±0.0006 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 100}` |
| 80/20 | Wine Quality | K-Nearest Neighbors | 0.9630±0.0013 | 0.9622±0.0003 | 0.9627±0.0012 | 0.9810±0.0006 | 2.0 | `{"n_neighbors": 9, "p": 1, "weights": "uniform"}` |
| 80/20 | Wine Quality | SVM (RBF Kernel) | 0.9620±0.0000 | 0.9620±0.0000 | 0.9620±0.0000 | 0.9806±0.0000 | 4.0 | `{"C": 0.01, "gamma": "scale"}` |
| 80/20 | Wine Quality | MLP (Neural Network) | 0.9625±0.0009 | 0.9620±0.0000 | 0.9620±0.0000 | 0.9806±0.0000 | 4.0 | `{"alpha": 1e-05, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 80/20 | Wine Quality | Logistic Regression | 0.9620±0.0000 | 0.9620±0.0000 | 0.9620±0.0000 | 0.9806±0.0000 | 4.0 | `{"C": 0.0001, "l1_ratio": 0.0}` |
| 80/20 | Wine Quality | XGBoost (Boosted Trees) | 0.9660±0.0057 | 0.9625±0.0005 | 0.9613±0.0012 | 0.9803±0.0006 | 6.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 100, "subsample": 0.8}` |

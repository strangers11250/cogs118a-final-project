| Split | Dataset | Classifier | Train Acc | CV Val Acc | Test Acc | Test F1 | Rank | Best Params |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 20/80 | Adult (Census Income) | Random Forest | 0.9087±0.0071 | 0.8140±0.0128 | 0.8141±0.0051 | 0.8209±0.0091 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 100}` |
| 20/80 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.8987±0.0127 | 0.8233±0.0055 | 0.8127±0.0083 | 0.8177±0.0145 | 2.0 | `{"learning_rate": 0.1, "max_depth": 4, "n_estimators": 100, "subsample": 0.8}` |
| 20/80 | Adult (Census Income) | SVM (RBF Kernel) | 0.8613±0.0221 | 0.8100±0.0060 | 0.8088±0.0042 | 0.8182±0.0088 | 3.0 | `{"C": 1.0, "gamma": "scale"}` |
| 20/80 | Adult (Census Income) | Logistic Regression | 0.8247±0.0038 | 0.8100±0.0118 | 0.8068±0.0076 | 0.8122±0.0112 | 4.0 | `{"C": 0.1, "l1_ratio": 1.0}` |
| 20/80 | Adult (Census Income) | MLP (Neural Network) | 0.8473±0.0405 | 0.8077±0.0057 | 0.8027±0.0143 | 0.8079±0.0165 | 5.0 | `{"alpha": 0.0001, "hidden_layer_sizes": [64], "learning_rate_init": 0.001}` |
| 20/80 | Adult (Census Income) | K-Nearest Neighbors | 1.0000±0.0000 | 0.7923±0.0103 | 0.7841±0.0065 | 0.7952±0.0160 | 6.0 | `{"n_neighbors": 15, "p": 1, "weights": "distance"}` |
| 20/80 | Student Performance | Random Forest | 0.9944±0.0096 | 0.7361±0.0293 | 0.7241±0.0055 | 0.7433±0.0076 | 1.0 | `{"max_features": "log2", "min_samples_leaf": 2, "n_estimators": 500}` |
| 20/80 | Student Performance | Logistic Regression | 0.8278±0.0210 | 0.7472±0.0411 | 0.7130±0.0156 | 0.7304±0.0120 | 2.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 20/80 | Student Performance | XGBoost (Boosted Trees) | 0.9250±0.0712 | 0.7056±0.0192 | 0.7075±0.0220 | 0.7283±0.0265 | 3.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 300, "subsample": 0.8}` |
| 20/80 | Student Performance | SVM (RBF Kernel) | 0.9222±0.0792 | 0.7806±0.0127 | 0.6909±0.0170 | 0.7152±0.0206 | 4.0 | `{"C": 1.0, "gamma": "scale"}` |
| 20/80 | Student Performance | MLP (Neural Network) | 0.7778±0.0315 | 0.7167±0.0083 | 0.6674±0.0333 | 0.6720±0.0556 | 5.0 | `{"alpha": 0.001, "hidden_layer_sizes": [64], "learning_rate_init": 0.001}` |
| 20/80 | Student Performance | K-Nearest Neighbors | 0.7278±0.0210 | 0.7083±0.0441 | 0.6618±0.0170 | 0.7183±0.0171 | 6.0 | `{"n_neighbors": 31, "p": 2, "weights": "uniform"}` |
| 20/80 | Wine Quality | Random Forest | 0.9654±0.0448 | 0.7660±0.0018 | 0.7479±0.0061 | 0.7457±0.0027 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 500}` |
| 20/80 | Wine Quality | MLP (Neural Network) | 0.7996±0.0101 | 0.7513±0.0084 | 0.7441±0.0070 | 0.7436±0.0053 | 2.0 | `{"alpha": 0.001, "hidden_layer_sizes": [128, 64, 32], "learning_rate_init": 0.001}` |
| 20/80 | Wine Quality | XGBoost (Boosted Trees) | 0.9419±0.0683 | 0.7594±0.0044 | 0.7433±0.0077 | 0.7415±0.0019 | 3.0 | `{"learning_rate": 0.01, "max_depth": 6, "n_estimators": 500, "subsample": 0.8}` |
| 20/80 | Wine Quality | K-Nearest Neighbors | 1.0000±0.0000 | 0.7534±0.0055 | 0.7376±0.0089 | 0.7354±0.0063 | 4.0 | `{"n_neighbors": 15, "p": 1, "weights": "distance"}` |
| 20/80 | Wine Quality | SVM (RBF Kernel) | 0.8513±0.0394 | 0.7524±0.0046 | 0.7345±0.0055 | 0.7342±0.0100 | 5.0 | `{"C": 10.0, "gamma": "scale"}` |
| 20/80 | Wine Quality | Logistic Regression | 0.7303±0.0144 | 0.7227±0.0123 | 0.7242±0.0014 | 0.7196±0.0025 | 6.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 50/50 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.8955±0.0542 | 0.8297±0.0098 | 0.8283±0.0041 | 0.8346±0.0027 | 1.0 | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 300, "subsample": 0.8}` |
| 50/50 | Adult (Census Income) | MLP (Neural Network) | 0.8451±0.0132 | 0.8129±0.0072 | 0.8208±0.0060 | 0.8292±0.0052 | 2.0 | `{"alpha": 0.01, "hidden_layer_sizes": [128, 64], "learning_rate_init": 0.001}` |
| 50/50 | Adult (Census Income) | Logistic Regression | 0.8212±0.0053 | 0.8127±0.0047 | 0.8207±0.0081 | 0.8276±0.0073 | 3.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 50/50 | Adult (Census Income) | SVM (RBF Kernel) | 0.8599±0.0074 | 0.8121±0.0049 | 0.8187±0.0069 | 0.8286±0.0056 | 4.0 | `{"C": 1.0, "gamma": 0.1}` |
| 50/50 | Adult (Census Income) | Random Forest | 0.9248±0.0651 | 0.8217±0.0121 | 0.8184±0.0074 | 0.8258±0.0086 | 5.0 | `{"max_features": 0.3, "min_samples_leaf": 5, "n_estimators": 300}` |
| 50/50 | Adult (Census Income) | K-Nearest Neighbors | 0.8183±0.0139 | 0.7963±0.0109 | 0.7932±0.0066 | 0.8063±0.0050 | 6.0 | `{"n_neighbors": 15, "p": 2, "weights": "uniform"}` |
| 50/50 | Student Performance | Random Forest | 0.9524±0.0537 | 0.7364±0.0101 | 0.7464±0.0183 | 0.7548±0.0212 | 1.0 | `{"max_features": "log2", "min_samples_leaf": 2, "n_estimators": 500}` |
| 50/50 | Student Performance | MLP (Neural Network) | 0.7752±0.0153 | 0.7242±0.0175 | 0.7375±0.0066 | 0.7539±0.0016 | 2.0 | `{"alpha": 0.1, "hidden_layer_sizes": [128, 64, 32], "learning_rate_init": 0.0003}` |
| 50/50 | Student Performance | Logistic Regression | 0.7841±0.0230 | 0.7319±0.0070 | 0.7353±0.0333 | 0.7412±0.0292 | 3.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 50/50 | Student Performance | SVM (RBF Kernel) | 0.8140±0.0735 | 0.7385±0.0084 | 0.7320±0.0355 | 0.7351±0.0365 | 4.0 | `{"C": 0.1, "gamma": "scale"}` |
| 50/50 | Student Performance | XGBoost (Boosted Trees) | 0.9402±0.1036 | 0.7374±0.0145 | 0.7121±0.0134 | 0.7189±0.0271 | 5.0 | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 100, "subsample": 0.8}` |
| 50/50 | Student Performance | K-Nearest Neighbors | 0.7209±0.0251 | 0.6964±0.0158 | 0.6766±0.0183 | 0.7325±0.0160 | 6.0 | `{"n_neighbors": 31, "p": 2, "weights": "uniform"}` |
| 50/50 | Wine Quality | Random Forest | 0.9952±0.0048 | 0.7767±0.0049 | 0.7893±0.0089 | 0.7857±0.0090 | 1.0 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300}` |
| 50/50 | Wine Quality | K-Nearest Neighbors | 1.0000±0.0000 | 0.7668±0.0033 | 0.7820±0.0053 | 0.7794±0.0084 | 2.0 | `{"n_neighbors": 31, "p": 1, "weights": "distance"}` |
| 50/50 | Wine Quality | XGBoost (Boosted Trees) | 0.9793±0.0266 | 0.7785±0.0066 | 0.7747±0.0096 | 0.7709±0.0095 | 3.0 | `{"learning_rate": 0.05, "max_depth": 4, "n_estimators": 500, "subsample": 0.8}` |
| 50/50 | Wine Quality | SVM (RBF Kernel) | 0.8602±0.0929 | 0.7518±0.0051 | 0.7581±0.0093 | 0.7532±0.0060 | 4.0 | `{"C": 1.0, "gamma": 1.0}` |
| 50/50 | Wine Quality | MLP (Neural Network) | 0.7682±0.0104 | 0.7581±0.0055 | 0.7552±0.0050 | 0.7532±0.0096 | 5.0 | `{"alpha": 0.1, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 50/50 | Wine Quality | Logistic Regression | 0.7306±0.0084 | 0.7286±0.0102 | 0.7329±0.0068 | 0.7291±0.0091 | 6.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 80/20 | Adult (Census Income) | XGBoost (Boosted Trees) | 0.8777±0.0146 | 0.8342±0.0048 | 0.8333±0.0107 | 0.8383±0.0127 | 1.0 | `{"learning_rate": 0.05, "max_depth": 6, "n_estimators": 100, "subsample": 0.8}` |
| 80/20 | Adult (Census Income) | Random Forest | 0.8931±0.0108 | 0.8260±0.0035 | 0.8217±0.0074 | 0.8273±0.0090 | 2.0 | `{"max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 100}` |
| 80/20 | Adult (Census Income) | MLP (Neural Network) | 0.8505±0.0218 | 0.8207±0.0057 | 0.8150±0.0035 | 0.8210±0.0050 | 3.0 | `{"alpha": 0.1, "hidden_layer_sizes": [128, 64], "learning_rate_init": 0.001}` |
| 80/20 | Adult (Census Income) | Logistic Regression | 0.8226±0.0053 | 0.8168±0.0015 | 0.8130±0.0131 | 0.8189±0.0143 | 4.0 | `{"C": 0.1, "l1_ratio": 0.0}` |
| 80/20 | Adult (Census Income) | SVM (RBF Kernel) | 0.8510±0.0227 | 0.8197±0.0046 | 0.8087±0.0118 | 0.8183±0.0116 | 5.0 | `{"C": 1.0, "gamma": "scale"}` |
| 80/20 | Adult (Census Income) | K-Nearest Neighbors | 1.0000±0.0000 | 0.8016±0.0029 | 0.7920±0.0046 | 0.8051±0.0029 | 6.0 | `{"n_neighbors": 15, "p": 2, "weights": "distance"}` |
| 80/20 | Student Performance | MLP (Neural Network) | 0.7685±0.0079 | 0.7332±0.0023 | 0.7273±0.0083 | 0.7325±0.0311 | 1.0 | `{"alpha": 0.001, "hidden_layer_sizes": [256, 128, 64], "learning_rate_init": 0.001}` |
| 80/20 | Student Performance | SVM (RBF Kernel) | 0.8503±0.1035 | 0.7449±0.0115 | 0.7218±0.0172 | 0.7351±0.0104 | 2.0 | `{"C": 100.0, "gamma": 0.001}` |
| 80/20 | Student Performance | Random Forest | 0.9217±0.0481 | 0.7415±0.0105 | 0.7080±0.0191 | 0.7302±0.0285 | 3.0 | `{"max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 500}` |
| 80/20 | Student Performance | XGBoost (Boosted Trees) | 0.8198±0.0394 | 0.7463±0.0083 | 0.7080±0.0126 | 0.7295±0.0100 | 4.0 | `{"learning_rate": 0.01, "max_depth": 2, "n_estimators": 500, "subsample": 0.8}` |
| 80/20 | Student Performance | Logistic Regression | 0.7672±0.0191 | 0.7450±0.0099 | 0.6970±0.0239 | 0.7150±0.0207 | 5.0 | `{"C": 0.0001, "l1_ratio": 0.0}` |
| 80/20 | Student Performance | K-Nearest Neighbors | 0.8323±0.1477 | 0.7026±0.0043 | 0.6501±0.0266 | 0.7010±0.0231 | 6.0 | `{"n_neighbors": 31, "p": 2, "weights": "distance"}` |
| 80/20 | Wine Quality | Random Forest | 0.9965±0.0061 | 0.7987±0.0060 | 0.7966±0.0152 | 0.7937±0.0183 | 1.5 | `{"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300}` |
| 80/20 | Wine Quality | K-Nearest Neighbors | 1.0000±0.0000 | 0.7885±0.0077 | 0.7966±0.0147 | 0.7942±0.0156 | 1.5 | `{"n_neighbors": 31, "p": 1, "weights": "distance"}` |
| 80/20 | Wine Quality | XGBoost (Boosted Trees) | 0.9817±0.0276 | 0.7910±0.0048 | 0.7876±0.0156 | 0.7834±0.0201 | 3.0 | `{"learning_rate": 0.05, "max_depth": 8, "n_estimators": 300, "subsample": 0.8}` |
| 80/20 | Wine Quality | SVM (RBF Kernel) | 0.9454±0.0019 | 0.7701±0.0062 | 0.7673±0.0096 | 0.7575±0.0135 | 4.0 | `{"C": 1.0, "gamma": 1.0}` |
| 80/20 | Wine Quality | MLP (Neural Network) | 0.8395±0.0567 | 0.7674±0.0042 | 0.7600±0.0058 | 0.7540±0.0034 | 5.0 | `{"alpha": 0.001, "hidden_layer_sizes": [128, 64], "learning_rate_init": 0.001}` |
| 80/20 | Wine Quality | Logistic Regression | 0.7325±0.0031 | 0.7317±0.0039 | 0.7278±0.0247 | 0.7269±0.0255 | 6.0 | `{"C": 0.1, "l1_ratio": 1.0}` |

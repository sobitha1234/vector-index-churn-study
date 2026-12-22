# Per-query retrieval failures in graph-based vector indexes under data churn

Code and results for the paper of the same title by Daksh Agarwal and S. Sobitha Ahila.

Data: SIFT-128 and Fashion-MNIST from ANN-Benchmarks (https://ann-benchmarks.com). The files are not stored here.

Install: `pip install -r requirements.txt`. The notebooks were written for Google Colab.

| Paper item | Code | Results |
|---|---|---|
| Table 1, Figure 1 (static control, 50K) | code/01 | results/sift50k_seed_results.csv, sift50k_statistical_comparisons.csv |
| Unseen-vector table | code/05 | results/unseen_results.csv |
| 200K static control | code/03 | saved notebook output |
| AUC table, Figure 2 | code/01 | results/sift50k_auc_*.csv |
| Effort policies table, Figure 3 | code/02 | saved notebook output |
| Fashion-MNIST | code/04 | saved notebook output |

Figures: run `python make_figures.py` inside `code/`. Figure 3 values are typed in from the output of code/02.

Index construction is multithreaded, so repeated runs can differ slightly.

# Algorithm 1: DG-FL Training Procedure

Input: global rounds `R`, clients `K`, client fraction `q`, local epochs `E`, balanced features per class `M`, server epochs `S`, gradient-matching epochs `T_m`, classifier-recalibration epochs `T_c`.

1. Initialize the global model and the class-balanced feature set.
2. For each communication round `r = 1, ..., R`:
   1. The server samples active clients according to `q`.
   2. The server sends the current global model to each active client.
   3. Each active client trains the local model for its assigned local epochs.
   4. For DG-FL, each active client also computes class-wise classifier gradients from its local data.
   5. Clients upload local model parameters; DG-FL clients additionally upload class-wise gradients.
   6. The server aggregates local model parameters using FedAvg.
   7. For DG-FL, repeat server optimization for `S` epochs:
      1. Optimize the balanced features by matching their classifier gradients to the aggregated real class-wise gradients.
      2. Recalibrate the global classifier by cross-entropy on the optimized balanced features.
   8. Evaluate the current global model on the validation set and keep the best checkpoint.
3. Evaluate the best checkpoint on the test set.

Output: test Accuracy, Macro-F1, Macro-recall, Minority-class recall, per-class recall, confusion matrix, communication cost, local training time, and server optimization overhead.

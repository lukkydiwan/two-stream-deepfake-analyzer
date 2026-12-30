# Archived first version - results are invalid

These files are kept for history only. Do not use or quote their numbers.

- `preprocessing.ipynb` reports 98.7% validation accuracy. That split was random **by frame**, so frames of the same video were in both training and validation.
- It also reports 99.2% on `new_test_data`. All 100 of those videos were in the training folder.
- `plot.py` uses hard-coded numbers, and its epoch 10 loss (0.00012) is the last batch, not the epoch mean (0.0214).
- `web.py` shows a fixed probability of 0.992. It never runs a model.
- `baseline.py` and `baselineMtcnn.py` test networks with random weights.

The current code is in `backend/*.py`.

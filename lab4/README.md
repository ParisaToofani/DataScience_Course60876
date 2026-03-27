# Lab 4 Documentation

Model f: Random Forest classifier

Evaluation metric m:
The evaluation metric is validation error computed as:
m = 1 - balanced accuracy

Number of folds K:
3

Data splitting scheme:
A grouped 3-fold cross-validation scheme is used, where the grouping variable is `image_id`.  
In each fold, one image is held out for validation and the remaining two images are used for training.

Parallelized filename:
For Running the code:
`run_lab4_cv_rf.py` with parallel mode enabled:
`python run_lab4_cv_rf.py --mode parallel --workers 10`

`The outputted .o* files name: run_lab4_cv_rf.o744581`

Sequential (Un-parallelized) filename:
`run_lab4_cv_rf.py` with sequential mode enabled:
`python run_lab4_cv_rf.py --mode sequential`
`The outputted .o* files name: run_lab4_cv_rf.o744584`


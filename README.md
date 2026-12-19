# GrainLab | Machine Learning Decision Support System

GrainLab uses seven measurements of a rice grain to suggest Cammeo or Osmancik. It flags uncertain or unusual samples for manual inspection. The project compares six classifiers and includes NumPy implementations of logistic regression and k-nearest neighbors.

[Technical report](Technical_Report.pdf) · [Model comparison](results/comparison.csv) · [Dataset](data/) · [Application](GrainLab.html)

| Student | University ID |
|---|---|
| احمد ناصر محمود موسى | 12240492 |
| عبدالقادر مؤيد عبدالقادر عوض | 12323556 |

## Run the app

Clone this repository or choose **Code → Download ZIP** on GitHub and extract it. Double-click **GrainLab.html** in the project folder. It runs offline in a browser without Python or a server. Choose A, B or Borderline, or clear the form and enter your own measurements. The form accepts measurements from a segmented grain. Use only the two named varieties and a comparable camera scale.

![GrainLab showing a Cammeo suggestion and each feature's contribution](assets/demo.png)

A test of the manual review pathway is to enter 11809 for area, 12318 for convex area, 185.4201 for major axis, 83.6138 for minor axis, 455.083 for perimeter and 0.6488 for extent. Keep automatic eccentricity enabled. This rounded version of held-out row 519 should defer a decision. The predicted leading class before review is Osmancik and the true label is Cammeo.

## Reproduce the experiments

Use Python 3.12 in the extracted GrainLab folder. On Windows PowerShell run the following commands. A network connection is needed to install packages the first time.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe -m unittest -v
```

On macOS or Linux use python3.12 -m venv .venv and replace the Windows executable with .venv/bin/python. Training uses the bundled data and rewrites the results folder and the standalone HTML. Run python build.py for web-only edits. Open the standalone HTML, not web/index.html, which is a template.

The included PDF is ready to read. To rebuild that report on Windows with Arial, Calibri and Georgia installed, install reportlab==4.4.10 arabic-reshaper==3.1.0 python-bidi==0.6.12 in the same environment and run report.py. Its interpretation, screenshot and some tables describe this particular experiment. Update them if the experiment changes. The current browser form expects the seven original columns in their original order.

## Project map

- **Technical_Report.pdf** covers the question, comparison, model behavior, algorithms, review policy, limits and sources.
- **train.py** checks the data, creates the split and folds, runs the experiments, evaluates the selected model and calls build.py.
- **scratch.py** implements penalized logistic regression with Newton updates. **neighbors.py** implements binary Euclidean k-nearest neighbors. Both use NumPy. The library KNN accelerates grid search and the scratch version repeats the selected configuration on all folds.
- **web/** contains editable HTML, CSS and JavaScript. **assets/demo.png** shows the running app. **test_project.py** checks derivatives, predictions, split integrity and exported parameters.
- **results/grid.csv** records the 128 candidate settings plus the majority rule. A blank depth means no depth restriction. The k column counts selected features. For KNN, the parameter column stores the number of neighbors. **comparison.csv** records the best setting per family.
- **results/scaling.csv** and **scratch_knn.csv** store controlled comparisons. **split.csv** gives validation fold or test membership. Row 1 is the first data record after @DATA.
- **results/oof.csv** and **policy.csv** record development scores and threshold choices. **test.csv** distinguishes score-only review from app_review, which includes a training-range guard. **summary.json** contains final metrics. **model.json** holds everything required for inference.

## Data and attribution

The original ARFF and the authors' citation request are included in data/ without modification. Keep original line endings when copying the file. No external dataset download is required. The derived model, CSV outputs and interface were created for this project.

- [Rice (Cammeo and Osmancik), UCI Machine Learning Repository, 2019](https://doi.org/10.24432/C5MW4Z), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Cinar, I. and Koklu, M. (2019). [Classification of Rice Varieties Using Artificial Intelligence Methods](https://doi.org/10.18201/ijisae.2019355381). International Journal of Intelligent Systems and Applications in Engineering, 7(3), 188–194.

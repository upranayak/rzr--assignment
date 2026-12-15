# Lead quality analysis

Looks at which leads turn into customers, whether that changes over time, and which traffic sources help or hurt.

- `Lead_Quality_Analysis.ipynb`: the full analysis, already run, with all charts and tables
- `lead_quality_analysis.py`: the same analysis as a plain script

The statistics are written in NumPy and the charts and tables are drawn with Matplotlib. pandas is only used to open the `.xls` file.

## Running it

```
pip install -r requirements.txt
jupyter notebook Lead_Quality_Analysis.ipynb
```

The dataset is not included because it contains names and email addresses. To run the code, put `Analyst_case_study_dataset_1_(1).xls` in this folder.

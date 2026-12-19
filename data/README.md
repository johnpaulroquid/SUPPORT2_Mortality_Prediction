# data

Dataset information for the SUPPORT2 capstone.

- **Source:** SUPPORT2, Vanderbilt University Department of Biostatistics, http://hbiostat.org/data (also on the UCI repository). 9,105 seriously ill hospitalized adults from five US teaching hospitals, 1989 to 1994.
- **Task:** predict death within 180 days using only information recorded by study day 3.
- `raw/` original files. In `support2.csv` the first column is an unnamed row number (use `index_col=0`).
- `processed/` the stratified 80/20 train and test split (seed 42), raw and after preprocessing.
- Data credit: data obtained from hbiostat.org courtesy of the Vanderbilt University Department of Biostatistics.

# Data

Raw HMDA files are **not** committed to git (they are large). To get one:

1. Open the FFIEC HMDA Data Browser: https://ffiec.cfpb.gov/data-browser/
2. Choose **2024** → **State** → pick one state.
3. Filter **Action Taken** to 1 (originated), 2 (approved, not accepted) and 3 (denied).
4. Download the CSV and save it here, e.g. `data/hmda_2024_<state>.csv`.

Field definitions: https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/

Source: Federal Financial Institutions Examination Council (FFIEC) / Consumer Financial
Protection Bureau, Home Mortgage Disclosure Act public data. The public file is already
modified to protect applicant privacy (e.g. ages and debt-to-income are binned).

No real data? The app and CLI include a synthetic generator in the same format
(`trustlens/synthetic.py`) with deliberately planted biases for testing.

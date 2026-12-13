SMART URBAN LAST-MILE DELIVERY ROUTING OPTIMIZATION
DATASET INSTALLATION GUIDE
=================================================

This project uses the 2021 Amazon Last Mile Routing Research Challenge
training dataset.

OFFICIAL DATASET
----------------
AWS Open Data Registry:
https://registry.opendata.aws/amazon-last-mile-challenges/

AWS CLI installation:
https://aws.amazon.com/cli/

The dataset is public. An AWS account is not required for this download.

1. INSTALL AWS CLI
------------------
Install the AWS CLI using the official link above.

Open a new PowerShell window and check that it is installed:

    aws --version

2. DOWNLOAD THE REQUIRED TRAINING INPUT FILES
---------------------------------------------
Open PowerShell in the main project folder
(the folder containing config, src, outputs, data, and requirements.txt).

Run this command:

    aws s3 sync --no-sign-request s3://amazon-last-mile-challenges/almrrc2021/almrrc2021-data-training/model_build_inputs/ .\data\raw\almrrc2021-data-training\model_build_inputs\

This downloads the training model-build input files directly into the
folder expected by the Python project.

3. REQUIRED FOLDER STRUCTURE
----------------------------
After downloading, the following four files must be directly inside
model_build_inputs:

    data/
    ├── README.txt
    └── raw/
        └── almrrc2021-data-training/
            └── model_build_inputs/
                ├── route_data.json
                ├── actual_sequences.json
                ├── package_data.json
                └── travel_times.json

Do not leave the JSON files inside an additional nested folder.

4. INSTALL PYTHON LIBRARIES
---------------------------
From the main project folder, create and activate a virtual environment,
then install the packages:

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

The required Python libraries are NumPy, SciPy, OR-Tools, and ijson.
Python 3.11 is recommended.

5. RUN THE PROJECT
------------------
Run these commands from the main project folder.

First, generate the route-key mapping:

    python src/route_catalog.py

Then run the Easy Model:

    python src/easymodel.py --route R0058

Or run the Hard Model:

    python src/hard_model.py --route R0058

Replace R0058 with any route key from outputs/route_id_mapping.csv.
The full RouteID can also be supplied.

6. DATA DIRECTORY OVERRIDE (OPTIONAL)
-------------------------------------
If the dataset is stored somewhere else, provide its model_build_inputs
folder explicitly:

    python src/easymodel.py --route R0058 --data-dir "FULL_PATH_TO_MODEL_BUILD_INPUTS"

    python src/hard_model.py --route R0058 --data-dir "FULL_PATH_TO_MODEL_BUILD_INPUTS"

NOTES
-----
- The raw dataset is intentionally not included in the project ZIP because
  the data files are large. Download them separately using the command above.
- The project reads the training data from:
  data/raw/almrrc2021-data-training/model_build_inputs/
- The dataset is provided under the Creative Commons
  Attribution-NonCommercial 4.0 International Public License.
  Follow the dataset licence when using or redistributing the data.

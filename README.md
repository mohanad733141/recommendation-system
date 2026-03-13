README – How to Run the Recommendation System

Open the project in VS Code
Install Visual Studio Code. Open VS Code, click File → Open Folder, and select the project folder that contains run.py. Open the terminal from View → Terminal.

Create and activate a virtual environment (recommended)

Windows:
python -m venv venv
venv\\Scripts\\activate

Linux / Mac:
python3 -m venv venv
source venv/bin/activate

Install required libraries
Make sure requirements.txt is in the project folder, then run:
pip install -r requirements.txt

Wait until all packages are installed.

Run the project
In the same terminal, run:
python run.py

What the program does
The script loads the datasets, cleans and preprocesses the data, trains the recommendation model with epoch-wise logs, and prints evaluation results (precision, recall, F1 score) directly in the terminal.

Required files and folders
The project folder must contain run.py, train.py, eval.py, preprocessor.py, requirements.txt, and a datasets folder with the data files.

you can also run (python -m pytest) to see all unit and integration testing.

running (python main.py) will start the dashboard and see live recommendation


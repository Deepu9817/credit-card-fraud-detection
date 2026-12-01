# Credit Card Fraud Detection Using Data Mining

**Course:** INSE 6180 – Security and Privacy Implications of Data Mining  
**Institution:** Concordia University  
**Project:** Privacy-Preserving Real-Time Credit Card Fraud Detection Using Data Mining

---

## 1. Setup and Run the Project

Follow these steps in order to run the project on your computer.

### 1.1 Requirements

Before starting, make sure you have:

- Python installed (Python 3.10 or newer is recommended).
- Git installed.
- A stable internet connection for installing the Python packages.
- The project repository cloned to your computer.
- The dataset downloaded separately using the link in Section 1.5.

### 1.2 Clone the GitHub Repository

Open Terminal (macOS/Linux) or Command Prompt / PowerShell (Windows), then run:

```bash
git clone https://github.com/Deepu9817/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 1.3 Create a Virtual Environment

A virtual environment keeps this project's Python packages separate from other Python projects on your computer.

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows – Command Prompt**

```bat
py -m venv venv
venv\Scripts\activate.bat
```

**Windows – PowerShell**

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

After activation, your terminal should show `(venv)` at the beginning of the command prompt.

### 1.4 Install the Required Packages

With the virtual environment activated, run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file includes the libraries used by the application, including Streamlit, Pandas, NumPy, Scikit-learn, XGBoost, Plotly, Matplotlib, Seaborn, and Joblib.

### 1.5 Download the Dataset Separately

**The dataset is not included in this GitHub repository.** The CSV is larger than GitHub's normal 100 MB file limit, so it is provided separately.

Download the dataset from this link: https://drive.google.com/file/d/1-Btbzoi8jB30NeD23eyST_3CoSdSJdnz/view?usp=sharing

**[DOWNLOAD THE CREDIT CARD DATASET – ADD DATASET DOWNLOAD LINK HERE]**

After downloading:

1. Extract the downloaded file if it is compressed (for example, a ZIP file).
2. Locate the CSV file.
3. Rename it to exactly `creditcard.csv` if it has a different filename.
4. Move `creditcard.csv` into the main project folder — the same folder that contains `app.py`.
5. Do not put the CSV inside the `venv` folder.

The project folder should look similar to this:

```text
credit-card-fraud-detection/
├── app.py
├── creditcard.csv              # Download separately; not stored on GitHub
├── requirements.txt
├── README.md
├── model_comparison.csv
├── logistic_model.pkl
├── random_forest_model.pkl
├── xgboost_model.pkl
├── scaler.pkl
├── inspect_data.py
├── prepare_data.py
├── compare_models.py
├── privacy.py
├── train_logistic.py
├── train_random_forest.py
├── train_xgboost.py
└── venv/                        # Created locally; not committed to GitHub
```

The model files shown above should be present if the application is configured to load them. Keep the model files in the locations expected by the code.

### 1.6 Start the Streamlit Application

Make sure that:

- Your terminal is open in the `credit-card-fraud-detection` project folder.
- The virtual environment is activated.
- The dataset is saved as `creditcard.csv` in the project folder.
- Any saved model files required by the application are present.

Start the application:

```bash
python -m streamlit run app.py
```

Streamlit will display a local address in the terminal. Open the address in your browser. It is usually:

```text
http://localhost:8501
```
Now, Wait for a while because if we start it 1st time it take sometime to do processing.
To stop the application, return to the terminal and press `Ctrl + C`.

---

## 2. Troubleshooting

### Error: `ModuleNotFoundError: No module named 'plotly'`

Activate the virtual environment and install the project requirements again:

```bash
python -m pip install -r requirements.txt
```

Or install Plotly directly:

```bash
python -m pip install plotly
```

### Error: `zsh: command not found: streamlit`

First check that the virtual environment is activated. Then run Streamlit through Python:

```bash
python -m streamlit run app.py
```

### Error: `python: command not found` on macOS

Try `python3` to create the environment:

```bash
python3 --version
python3 -m venv venv
source venv/bin/activate
```

Once the environment is activated, check:

```bash
python --version
```

If `python` is still unavailable, use the Python executable inside the environment:

```bash
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python -m streamlit run app.py
```

### Error: Dataset or CSV file not found

Check that the downloaded file:

- Is named exactly `creditcard.csv`.
- Is in the same main folder as `app.py`.
- Was extracted if it was downloaded as a ZIP archive.

Do not place it inside `venv`.

### Error: A saved model file cannot be found

Check that the required `.pkl` model file is present and that its filename and location match the path used in `app.py`. The repository's application code determines which saved model files are required.

---

## 3. Project Overview

Credit card fraud is difficult to detect because fraudulent transactions make up only a very small part of all transactions. A model must identify suspicious activity while avoiding too many false alarms on legitimate payments.

In this project, we built an academic fraud-detection prototype using machine learning. We trained and compared three classification algorithms:

- Logistic Regression
- Random Forest
- XGBoost

We also developed a Streamlit dashboard to demonstrate transaction risk scoring, model performance, risk-based decisions, and a basic privacy-related pseudonymization example.

The project focuses on the challenges of detecting rare fraud cases, comparing model performance, and discussing privacy considerations when working with financial transaction data.

## 4. Problem We Addressed

The main problem is that fraudulent transactions are rare compared with legitimate transactions. A model could label almost every transaction as legitimate and still achieve high accuracy, while failing to detect the fraud cases that matter.

The project therefore considers several related challenges:

- Detecting a small number of fraudulent transactions in a much larger set of legitimate transactions.
- Controlling false positives, where legitimate transactions are incorrectly flagged as fraud.
- Reducing false negatives, where fraudulent transactions are missed.
- Comparing models using appropriate performance measures rather than accuracy alone.
- Considering privacy when working with transaction-related information.

## 5. Dataset

The project uses the Credit Card Fraud Detection dataset provided by the Machine Learning Group of ULB and Worldline.

The dataset must be downloaded separately using the link in Section 1.5. It is not committed to this GitHub repository.

The dataset contains:

| Description | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Total attributes | 31 |
| Fraud percentage | Approximately 0.173% |

The main columns are:

- `Time`: Time elapsed between a transaction and the first transaction in the dataset.
- `V1` to `V28`: Numerical features transformed using Principal Component Analysis (PCA).
- `Amount`: Transaction amount.
- `Class`: Target label, where `0` means legitimate and `1` means fraudulent.

The benchmark does not include original customer names, card numbers, merchant names, or location information.

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive dashboard |
| Pandas and NumPy | Data handling and numerical operations |
| Scikit-learn | Machine learning, preprocessing, and evaluation |
| XGBoost | Gradient boosting classifier |
| Plotly | Interactive charts |
| Matplotlib and Seaborn | Data visualization |
| Joblib / Pickle | Saving and loading model objects, as used by the code |

The Python dependencies are listed in `requirements.txt`.

## 7. Project Files

The main files in the repository include:

| File | Purpose |
|---|---|
| `app.py` | Starts the Streamlit dashboard. |
| `inspect_data.py` | Inspects the dataset and its structure. |
| `prepare_data.py` | Performs data preparation and preprocessing. |
| `compare_models.py` | Supports model comparison. |
| `train_logistic.py` | Trains the Logistic Regression model. |
| `train_random_forest.py` | Trains the Random Forest model. |
| `train_xgboost.py` | Trains the XGBoost model. |
| `privacy.py` | Contains the project's privacy-related functionality. |
| `model_comparison.csv` | Stores model comparison results. |
| `logistic_model.pkl` | Saved Logistic Regression model, if included. |
| `random_forest_model.pkl` | Saved Random Forest model, if included. |
| `xgboost_model.pkl` | Saved XGBoost model, if included. |
| `scaler.pkl` | Saved scaler, if required by the application. |
| `requirements.txt` | Lists the Python dependencies. |

The dataset `creditcard.csv` is downloaded separately and is not part of the GitHub repository.

## 8. Methodology

### 8.1 Data Preparation

The dataset was inspected for its dimensions, missing values, and class distribution. The target column was separated from the input features.

For the recorded model comparison, the data was divided using a stratified 80/20 train-test split. Stratification helps preserve the proportion of fraud and legitimate transactions in both sets.

The `Time` and `Amount` features were standardized for Logistic Regression. The tree-based models used the numerical features without this scaling step.

### 8.2 Handling Class Imbalance

The dataset contains only 492 fraudulent transactions out of 284,807 records. To make the models pay more attention to the minority fraud class, we used:

- Class weighting for Logistic Regression.
- Class weighting for Random Forest.
- `scale_pos_weight` for XGBoost.

These methods help address the imbalance, but they do not remove the problem completely.

### 8.3 Machine Learning Models

**Logistic Regression:** Used as a baseline classifier. It estimates the probability that a transaction belongs to the fraud class.

**Random Forest:** Combines predictions from multiple decision trees and can learn non-linear relationships in the data. The recorded experiment used 100 trees.

**XGBoost:** Builds boosted decision trees sequentially, with later trees attempting to improve on earlier errors.

## 9. Experimental Setup

The recorded comparison used a stratified 80/20 split:

| Dataset portion | Transactions |
|---|---:|
| Training set | 227,845 |
| Test set | 56,962 |
| Fraud cases in training set | 394 |
| Fraud cases in test set | 98 |

All three models were evaluated on the same held-out test set for the reported comparison.

## 10. Results

We compared the models using precision, recall, F1-score, Average Precision, false positives, and missed fraud cases. Accuracy was not treated as the main measure because the dataset is highly imbalanced.

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Precision | 0.0610 | **0.9059** | 0.7094 |
| Recall | **0.9184** | 0.7857 | 0.8469 |
| F1-score | 0.1144 | **0.8415** | 0.7721 |
| Average Precision | 0.7159 | **0.8629** | 0.8595 |
| False positives | 1,386 | **8** | 34 |
| Fraud cases missed | 8 | 21 | 15 |

### What the Results Mean

- **Logistic Regression** detected 90 of the 98 fraud cases, but also produced 1,386 false positives. It had the highest recall but very low precision.
- **Random Forest** detected 77 fraud cases, missed 21, and produced only 8 false positives. It achieved the strongest balance in the recorded comparison.
- **XGBoost** detected 83 fraud cases, missed 15, and produced 34 false positives. It detected more fraud cases than Random Forest, but generated more false alarms.

Based on these results, Random Forest provided the best overall balance among the three models in this experiment. The preferred model would depend on whether a real organization prioritizes fewer false alarms or catching as many fraud cases as possible.

## 11. Streamlit Dashboard

The Streamlit application demonstrates how a trained model can assign a fraud risk score to a transaction and how that score can support a risk-based decision.

The dashboard includes functionality for:

- Exploring transaction information.
- Displaying a predicted fraud risk score.
- Demonstrating the decisions `APPROVE`, `VERIFY`, and `BLOCK`.
- Visualizing model performance and classification results.
- Demonstrating a basic pseudonymization example.

The risk decisions use indicative thresholds. They would need to be evaluated and adjusted using validation data before being considered for practical use.

**Important:** The dashboard is an academic prototype using historical transaction data. It is not connected to a live payment gateway and does not process real-time payments.

## 12. Privacy Considerations

The dataset uses PCA-transformed attributes (`V1` to `V28`) rather than the original transaction attributes. This makes the original features less directly interpretable, but PCA does not provide a formal anonymity guarantee.

The project also demonstrates hashing a transaction identifier as an example of pseudonymization. Hashing is not encryption and does not guarantee that a record cannot be linked to its source.

This project does not implement differential privacy or claim a formal privacy guarantee.

## 13. Challenges and How We Addressed Them

| Challenge | How it was addressed |
|---|---|
| Very few fraud examples | Used class weighting and `scale_pos_weight` to give more importance to the minority class. |
| Too many false alarms | Compared precision, recall, F1-score, and false positives rather than relying only on accuracy. |
| Different model behavior | Evaluated three algorithms on the same held-out test set. |
| Feature scaling | Standardized `Time` and `Amount` for Logistic Regression. |
| Privacy concerns | Demonstrated PCA-transformed features and basic transaction-ID pseudonymization, while explaining their limits. |
| Explaining the model output | Built a Streamlit dashboard to display risk scores, decisions, and model performance. |

These steps helped us build and evaluate the prototype, but they did not eliminate every limitation.

## 14. Limitations

- The dataset contains transactions from September 2013 and may not reflect current fraud patterns.
- Merchant, customer, card number, and location information are not available in the benchmark.
- The dashboard is not connected to a live payment gateway.
- Hashing one transaction identifier does not guarantee complete anonymity.
- Class weighting does not completely solve class imbalance.
- Model performance depends on the available data, features, and experimental setup.
- The dashboard's model setup may differ from the recorded 80/20 comparison experiment; the reported table above refers to the recorded experiment.

## 15. Possible Future Improvements

Future work could include testing additional algorithms, evaluating decision thresholds on a separate validation set, exploring more advanced imbalance-handling techniques, using newer datasets, adding contextual features where available, and investigating stronger privacy-preserving methods.

A simulated payment-processing environment could also make it possible to evaluate the prototype in a setting closer to transaction processing.

## 16. Conclusion

This project explores how machine learning can help identify fraudulent credit card transactions while addressing class imbalance, false alarms, and privacy considerations.

We compared Logistic Regression, Random Forest, and XGBoost using the ULB/Worldline benchmark dataset. Random Forest achieved the best overall balance in the recorded experiment, while XGBoost detected more fraud cases at the cost of additional false positives.

The Streamlit application demonstrates transaction risk scoring, model performance, risk-based decisions, and a basic pseudonymization example.

The main lesson from this project is that fraud detection is not simply about achieving high accuracy. A useful system must balance the fraud it catches, the legitimate transactions it incorrectly flags, and the privacy of the information it uses.

This work is an academic proof-of-concept prototype. Further testing, stronger privacy protections, and integration with a realistic payment environment would be required before considering real-world deployment.

## 17. References

1. I. Y. Hafez, A. Y. Hafez, A. Saleh, A. A. Abd El-Mageed, and A. A. Abohany, “A systematic review of AI-enhanced techniques in credit card fraud detection,” *Journal of Big Data*, vol. 12, art. no. 6, 2025. doi: 10.1186/s40537-024-01048-8.

2. K. G. Dastidar, O. Caelen, and M. Granitzer, “Machine learning methods for credit card fraud detection: A survey,” *IEEE Access*, vol. 12, pp. 158939–158965, 2024. doi: 10.1109/ACCESS.2024.3487298.

3. Machine Learning Group—ULB and Worldline, “Credit Card Fraud Detection,” Kaggle. Available: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud.

4. C.-T. Chen, C. Lee, S.-H. Huang, and W.-C. Peng, “Credit card fraud detection via intelligent sampling and self-supervised learning,” *ACM Transactions on Intelligent Systems and Technology*, vol. 15, no. 2, 2024. doi: 10.1145/3641283.

5. M. G. Wijaya, M. F. Pinaringgi, A. Yusrotis, and Meiliana, “Comparative analysis of machine learning algorithms and data balancing techniques for credit card fraud detection,” *Procedia Computer Science*, vol. 245, pp. 677–688, 2024. doi: 10.1016/j.procs.2024.10.294.

6. H. Huang, B. Liu, X. Xue, J. Cao, and X. Chen, “Imbalanced credit card fraud detection data: A solution based on hybrid neural network and clustering-based undersampling technique,” *Applied Soft Computing*, vol. 154, 2024. doi: 10.1016/j.asoc.2024.111368.

7. I. D. Mienye and N. Jere, “Deep learning for credit card fraud detection: A review of algorithms, challenges, and solutions,” *IEEE Access*, vol. 12, pp. 96893–96910, 2024. doi: 10.1109/ACCESS.2024.3426955.

# Electricity Consumption Analyser – India

A Python-based desktop application that analyses electricity consumption patterns across Indian states and predicts household electricity bills using Machine Learning.

## Overview

The Electricity Consumption Analyser combines Data Analysis, Machine Learning and Database Management into an interactive desktop application built using Python and Tkinter.

It provides insights into state-wise electricity consumption and helps estimate household electricity bills based on appliance usage.

## Features

### 1. State Analysis
- State-wise electricity consumption analysis.
- Yearly and monthly consumption statistics.
- Interactive line graphs and trend visualisations.
- Comparison of electricity consumption across states.
- Average, maximum, minimum and total consumption statistics.

### 2. Household Electricity Analyzer
- Predicts household electricity bills using Random Forest Regression.
- Takes appliance counts, monthly usage hours and tariff rates as inputs.
- Generates appliance-wise energy consumption visualisations.
- Provides electricity-saving estimates.
- Compares household bills with city-level averages.

### 3. MongoDB History
- Stores state analysis queries.
- Saves household prediction history.
- Retrieves previously stored records.
- Provides a history viewer with refresh and clear functionality.

## Application Screenshots

### 1. State Analysis Dashboard
![Dashboard](assets/screenshots/dashboard.png)

### 2. Household Electricity Analyzer
![Household Analyzer](assets/screenshots/household-analyzer.png)

### 3. MongoDB History
![MongoDB History](assets/screenshots/mongodb-history.png)

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Tkinter | Desktop GUI |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Scikit-learn | Machine Learning |
| Random Forest Regression | Household bill prediction |
| MongoDB | Database management |

## Project Structure

```text
Electricity-Consumption-Analyser/
│
├── main.py
├── requirements.txt
├── .gitignore
│
├── Indias_Electricity_Consumption_Dataset.csv
└── electricity_bill_dataset.csv
```

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/shaurya-sood26/Electricity-Consumption-Analyser.git
```

### 2. Navigate to the project directory

```bash
cd Electricity-Consumption-Analyser
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure MongoDB

Create a `.env` file in the project directory:

```env
MONGO_URI=your_mongodb_connection_string
```

Replace the placeholder with your own MongoDB Atlas connection string.

Never upload your `.env` file or expose database credentials.

### 7. Run the application

```bash
python main.py
```

## Machine Learning

The application uses Random Forest Regression to estimate household electricity bills based on appliance usage, monthly hours and electricity tariff rates.

The model is trained using the household electricity bill dataset and evaluated using:

- R² Score
- Mean Absolute Error (MAE)

## Project Objective

The objective is to make electricity consumption analysis more accessible through data visualisation and provide households with an estimated electricity bill and consumption insights.

## Author

**Shaurya Sood**

B.Tech Computer Science & Engineering (AI/ML)  
UPES, Dehradun

- GitHub: https://github.com/shaurya-sood26
- LinkedIn: https://www.linkedin.com/in/soodshaurya26/

# Aspect-Based Sentiment Analysis (ABSA) for Indonesian E-Commerce

An Aspect-Based Sentiment Analysis (ABSA) project built to analyze Indonesian e-commerce customer reviews at a more granular level. Instead of simply classifying a review as positive or negative, this project identifies **what customers are talking about (aspects)** and **how they feel about each aspect (sentiment)**.

The project uses a two-stage machine learning approach with TF-IDF and Linear Support Vector Machine (SVM), supported by an Indonesian NLP preprocessing pipeline.

## Project Overview

Customer reviews often contain opinions about multiple aspects of a product or shopping experience within a single sentence. For example, a review might express satisfaction with product quality but dissatisfaction with delivery.

A conventional sentiment analysis model may classify the entire review as either positive or negative, potentially missing these more specific opinions.

This project addresses that limitation through a two-stage ABSA approach:

1. **Stage 1 – Aspect Classification:** Identifies the aspect being discussed in a customer review.
2. **Stage 2 – Aspect-Level Sentiment Classification:** Determines the sentiment polarity associated with the identified aspect.

The goal is to turn unstructured customer feedback into more actionable insights and help identify the key drivers of customer satisfaction and dissatisfaction.

## Key Features

- **Two-Stage ABSA Pipeline:** Separates aspect identification from aspect-level sentiment classification.
- **Indonesian NLP Preprocessing:** Includes text normalization, stemming, and stopword removal.
- **TF-IDF Feature Extraction:** Converts processed text into numerical features for machine learning.
- **Linear SVM Classification:** Uses Linear Support Vector Machine models for both classification stages.
- **Model Evaluation:** Provides accuracy, macro F1-score, weighted F1-score, classification reports, and confusion matrices.
- **Data Visualization:** Generates various charts and visual insights to explore review distributions and model performance.
- **Aspect-Based Sentiment Insights:** Summarizes customer opinions across different aspects.
- **Sentiment Heatmap:** Presents aspect-level sentiment distributions in an easy-to-understand heatmap.
- **Interactive Testing with IPyWidgets:** Allows users to test the model directly inside the notebook.
- **Gradio Interface:** Provides an alternative interactive interface for testing individual reviews.

## Project Scope

The project is designed around customer reviews collected from four major Indonesian e-commerce platforms:

- Shopee
- Tokopedia
- Lazada
- Bukalapak

Although the dataset focuses on these platforms, the overall approach is platform-agnostic and can be adapted to customer reviews from other e-commerce platforms, provided that the dataset follows the expected format and labeling structure.

The analysis focuses on customer opinions across aspects such as:

- Pricing
- Product Quality
- Delivery
- Customer Service

These aspects help uncover the specific factors contributing to positive and negative customer experiences.

## Technology Stack

| Technology                      | Purpose                                            |
| ------------------------------- | -------------------------------------------------- |
| Python                          | Main programming language                          |
| Pandas & NumPy                  | Data processing                                    |
| Scikit-learn                    | TF-IDF, Linear SVM, and model evaluation           |
| Sastrawi / Indonesian Libraries | Text preprocessing, stop word removal and stemming |
| Matplotlib & Seaborn            | Data visualization and heatmaps                    |
| IPyWidgets                      | Interactive notebook interface                     |
| Gradio                          | Interactive model testing interface                |
| Jupyter Notebook                | Main development and execution environment         |

## Model Architecture

The system follows a sequential two-stage classification workflow.

### Stage 1 – Aspect Classification

The first stage identifies the aspect discussed in each customer review.

The preprocessing pipeline prepares the Indonesian text, followed by TF-IDF feature extraction and Linear SVM classification.

### Stage 2 – Aspect-Level Sentiment Classification

After identifying the aspect, the second stage determines the sentiment polarity associated with that aspect.

This allows the system to capture more specific opinions rather than assigning one overall sentiment label to an entire review.

> Note: Actual performance metrics may vary depending on the dataset, preprocessing configuration, and training setup.

## Evaluation & Visualization

The notebook provides several evaluation outputs to help understand both model performance and customer sentiment patterns.

### Model Evaluation

For both classification stages, the notebook generates:

- Accuracy
- Macro F1-score
- Weighted F1-score
- Classification reports
- Confusion matrices
- Evaluation metric summaries

### Data Insights & Visualization

The project also generates visualizations to explore the dataset and its classification results, including:

- Review distribution charts
- Aspect distribution visualizations
- Sentiment distribution charts
- Confusion matrix visualizations
- Aspect-based sentiment heatmaps
- Other relevant charts for exploring customer feedback

### ABSA Results

The final analysis provides aspect-specific sentiment results, allowing users to explore which aspects receive positive or negative feedback.

For example, a customer review may produce results such as:

| Aspect          | Sentiment |
| --------------- | --------- |
| Product Quality | Positive  |
| Delivery        | Negative  |
| Pricing         | Positive  |

This makes it easier to identify customer satisfaction and dissatisfaction drivers across different dimensions of the shopping experience.

## Interactive Model Testing

The notebook includes two options for testing the trained ABSA model using a single customer review as input.

### 1. IPyWidgets

An interactive interface directly inside the Jupyter Notebook. Users can enter a review and get the predicted aspects along with their corresponding sentiment labels.

### 2. Gradio

An alternative web-based interface powered by Gradio. It provides a more accessible way to test the model through a simple text input and prediction output.

Both interfaces are designed to make model testing straightforward without requiring users to manually execute the classification pipeline.

---

## Getting Started

Follow the steps below to set up and run the project.

### Installation & Dependencies

Run this command in a notebook cell (prefix with `!`) or in your terminal/VS Code environment:
pip install numpy pandas scikit-learn matplotlib seaborn ipywidgets gradio

Install the required libraries before import them and run the code.

#### Install Indonesian Library Sastrawi

Depending on which Indonesian normalization, stemming, and stopword tools, install the required packages such as `Sastrawi` for Indonesian stemming & stopwords. Run this command:

pip install Sastrawi

### 1. Prepare the Dataset

Prepare an Indonesian e-commerce review dataset in CSV format.

The dataset should:

- Contain at least approximately **15,000+ reviews** for a more representative analysis.
- Be named exactly `ecommerce_indonesia.csv`.
- Follow the dataset structure expected by the notebook, including the required review text and target-label columns.

Make sure the dataset contains the necessary aspect and sentiment labels if you intend to train and evaluate the supervised classification models.

### 2. Prepare the Project Files

Make sure you already have the project Jupyter Notebook (`.ipynb`) and the dataset file.

For VS Code users, place both files in the same root directory:

```text
project-folder/
│
├── ecommerce_indonesia.ipynb
└── ecommerce_indonesia.csv
```

The notebook filename above is an example. Use the actual `.ipynb` filename provided with the project.

### 3. Configure the Variables

Before running the notebook, navigate to **the second code cell** and adjust the configuration variables according to your dataset and requirements.

For example:

```python
# Number of reviews to use from each e-commerce platform
n = 5000

# Other dataset and preprocessing configurations
```

The variable `n` controls the number of reviews taken from each e-commerce platform. Adjust it based on your dataset size and available computational resources.

Make sure other configuration variables in the same cell, such as dataset paths, column names, and platform settings, also match your dataset.

### 4. Choose Your Execution Environment

You can run the notebook using either Google Colab or Visual Studio Code.

**Option A – Google Colab (Recommended for convenience)**

1. Open Google Colab.
2. Upload the project `.ipynb` file.
3. Upload `ecommerce_indonesia.csv` to your Colab session or store it in Google Drive.
4. Configure the dataset path and other variables in the second code cell.
5. Make sure the notebook can access the dataset location.

**Option B – Visual Studio Code**

1. Open the project folder in VS Code.
2. Make sure the `.ipynb` file and `ecommerce_indonesia.csv` are located in the same root directory.
3. Install the required Python libraries and select a suitable Python kernel.
4. Verify that the dataset path and configuration variables are correct.

### 5. Run the Notebook

Once everything is prepared, simply run the notebook cells sequentially from top to bottom.

The notebook will handle the preprocessing, feature extraction, model training, evaluation, visualization, and interactive interface setup.

### 6. Wait for the Process to Finish

The entire workflow may take **up to approximately one hour**, depending on several factors:

- Hardware and computational resources.
- Dataset size and number of reviews.
- Preprocessing complexity.
- Model training and evaluation configurations.

Some stages may take longer than others, especially when processing a large dataset and training the classification models.

Once execution is complete, the resulting evaluation metrics, charts, ABSA insights, heatmaps, and interactive testing interfaces will be available in the notebook.

---

## Expected Outputs

After successfully running the notebook, you should get:

1. **Processed Dataset:** Reviews after Indonesian NLP preprocessing.
2. **Trained Classification Models:** Models for Stage 1 (Aspect Classification) and Stage 2 (Aspect-Level Sentiment Classification).
3. **Evaluation Metrics:** Accuracy, macro F1-score, and weighted F1-score for both stages.
4. **Classification Reports:** Detailed model performance across individual classes.
5. **Confusion Matrices:** Visual evaluation of prediction results.
6. **Data Visualizations:** Charts illustrating review, aspect, and sentiment distributions.
7. **ABSA Results:** Predicted aspects and their corresponding sentiment polarities.
8. **Sentiment Heatmap:** A visual summary of sentiment patterns across different aspects.
9. **IPyWidgets Interface:** Interactive review testing inside the notebook.
10. **Gradio Interface:** An alternative interactive interface for testing individual customer reviews.

## Project Goals

Ultimately, this project aims to demonstrate how Aspect-Based Sentiment Analysis can provide more meaningful insights from Indonesian e-commerce reviews.

By identifying both the aspect being discussed and its corresponding sentiment, the system offers a more detailed perspective on customer feedback compared to conventional document-level sentiment analysis.

Rather than simply knowing whether customers are satisfied or dissatisfied, businesses can better understand **what makes their customers happy, what needs improvement, and which parts of the shopping experience matter most.**

---

**Built with Python, NLP, TF-IDF, Linear SVM, and Scikit-learn.**

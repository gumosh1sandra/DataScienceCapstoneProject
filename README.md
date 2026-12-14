# DataScienceCapstoneProject


**SmartSummary AI Intelligent Document Summarization System**

Live Application: **https://datasciencecapstoneproject-sd9avt9dwwjyzfmszbphapp.streamlit.app/**
Pretrained Model on Hugging Face Gumosh/smartsummary-bart-cnn

1. Problem Statement

Students, researchers, and professionals frequently interact with lengthy articles, reports, and academic papers. Manually reading and extracting key points from large volumes of text is time-consuming and risks overlooking critical information.
SmartSummary AI addresses this challenge by using Natural Language Processing (NLP) to automatically analyze lengthy text and generate concise, coherent summaries that preserve the core meaning of the original document.

2. Dataset & Preparation
**Source**

• Dataset: CNN/DailyMail Dataset (v3.0.0) (abisee/cnn_dailymail), consisting of over 311,000 English news articles paired with human-written multi-sentence highlights.
• Licence: Apache License 2.0 (via Hugging Face Datasets; original news content subject to CNN and Daily Mail terms for non-commercial research/educational use).

Exploratory Analysis & Cleaning

• Length Distribution: Training articles average 691.9 words (747.1 BART subword tokens), while reference summaries average 51.6 words (a median compression ratio of 7.83%).
• Quality Checks: Verified zero duplicate rows (0 duplicates across 287,113 training records).
• Outlier Filtering: Removed 187 extreme outliers where the summary-to-article compression ratio fell outside realistic bounds (< 1% or > 100%), leaving 286,926 clean records.
• Experiment Splits: To train efficiently within GPU memory constraints while preventing data leakage, a shuffled subset of 6,000 clean articles was partitioned into
	• Training Set: 4,800 articles (80%)
	• Validation Set: 600 articles (10%)
	• Test Set: 600 unseen articles (10%)

**3. Methods Used**

We implemented and compared three summarization approaches ranging from statistical extractive methods to deep-learning abstractive sequence-to-sequence Transformers
**1. TF-IDF Extractive Baseline (scikit-learn + nltk)**
	• Tokenizes articles into sentences and computes sentence importance using mean non-zero TF-IDF weights (vocabulary capped at 10,000 features with English stop words removed).
	• Extracts and concatenates the top 3 highest scoring sentences verbatim.
**2. Fine-Tuned t5-small (Abstractive Transformer)**
	• Fine tuned Google's t5-small model using the "summarize: " task prefix for 2 epochs (learning_rate=3e-4, batch_size=8, fp16=True, max_input_length=512, max_target_length=128).
**3. Fine-Tuned facebook/bart-base (Abstractive Transformer — Production Model):**
	• Fine-tuned Facebook's bidirectional encoder / auto-regressive decoder (facebook/bart-base) for 3 epochs (learning_rate=2e-5, batch_size=8, weight_decay=0.01, fp16=True, max_input_length=512, max_target_length=128), automatically saving the best checkpoint based on validation loss.
	• Inference uses Beam Search (num_beams=4, min_length=30, max_length=120, early_stopping=True).

**4. Evaluation & Results**

All three models were evaluated on the same 600 unseen test articles using ROUGE (ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum) and word-level Token F1

Metric	TF-IDF (Baseline)	T5-small (Fine-Tuned)	BART-base (Fine Tuned)
ROUGE-1
	12.43%	38.99%	37.99%
ROUGE-2
	2.83%	18.23%	16.75%
ROUGE-L
	9.01%	28.18%	26.27%
ROUGE-Lsum
	10.84%	33.91%	35.05%
Token F1
	11.89%	37.63%	36.60%


**Key Findings**

• Both fine-tuned Transformer models achieved more than a 3times improvement over the extractive TF-IDF baseline across every evaluation metric.
• t5 small scored slightly higher on unigram/bigram overlap (ROUGE-1 and ROUGE-2), while facebook/bart-base achieved the highest multi-sentence structural score (ROUGE-Lsum 35.05%) and produced more fluent, coherent summaries, making it the primary model deployed to Hugging Face Hub.

**5. Repository Structure**

Show Code
Download diagram SVG
Trained model weights are hosted on the Hugging Face Hub at Gumosh/smartsummary-bart-cnn rather than stored in GitHub.)

**6. How to Run the Project Locally**
Prerequisites
• Python 3.9+
• Git

Installation & Setup

1. Clone the repository,bash
git clone 
cd 
Use code with caution.
2. Create and activate a virtual environment (recommended):bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
Use code with caution.
3. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
4. Run the application:bash
# Update this command to match your app framework (e.g., Streamlit, Gradio, or Flask)
streamlit run app/app.py
Use code with caution.
The application will automatically download and cache Gumosh/smartsummary-bart-cnn from the Hugging Face Hub on first launch.
5. Reproducing Training & Evaluation (Optional):
	• Open notebooks/SmartSummary_AI.ipynb in Google Colab or Jupyter Notebook with a GPU runtime enabled to reproduce the EDA, training, and test-set evaluation.

7. Limitations & Future Improvements


Current Limitations

1. 512-Token Input Truncation: Because max_input_length is set to 512 tokens while articles average ~747 tokens, key details near the end of long articles are truncated before the model processes them.
2. Paraphrasing vs. Lexical Overlap Metrics: Abstractive models rewrite sentences using synonyms; valid summaries with different phrasing are penalized by exact-match metrics like ROUGE and Token F1.
3. Entity Mixing & Source Artifacts: On multi-event articles, abstractive models can occasionally merge details across paragraphs, while extractive baselines are sensitive to web-scraped metadata (e.g., "Byline / PUBLISHED" headers).

Future Improvements

• Long-Document Chunking / Long-Context Models: Implement sliding-window chunk summarization or migrate to long-context architectures (such as Longformer Encoder-Decoder / LED) to process full multi-page PDFs without truncation.
• Semantic Evaluation Metrics: Incorporate embedding-based metrics like BERTScore alongside ROUGE to measure semantic similarity rather than purely lexical overlap.
• Source Reference Highlighting: Map generated summary sentences back to the source document paragraphs using cosine similarity so users can verify facts directly in the original text.

8. Team Contributions

• [Member 1 Name / GitHub Handle]: [e.g., Exploratory data analysis, outlier filtering, TF-IDF baseline implementation, T5-small & BART-base fine-tuning, error analysis, and Hugging Face Hub deployment.]
• [Member 2 Name / GitHub Handle]: [e.g., Application UI/backend development, document parsing, model integration, hosting/deployment, and testing.]

9. Sources & References

1. Hermann, K. M., et al. (2015). Teaching Machines to Read and Comprehend. Advances in Neural Information Processing Systems (NeurIPS) — CNN/DailyMail Dataset.
2. Lewis, M., et al. (2020). BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension. ACL — facebook/bart-base.
3. Raffel, C., et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. JMLR — t5-small.
4. Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. ACL Workshop.
5. Hugging Face transformers, datasets, and evaluate libraries — https://huggingface.co/docs.

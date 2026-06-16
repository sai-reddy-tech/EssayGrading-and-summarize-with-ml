from __future__ import unicode_literals
from flask import Flask, render_template, url_for, request
from bs4 import BeautifulSoup
from urllib.request import urlopen
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
import spacy
import time
from essay_grading import grade
from text_summarization import text_summarizer as spacy_text_summarizer

# Initialize SpaCy
nlp = spacy.load("en_core_web_sm")

app = Flask(__name__)

# Sumy Summarizer Function
def sumy_summary(docx):
    parser = PlaintextParser.from_string(docx, Tokenizer("english"))
    lex_summarizer = LexRankSummarizer()
    summary = lex_summarizer(parser.document, 3)
    summary_list = [str(sentence) for sentence in summary]
    result = ' '.join(summary_list)
    return result

# Text Summarizer Function (SpaCy-based)
def text_summarizer(docx):
    """Summarize text using the SpaCy-based summarizer from text_summarization.py."""
    return spacy_text_summarizer(docx)

# Reading Time Function
def readingTime(mytext):
    total_words = len([token.text for token in nlp(mytext)])
    estimatedTime = total_words / 200.0
    return estimatedTime

# Fetch Text From URL Function
def get_text(url):
    try:
        page = urlopen(url)
        soup = BeautifulSoup(page, "html.parser")
        fetched_text = ' '.join(map(lambda p: p.text, soup.find_all('p')))
        return fetched_text
    except Exception as e:
        return f"Error fetching content from URL: {str(e)}"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['GET', 'POST'])
def analyze():
    start = time.time()
    if request.method == 'POST':
        rawtext = request.form['rawtext']
        final_reading_time = readingTime(rawtext)
        final_summary = text_summarizer(rawtext)
        summary_reading_time = readingTime(final_summary)
        end = time.time()
        final_time = end - start
        return render_template(
            'index.html',
            ctext=rawtext,
            final_summary=final_summary,
            final_time=final_time,
            final_reading_time=final_reading_time,
            summary_reading_time=summary_reading_time,
        )

@app.route('/analyze_url', methods=['GET', 'POST'])
def analyze_url():
    start = time.time()
    if request.method == 'POST':
        raw_url = request.form['raw_url']
        rawtext = get_text(raw_url)
        final_reading_time = readingTime(rawtext)
        final_summary = text_summarizer(rawtext)
        summary_reading_time = readingTime(final_summary)
        end = time.time()
        final_time = end - start
        return render_template(
            'index.html',
            ctext=rawtext,
            final_summary=final_summary,
            final_time=final_time,
            final_reading_time=final_reading_time,
            summary_reading_time=summary_reading_time,
        )

@app.route('/compare_summary')
def compare_summary():
    return render_template('compare_summary.html')

@app.route('/comparer', methods=['GET', 'POST'])
def comparer():
    start = time.time()
    if request.method == 'POST':
        rawtext = request.form['rawtext']
        final_reading_time = readingTime(rawtext)
        
        # SpaCy (Hugging Face)
        final_summary_spacy = text_summarizer(rawtext)
        summary_reading_time_spacy = readingTime(final_summary_spacy)
        
        # Sumy
        final_summary_sumy = sumy_summary(rawtext)
        summary_reading_time_sumy = readingTime(final_summary_sumy)

        end = time.time()
        final_time = end - start
        return render_template(
            'compare_summary.html',
            ctext=rawtext,
            final_summary_spacy=final_summary_spacy,
            final_summary_sumy=final_summary_sumy,
            final_time=final_time,
            final_reading_time=final_reading_time,
            summary_reading_time_spacy=summary_reading_time_spacy,
            summary_reading_time_sumy=summary_reading_time_sumy,
        )

@app.route('/grading')
def grading():
    return render_template('grading.html')

@app.route('/grader', methods=['GET', 'POST'])
def grader():
    if request.method == 'POST':
        essay = request.form['essay']
        # Implement or import your grading function
        predicted_score = grade(essay)  # Replace with your actual grading function
        return render_template('grading.html', ctext=essay, predicted_score=predicted_score)

if __name__ == '__main__':
    app.run(debug=True)

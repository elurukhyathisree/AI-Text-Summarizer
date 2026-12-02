
# AI Text Summarizer

## About the Project
AI Text Summarizer is a Python-based application that uses Google's Gemini API to summarize text files into three simple and meaningful bullet points.

## Features
- Reads .txt files.
- Generates AI-powered summaries.
- Summarizes content into 3 bullet points.
- Handles invalid file paths.
- Handles API and network errors.
- Supports multiple text files.

## Technologies Used
- Python
- Google Gemini API
- Google Gen AI SDK
- Python-dotenv
- VS Code

## Project Structure

AI-Text-Summarizer/
- main.py
- .env
- .gitignore
- README.md
- sample.txt
- technology.txt
- education.txt

## Installation

1. Clone the repository.
2. Create a virtual environment:
   py -m venv venv
3. Activate the environment:
   venv\Scripts\activate
4. Install dependencies:
   pip install google-genai python-dotenv
5. Create a .env file and add your API key:

   GEMINI_API_KEY=your_api_key

6. Run the application:

   python main.py

## How to Use
1. Run the Python application.
2. Enter the path of a .txt file.
3. Wait for Gemini AI to generate the summary.
4. View the summary in three bullet points.
5. Type quit to exit.

## Author
Khyathi Sree

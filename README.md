# DocuMind – AI Document Summarizer

## About the Project
DocuMind (formerly AI Text Summarizer) is a Python-based CLI assistant that uses Google's Gemini API to split multi-section text documents into sections, generate cohesive summaries, extract key points, build revision quizzes, and answer follow-up questions.

## Features
- Reads `.txt` files and splits documents by headings and blank-line paragraphs.
- Generates two-pass cohesive summaries (section-by-section summarization combined into a final summary).
- Extracts 5–8 essential bulleted key points from the document summary.
- Generates 3–5 revision quiz questions with answers based on the document.
- Supports interactive follow-up Q&A using the document summary as context.
- Handles invalid file paths, empty files, and API/network errors.

## Technologies Used
- Python
- Google Gemini API
- Google Gen AI SDK (`google-genai`)
- Python-dotenv
- VS Code

## Project Structure

AI-Text-Summarizer/
- main.py
- document.py
- prompts.py
- conversation.py
- requirements.txt
- .env
- .gitignore
- README.md
- sample.txt
- technology.txt
- education.txt

## Installation

1. Clone the repository:
   git clone https://github.com/elurukhyathisree/AI-Text-Summarizer.git
   cd AI-Text-Summarizer
2. Create a virtual environment:
   py -m venv venv
3. Activate the environment:
   venv\Scripts\activate
4. Install dependencies:
   pip install -r requirements.txt
5. Create a `.env` file and add your API key:

   GEMINI_API_KEY=your_api_key

6. Run the application:

   python main.py

## How to Use
1. Run the Python application (`python main.py`).
2. Enter the path of a `.txt` file (such as `sample.txt`, `education.txt`, or `technology.txt`).
3. View the generated **Summary**, **Key Points**, and **Quiz Questions**.
4. Ask follow-up questions about the document in the interactive chat, or type `exit` to finish with the current document.
5. Type `quit` to exit the application.

## Author
Khyathi Sree
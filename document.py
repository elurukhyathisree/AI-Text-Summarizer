
import re
import os
from dotenv import load_dotenv
from google import genai

from prompts import (
    SYSTEM_PROMPT,
    summarize,
    key_points,
    generate_questions
)


# Load Gemini API key
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


# STEP 2: Split document into sections
def split_sections(text):

    lines = text.splitlines()
    sections = []
    current_section = []

    for line in lines:

        line = line.strip()

        if not line:
            if current_section:
                sections.append(" ".join(current_section))
                current_section = []
            continue

        is_heading = (
            line.startswith("#") or
            re.match(r"^\d+[\.)]\s+", line) or
            (line.isupper() and len(line.split()) <= 10)
        )

        if is_heading and current_section:
            sections.append(" ".join(current_section))
            current_section = []

        current_section.append(line)

    if current_section:
        sections.append(" ".join(current_section))

    print("Total sections found:", len(sections))

    return sections


# STEP 3: Summarize each section and combine summaries
def summarize_document(sections):

    section_summaries = []

    for i, section in enumerate(sections, 1):

        print(f"Summarizing section {i}...")

        prompt = SYSTEM_PROMPT + "\n" + summarize(section)

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        section_summaries.append(response.text)

    combined_text = "\n".join(section_summaries)

    final_prompt = f"""
    {SYSTEM_PROMPT}

    Combine the following section summaries into
    one clear and meaningful document summary.

    Avoid repetition and maintain the original meaning.

    Section summaries:
    {combined_text}
    """

    final_response = client.models.generate_content(
        model=MODEL,
        contents=final_prompt
    )

    return final_response.text


# STEP 4: Extract 5-8 key points
def generate_key_points(combined_summary):

    prompt = SYSTEM_PROMPT + "\n" + key_points(combined_summary)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text


# STEP 5: Generate quiz questions with answers
def quiz_me(document):

    prompt = SYSTEM_PROMPT + "\n" + generate_questions(document)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text


# TEST THE PROJECT
if __name__ == "__main__":

    sample_document = """
    INTRODUCTION
    Artificial Intelligence is changing the world.

    APPLICATIONS
    AI is used in healthcare and education.

    ADVANTAGES
    AI improves productivity and saves time.

    CONCLUSION
    AI has an important role in the future.
    """

    # Step 2
    sections = split_sections(sample_document)

    for i, section in enumerate(sections, 1):
        print(f"\nSection {i}:")
        print(section)

    # Step 3
    print("\nGENERATING FINAL SUMMARY...")

    result = summarize_document(sections)

    print("\nFINAL SUMMARY:")
    print(result)

    # Step 4
    print("\nGENERATING KEY POINTS...")

    points = generate_key_points(result)

    print("\nIMPORTANT KEY POINTS:")
    print(points)

    # Step 5
    print("\nGENERATING QUIZ QUESTIONS...")

    questions = quiz_me(sample_document)

    print("\nQUIZ QUESTIONS WITH ANSWERS:")
    print(questions)

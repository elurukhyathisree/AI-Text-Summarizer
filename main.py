
import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env file
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

# Check API key
if not API_KEY:
    raise ValueError("API key not found. Please check your .env file.")

# Connect to Gemini
client = genai.Client(api_key=API_KEY)


# Function to summarize text
def summarize(text):
    prompt = f"""
    Summarize the following text in exactly 3 bullet points.
    Keep the summary simple, clear and meaningful.

    Text:
    {text}
    """

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    return response.text


# Function to handle errors
def safe_summarize(text):
    try:
        return summarize(text)

    except Exception as error:
        print("\nSorry! Something went wrong.")
        print("Error:", error)
        return None


# Main application
def main():

    print("\n================================")
    print("       AI TEXT SUMMARIZER")
    print("================================")

    while True:

        file_path = input(
            "\nEnter .txt file path (or type quit): "
        ).strip().strip('"')

        if file_path.lower() == "quit":
            print("\nThank you for using AI Text Summarizer!")
            break

        if not file_path.lower().endswith(".txt"):
            print("Please enter a .txt file.")
            continue

        try:
            # Read text file
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()

            if not text.strip():
                print("The file is empty!")
                continue

            print("\nGenerating summary... Please wait.")

            # Generate summary
            summary = safe_summarize(text)

            if summary:
                print("\n========== SUMMARY ==========")
                print(summary)
                print("=============================")

        except FileNotFoundError:
            print("\nFile not found! Check the file path.")

        except PermissionError:
            print("\nPermission denied! Check the file access.")

        except Exception as error:
            print("\nUnexpected error:", error)


# Run application
if __name__ == "__main__":
    main()

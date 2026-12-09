
from document import (
    split_sections,
    summarize_document,
    generate_key_points,
    quiz_me
)

from conversation import Conversation


# Main application
def main():

    print("\n========================================")
    print("          DOCUMIND AI")
    print("       AI DOCUMENT SUMMARIZER")
    print("========================================")

    while True:

        file_path = input(
            "\nEnter .txt file path (or type quit): "
        ).strip().strip('"')

        if file_path.lower() == "quit":
            print("\nThank you for using DocuMind AI!")
            break

        if not file_path.lower().endswith(".txt"):
            print("Please enter a .txt file.")
            continue

        try:
            # Read document
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()

            if not text.strip():
                print("The file is empty!")
                continue

            # STEP 2: Split document
            print("\nSplitting document into sections...")

            sections = split_sections(text)

            # STEP 3: Generate summary
            print("\nGenerating summary... Please wait.")

            summary = summarize_document(sections)

            print("\n========== DOCUMENT SUMMARY ==========")
            print(summary)

            # STEP 4: Extract key points
            print("\nGenerating important key points...")

            points = generate_key_points(summary)

            print("\n========== KEY POINTS ==========")
            print(points)

            # STEP 5: Generate quiz
            print("\nGenerating quiz questions...")

            quiz = quiz_me(text)

            print("\n========== QUIZ QUESTIONS ==========")
            print(quiz)

            # STEP 6: Interactive conversation
            chat = Conversation(text)

            print("\n========== DOCUMIND CHAT ==========")
            print("You can now ask questions about your document.")
            print("Type 'exit' to stop chatting.")

            while True:

                question = input("\nYou: ").strip()

                if question.lower() == "exit":
                    print("\nChat ended!")
                    break

                if not question:
                    print("Please enter a question.")
                    continue

                answer = chat.ask(question)

                print("\nDocuMind:", answer)

        except FileNotFoundError:
            print("\nFile not found! Check the file path.")

        except PermissionError:
            print("\nPermission denied! Check file access.")

        except Exception as error:
            print("\nSorry! Something went wrong.")
            print("Error:", error)


# Run application
if __name__ == "__main__":
    main()

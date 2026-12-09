
import os
from dotenv import load_dotenv
from google import genai

from prompts import SYSTEM_PROMPT

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)


class Conversation:

    def __init__(self, document):

        self.document = document
        self.history = []

    def ask(self, question):

        prompt = f"""
        {SYSTEM_PROMPT}

        Answer the user's question using the
        following document.

        If the answer is not available in the
        document, say so clearly.

        DOCUMENT:
        {self.document}

        PREVIOUS CONVERSATION:
        {self.history}

        USER QUESTION:
        {question}
        """

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        answer = response.text

        self.history.append({
            "question": question,
            "answer": answer
        })

        return answer


# Test Conversation
if __name__ == "__main__":

    sample_document = """
    Artificial Intelligence is changing the world.
    AI is used in healthcare and education.
    AI improves productivity and saves time.
    """

    chat = Conversation(sample_document)

    question = input("Ask a question about the document: ")

    answer = chat.ask(question)

    print("\nDocuMind Answer:")
    print(answer)

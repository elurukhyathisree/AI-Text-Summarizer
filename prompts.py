
SYSTEM_PROMPT = """
You are DocuMind, an intelligent document assistant.
Your role is to read documents, understand their content,
summarize information, extract key points, and generate
useful questions for students.

Always provide accurate, clear, and well-organized answers.
Do not add information that is not present in the document.
"""


def summarize(text):
    return f"""
    Summarize the following document clearly.
    Include all important information.

    Document:
    {text}
    """


def key_points(text):
    return f"""
    Extract 5-8 key points from the following document.
    Present them as clear bullet points.

    Document:
    {text}
    """


def generate_questions(text):
    return f"""
    Generate 3-5 questions with answers based on
    the following document.

    Make them useful for student revision.

    Document:
    {text}
    """

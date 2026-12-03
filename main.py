
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors


# ==================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY missing! Check your .env file."
    )


# ==================================
# 2. INITIALIZE GEMINI CLIENT
# ==================================

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


# ==================================
# 3. CREATE CHAT SESSION
# ==================================

chat = client.chats.create(
    model=MODEL,
    config={
        "system_instruction": (
            "You are a professional AI assistant "
            "and Python programming tutor. "
            "Explain concepts in beginner-friendly "
            "language with practical examples."
        )
    }
)


# ==================================
# 4. AI RESPONSE FUNCTION
# ==================================

def generate_response(user_input):

    max_attempts = 3

    for attempt in range(max_attempts):

        try:

            response = chat.send_message(
                user_input
            )

            return response.text

        except errors.APIError as error:

            status_code = getattr(error, "code", None)

            # Retry temporary server errors
            if status_code in (408, 429, 500, 502, 503, 504):

                if attempt < max_attempts - 1:

                    wait_time = 2 ** (attempt + 1)

                    print(
                        f"\nServer temporarily unavailable."
                        f" Retrying in {wait_time} seconds..."
                    )

                    time.sleep(wait_time)

                    continue

            print(f"\nAPI Error: {error}")
            return None

        except Exception as error:

            print(f"\nUnexpected Error: {error}")
            return None

    return None


# ==================================
# 5. MAIN CHAT APPLICATION
# ==================================

def main():

    print("=" * 45)
    print("       GEMINI AI CHATBOT")
    print("=" * 45)

    print(f"Model: {MODEL}")
    print("Type 'exit' to quit.")
    print("Type 'clear' to reset conversation.")

    print("=" * 45)

    while True:

        user_input = input("\nYou: ").strip()

        # Exit application
        if user_input.lower() == "exit":

            print("\nAI: Goodbye! Happy coding!")
            break

        # Empty input
        if not user_input:
            print("Please enter a message.")
            continue

        # Reset conversation
        if user_input.lower() == "clear":

            chat = client.chats.create(
                model=MODEL,
                config={
                    "system_instruction": (
                        "You are a helpful Python tutor. "
                        "Explain concepts simply."
                    )
                }
            )

            print("\nAI: Conversation cleared!")
            continue

        # Generate AI response
        print("\nAI is thinking...")

        answer = generate_response(user_input)

        if answer:
            print("\nGemini:", answer)


# ==================================
# 6. START APPLICATION
# ==================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\n\nChatbot stopped.")

"""
OCPP 1.6 Fine-Tuned Model Test Script
Tests the custom fine-tuned GPT-4o model for OCPP expertise.
"""

import os
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables from .env file
load_dotenv()

# Configuration from .env
API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

# OCPP System Prompt (same as used in training)
SYSTEM_PROMPT = """You are an expert on OCPP (Open Charge Point Protocol) version 1.6. You provide accurate, detailed information about OCPP 1.6 specifications, operations, message types, and implementation details for electric vehicle charging infrastructure."""


def create_client():
    """Create and return Azure OpenAI client."""
    if not API_KEY or API_KEY == "your-api-key-here":
        raise ValueError(
            "API key not configured!\n"
            "Please add your API key to the .env file.\n"
            "Find it in Azure Portal → Your OpenAI Resource → Keys and Endpoint"
        )
    
    return AzureOpenAI(
        api_version=API_VERSION,
        azure_endpoint=ENDPOINT,
        api_key=API_KEY,
    )


def test_single_question(client, question: str) -> str:
    """Send a single question to the model and return the response."""
    response = client.chat.completions.create(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        max_tokens=2048,
        temperature=0.7,
        top_p=1.0,
        model=DEPLOYMENT,
    )
    return response.choices[0].message.content


def test_streaming(client, question: str):
    """Stream the response for better UX."""
    print(f"\n📝 Question: {question}")
    print("=" * 60)
    print("🤖 Answer: ", end="")
    
    response = client.chat.completions.create(
        stream=True,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        max_tokens=2048,
        temperature=0.7,
        top_p=1.0,
        model=DEPLOYMENT,
    )
    
    full_response = ""
    for update in response:
        if update.choices and update.choices[0].delta.content:
            content = update.choices[0].delta.content
            print(content, end="", flush=True)
            full_response += content
    
    print("\n" + "=" * 60)
    return full_response


def run_test_suite(client):
    """Run a comprehensive test suite with OCPP questions."""
    
    test_questions = [
        # Basic concepts
        "What is the Heartbeat operation in OCPP 1.6?",
        
        # Technical details
        "What are the required fields in a StartTransaction.req message?",
        
        # Configuration
        "Explain the MeterValuesSampledData configuration key.",
        
        # Enumerations
        "What are the possible values for ChargePointStatus?",
        
        # Operations
        "How does the RemoteStartTransaction operation work?",
        
        # Edge cases / Implementation
        "What happens when a Charge Point goes offline during a transaction?",
    ]
    
    print("\n" + "🔌 " * 20)
    print("   OCPP 1.6 FINE-TUNED MODEL TEST SUITE")
    print("🔌 " * 20 + "\n")
    
    results = []
    for i, question in enumerate(test_questions, 1):
        print(f"\n[Test {i}/{len(test_questions)}]")
        response = test_streaming(client, question)
        results.append({"question": question, "answer": response})
        print()
    
    return results


def interactive_mode(client):
    """Interactive chat mode for testing custom questions."""
    print("\n" + "=" * 60)
    print("🔌 OCPP 1.6 Expert - Interactive Mode")
    print("=" * 60)
    print("Ask any question about OCPP 1.6. Type 'quit' to exit.\n")
    
    conversation = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not user_input:
            continue
        
        conversation.append({"role": "user", "content": user_input})
        
        print("OCPP Expert: ", end="", flush=True)
        
        response = client.chat.completions.create(
            stream=True,
            messages=conversation,
            max_tokens=2048,
            temperature=0.7,
            top_p=1.0,
            model=DEPLOYMENT,
        )
        
        full_response = ""
        for update in response:
            if update.choices and update.choices[0].delta.content:
                content = update.choices[0].delta.content
                print(content, end="", flush=True)
                full_response += content
        
        print("\n")
        conversation.append({"role": "assistant", "content": full_response})


def main():
    """Main entry point."""
    print("🚗⚡ OCPP 1.6 Fine-Tuned Model Tester")
    print("-" * 40)
    
    try:
        client = create_client()
        print("✅ Client created successfully!")
        print(f"📍 Endpoint: {ENDPOINT}")
        print(f"🤖 Deployment: {DEPLOYMENT}")
        
    except ValueError as e:
        print(f"❌ Error: {e}")
        return
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return
    
    print("\nChoose test mode:")
    print("1. Run test suite (predefined OCPP questions)")
    print("2. Interactive mode (ask your own questions)")
    print("3. Single question test")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        run_test_suite(client)
    elif choice == "2":
        interactive_mode(client)
    elif choice == "3":
        question = input("Enter your OCPP question: ")
        test_streaming(client, question)
    else:
        print("Invalid choice. Running test suite by default.")
        run_test_suite(client)
    
    client.close()


if __name__ == "__main__":
    main()

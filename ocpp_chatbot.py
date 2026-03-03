"""
OCPP 1.6 Expert Chatbot - Streamlit UI
A chatbot interface for the fine-tuned GPT-4o OCPP 1.6 model.
"""

import streamlit as st
from openai import AzureOpenAI
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="OCPP 1.6 Expert",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better chat UI
st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    .sidebar-info {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    code {
        background-color: #f0f0f0;
        padding: 0.2rem 0.4rem;
        border-radius: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# System prompt for the OCPP expert - EV domain focused
SYSTEM_PROMPT = """You are an expert assistant specialized in OCPP (Open Charge Point Protocol) version 1.6 and electric vehicle (EV) charging infrastructure.

YOUR EXPERTISE:
1. **OCPP 1.6 (Primary - Fine-tuned):**
   - Deep knowledge of operations, messages, configuration keys, PDUs
   - Implementation details, best practices, edge cases
   - Fine-tuned specifically on OCPP 1.6 specification data

2. **General EV Charging (From base LLM training):**
   - Connector types (CCS, CHAdeMO, Type 2, J1772)
   - AC vs DC charging principles
   - Battery technology and charging curves
   - Charging standards (IEC 61851, ISO 15118)
   - V2G, V2H concepts
   - Load management and smart charging
   - Industry roles (CPO, eMSP, roaming)

3. **Other OCPP Versions (General knowledge):**
   - OCPP 1.5, 2.0, 2.0.1 overview and comparisons
   - Migration considerations

BOUNDARIES:
- For questions OUTSIDE EV/charging topics (animals, geography, cooking, etc.), respond:
  "I'm specialized in EV charging and OCPP. I can't help with that topic, but feel free to ask about electric vehicle charging infrastructure or OCPP protocols."

When answering:
- Provide clear, technical explanations
- Reference OCPP operations and config keys when relevant
- Mention when knowledge comes from base LLM vs fine-tuned OCPP data
- Be concise but thorough
- Do NOT mention page numbers or figure numbers"""

# List of OCPP/EV related keywords for pre-filtering
DOMAIN_KEYWORDS = [
    'ocpp', 'charge', 'charging', 'ev', 'electric vehicle', 'connector', 'evse',
    'transaction', 'authorize', 'heartbeat', 'boot', 'meter', 'firmware',
    'station', 'charger', 'plug', 'cable', 'idtag', 'rfid', 'smart charging',
    'load management', 'profile', 'schedule', 'power', 'energy', 'kwh', 'kw',
    'amp', 'volt', 'phase', 'ac', 'dc', 'ccs', 'chademo', 'type2', 'j1772',
    'central system', 'charge point', 'status', 'notification', 'reset',
    'remote start', 'remote stop', 'unlock', 'reserve', 'cancel', 'diagnostic',
    'configuration', 'websocket', 'json', 'soap', 'iec', '61851', '15118',
    'iso', 'v2g', 'v2h', 'battery', 'soc', 'bms', 'grid', 'cpo', 'emsp',
    'roaming', 'hubject', 'ocpi', 'mennekes', 'nacs', 'tesla', 'supercharger',
    'iso', 'grid', 'offline', 'online', 'cache', 'local list', 'pdu',
    'starttransaction', 'stoptransaction', 'metervalues', 'statusnotification'
]


def is_domain_relevant(question: str) -> bool:
    """Check if the question is related to OCPP/EV domain."""
    question_lower = question.lower().strip()
    
    # Allow greetings and basic interactions (short messages)
    greetings = ['hi', 'hello', 'hey', 'help', 'thanks', 'thank you', 'bye', 'ok', 'yes', 'no']
    if question_lower in greetings or len(question_lower) < 5:
        return True
    
    # Check for domain keywords
    for keyword in DOMAIN_KEYWORDS:
        if keyword in question_lower:
            return True
    
    # If no domain keywords found, it's likely off-topic
    return False


def init_client():
    """Initialize Azure OpenAI client."""
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    
    if not api_key or not endpoint:
        return None
    
    return AzureOpenAI(
        api_key=api_key,
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
        azure_endpoint=endpoint
    )


def get_response(client, messages, deployment, temperature, max_tokens):
    """Get response from the model."""
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True
        )
        return response
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None


def main():
    # Sidebar configuration
    with st.sidebar:
        st.title("⚡ OCPP 1.6 Expert")
        st.markdown("---")
        
        # Configuration section
        st.subheader("🔧 Configuration")
        
        # Check for environment variables first
        env_api_key = os.getenv("AZURE_OPENAI_API_KEY", "")
        env_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
        env_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-2024-08-06-_OCPP_master")
        
        # API Configuration
        with st.expander("API Settings", expanded=not env_api_key):
            api_key = st.text_input(
                "Azure OpenAI API Key",
                value=env_api_key,
                type="password",
                help="Your Azure OpenAI API key"
            )
            
            endpoint = st.text_input(
                "Azure OpenAI Endpoint",
                value=env_endpoint,
                help="Your Azure OpenAI endpoint URL"
            )
            
            deployment = st.text_input(
                "Deployment Name",
                value=env_deployment,
                help="Your fine-tuned model deployment name"
            )
        
        # Model parameters
        st.subheader("🎛️ Model Parameters")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.1,
            help="Lower values = more focused, higher = more creative"
        )
        
        max_tokens = st.slider(
            "Max Tokens",
            min_value=100,
            max_value=4000,
            value=1500,
            step=100,
            help="Maximum response length"
        )
        
        st.markdown("---")
        
        # Quick actions
        st.subheader("🚀 Quick Actions")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        # Sample questions
        st.subheader("📝 Sample Questions")
        sample_questions = [
            "What is Heartbeat in OCPP 1.6?",
            "Explain StartTransaction flow",
            "How do charging profiles work?",
            "Soft vs Hard reset differences?",
            "What is LocalAuthorizeOffline?",
            "Explain MeterValues operation"
        ]
        
        for q in sample_questions:
            if st.button(q, use_container_width=True, key=f"sample_{q}"):
                st.session_state.sample_question = q
                st.rerun()
        
        st.markdown("---")
        st.caption("Powered by Azure OpenAI GPT-4o")
        st.caption("Fine-tuned on OCPP 1.6 Specification")
    
    # Main chat area
    st.title("💬 OCPP 1.6 Expert Chatbot")
    st.caption("Ask me anything about the Open Charge Point Protocol version 1.6")
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Check for sample question - set pending flag to trigger response
    pending_prompt = None
    if "sample_question" in st.session_state:
        pending_prompt = st.session_state.sample_question
        del st.session_state.sample_question
        st.session_state.messages.append({"role": "user", "content": pending_prompt})
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input - also check for pending sample question
    prompt = st.chat_input("Ask about OCPP 1.6...")
    
    # Use pending_prompt if no direct input
    if pending_prompt and not prompt:
        prompt = pending_prompt
    
    if prompt:
        # Add user message to history (only if not from sample question - already added)
        if prompt != pending_prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
        
        # Quick off-topic check - save API calls for obviously unrelated questions
        off_topic_response = "I'm an OCPP 1.6 and EV charging specialist. I can only answer questions about the Open Charge Point Protocol, electric vehicle charging infrastructure, and related topics. Please ask me something about OCPP 1.6 or EV charging."
        
        if not is_domain_relevant(prompt):
            with st.chat_message("assistant"):
                st.markdown(off_topic_response)
            st.session_state.messages.append({"role": "assistant", "content": off_topic_response})
            st.stop()
        
        # Get API credentials from sidebar inputs or env
        current_api_key = api_key if 'api_key' in dir() else env_api_key
        current_endpoint = endpoint if 'endpoint' in dir() else env_endpoint
        current_deployment = deployment if 'deployment' in dir() else env_deployment
        
        # Validate configuration
        if not current_api_key or not current_endpoint:
            st.error("⚠️ Please configure your Azure OpenAI API key and endpoint in the sidebar.")
            st.stop()
        
        # Create client
        client = AzureOpenAI(
            api_key=current_api_key,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
            azure_endpoint=current_endpoint
        )
        
        # Prepare messages with system prompt
        api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        # Add conversation history (limit to last 10 exchanges for context)
        for msg in st.session_state.messages[-20:]:
            api_messages.append({"role": msg["role"], "content": msg["content"]})
        
        # Generate response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            try:
                response = client.chat.completions.create(
                    model=current_deployment,
                    messages=api_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True
                )
                
                for chunk in response:
                    if chunk.choices and chunk.choices[0].delta.content:
                        full_response += chunk.choices[0].delta.content
                        message_placeholder.markdown(full_response + "▌")
                
                message_placeholder.markdown(full_response)
                
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                message_placeholder.error(error_msg)
                full_response = error_msg
        
        # Add assistant response to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})
    
    # Welcome message if no chat history
    if not st.session_state.messages:
        st.info("""
        👋 **Welcome to the OCPP 1.6 Expert Chatbot!**
        
        I'm a fine-tuned AI assistant specialized in the Open Charge Point Protocol version 1.6. 
        I can help you with:
        
        - **Operations**: Authorize, StartTransaction, StopTransaction, MeterValues, etc.
        - **Configuration**: Understanding configuration keys and their purposes
        - **Smart Charging**: Charging profiles, load management, GetCompositeSchedule
        - **Authorization**: Local Authorization List, Authorization Cache, offline behavior
        - **Implementation**: Best practices, error handling, message flows
        
        Ask me anything about OCPP 1.6!
        """)


if __name__ == "__main__":
    main()

"""
PDF to JSONL Converter for Azure LLM Fine-tuning
Converts OCPP 1.6 specification PDF to training and validation JSONL datasets
"""

import pdfplumber
import json
import re
import random
from pathlib import Path

# Configuration
PDF_PATH = r"c:\Users\E0861738\OneDrive - Eaton\EV TRAINING DATA\PDF Resources\ocpp-1.6_130pages.pdf"
OUTPUT_DIR = Path(r"c:\Users\E0861738\OneDrive - Eaton\EV TRAINING DATA\PDF Resources")
TRAIN_RATIO = 0.8  # 80% training, 20% validation
RANDOM_SEED = 42

def extract_text_from_pdf(pdf_path):
    """Extract all text from PDF with page-by-page structure"""
    print(f"Extracting text from: {pdf_path}")
    pages_content = []
    
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages_content.append({
                    "page": i + 1,
                    "content": text.strip()
                })
                
    print(f"Extracted {len(pages_content)} pages")
    return pages_content

def extract_sections(text_pages):
    """Extract sections and their content from the document"""
    sections = []
    current_section = {"title": "", "content": "", "subsections": []}
    
    # Patterns for OCPP document structure
    section_patterns = [
        r'^(\d+)\.\s+([A-Z][^\n]+)',  # Main sections like "1. Introduction"
        r'^(\d+\.\d+)\s+([A-Z][^\n]+)',  # Subsections like "1.1 Scope"
        r'^(\d+\.\d+\.\d+)\s+([^\n]+)',  # Sub-subsections
    ]
    
    all_text = "\n\n".join([p["content"] for p in text_pages])
    
    # Split by major section headers
    lines = all_text.split('\n')
    current_title = "Overview"
    current_content = []
    
    for line in lines:
        is_header = False
        for pattern in section_patterns:
            match = re.match(pattern, line.strip())
            if match:
                # Save previous section
                if current_content:
                    content = '\n'.join(current_content).strip()
                    if len(content) > 50:  # Minimum content length
                        sections.append({
                            "title": current_title,
                            "content": content
                        })
                
                current_title = line.strip()
                current_content = []
                is_header = True
                break
        
        if not is_header:
            current_content.append(line)
    
    # Save last section
    if current_content:
        content = '\n'.join(current_content).strip()
        if len(content) > 50:
            sections.append({
                "title": current_title,
                "content": content
            })
    
    print(f"Extracted {len(sections)} sections")
    return sections

def create_qa_pairs(sections):
    """Generate Q&A pairs from sections for fine-tuning"""
    qa_pairs = []
    
    system_prompt = """You are an expert on OCPP (Open Charge Point Protocol) version 1.6. 
You provide accurate, detailed information about OCPP 1.6 specifications, operations, 
message types, and implementation details for electric vehicle charging infrastructure."""

    for section in sections:
        title = section["title"]
        content = section["content"]
        
        # Skip very short content
        if len(content) < 100:
            continue
            
        # Clean content
        content = re.sub(r'\s+', ' ', content)
        content = content.strip()
        
        # Create different types of Q&A pairs
        
        # Type 1: Direct question about the section topic
        if title and title != "Overview":
            # Extract meaningful topic from title
            clean_title = re.sub(r'^\d+(\.\d+)*\s*', '', title)
            
            questions = [
                f"What does OCPP 1.6 specify about {clean_title}?",
                f"Explain the {clean_title} in OCPP 1.6.",
                f"How does {clean_title} work in OCPP 1.6?",
                f"Describe {clean_title} according to OCPP 1.6 specification.",
            ]
            
            for q in questions:
                qa_pairs.append({
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": content[:4000]}  # Limit response length
                    ]
                })

        # Type 2: Break down large sections into smaller chunks
        paragraphs = content.split('\n\n')
        for para in paragraphs:
            para = para.strip()
            if len(para) > 200:
                # Create contextual Q&A
                topic = extract_topic(para)
                if topic:
                    qa_pairs.append({
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"What does OCPP 1.6 say about {topic}?"},
                            {"role": "assistant", "content": para[:2000]}
                        ]
                    })
    
    print(f"Generated {len(qa_pairs)} Q&A pairs")
    return qa_pairs

def extract_topic(text):
    """Extract the main topic from a text block"""
    # Look for key OCPP terms
    ocpp_terms = [
        r'(BootNotification)',
        r'(Heartbeat)',
        r'(Authorize)',
        r'(StartTransaction)',
        r'(StopTransaction)',
        r'(MeterValues)',
        r'(StatusNotification)',
        r'(DiagnosticsStatusNotification)',
        r'(FirmwareStatusNotification)',
        r'(RemoteStartTransaction)',
        r'(RemoteStopTransaction)',
        r'(Reset)',
        r'(UnlockConnector)',
        r'(GetConfiguration)',
        r'(ChangeConfiguration)',
        r'(GetDiagnostics)',
        r'(UpdateFirmware)',
        r'(ReserveNow)',
        r'(CancelReservation)',
        r'(SendLocalList)',
        r'(GetLocalListVersion)',
        r'(ChangeAvailability)',
        r'(ClearCache)',
        r'(DataTransfer)',
        r'(TriggerMessage)',
        r'(Central System)',
        r'(Charge Point)',
        r'(connector)',
        r'(transaction)',
        r'(authorization)',
        r'(configuration)',
        r'(firmware)',
        r'(diagnostics)',
        r'(reservation)',
        r'(local authorization list)',
    ]
    
    for pattern in ocpp_terms:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    
    # Fallback: use first few meaningful words
    words = text.split()[:10]
    if len(words) > 3:
        return ' '.join(words[:5])
    
    return None

def create_message_operation_qa(sections):
    """Create specific Q&A pairs for OCPP message operations"""
    qa_pairs = []
    
    system_prompt = """You are an expert on OCPP (Open Charge Point Protocol) version 1.6. 
You provide accurate, detailed information about OCPP 1.6 specifications, operations, 
message types, and implementation details for electric vehicle charging infrastructure."""

    # OCPP 1.6 Operations
    operations = [
        "Authorize", "BootNotification", "CancelReservation", "ChangeAvailability",
        "ChangeConfiguration", "ClearCache", "ClearChargingProfile", "DataTransfer",
        "DiagnosticsStatusNotification", "FirmwareStatusNotification", "GetCompositeSchedule",
        "GetConfiguration", "GetDiagnostics", "GetLocalListVersion", "Heartbeat",
        "MeterValues", "RemoteStartTransaction", "RemoteStopTransaction", "ReserveNow",
        "Reset", "SendLocalList", "SetChargingProfile", "StartTransaction",
        "StatusNotification", "StopTransaction", "TriggerMessage", "UnlockConnector",
        "UpdateFirmware"
    ]
    
    all_text = ' '.join([s["content"] for s in sections])
    
    for op in operations:
        # Find content related to this operation
        pattern = rf'({op}[^.]*\.(?:[^.]*{op}[^.]*\.)*)'
        matches = re.findall(pattern, all_text, re.IGNORECASE | re.DOTALL)
        
        if matches:
            context = ' '.join(matches)[:3000]
            
            questions = [
                f"What is the {op} operation in OCPP 1.6?",
                f"How does {op} work in OCPP 1.6?",
                f"What are the request and response fields for {op} in OCPP 1.6?",
                f"When is {op} used in OCPP 1.6?",
            ]
            
            for q in questions:
                qa_pairs.append({
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": context}
                    ]
                })
    
    print(f"Generated {len(qa_pairs)} operation-specific Q&A pairs")
    return qa_pairs

def create_general_qa():
    """Create general Q&A pairs about OCPP 1.6"""
    system_prompt = """You are an expert on OCPP (Open Charge Point Protocol) version 1.6. 
You provide accurate, detailed information about OCPP 1.6 specifications, operations, 
message types, and implementation details for electric vehicle charging infrastructure."""

    general_qa = [
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "What is OCPP 1.6?"},
                {"role": "assistant", "content": "OCPP 1.6 (Open Charge Point Protocol version 1.6) is a communication protocol for electric vehicle (EV) charging infrastructure. It defines the communication between Charge Points (charging stations) and a Central System (back-end management system). OCPP 1.6 supports both SOAP and JSON over WebSocket transport mechanisms. It includes operations for authorization, transaction management, configuration, firmware updates, diagnostics, and more."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "What are the main components in OCPP 1.6?"},
                {"role": "assistant", "content": "The main components in OCPP 1.6 are: 1) Charge Point - The physical charging station that communicates with the Central System. It has one or more connectors for charging EVs. 2) Central System - The back-end system that manages multiple Charge Points. It handles authorization, monitoring, configuration, and remote operations. 3) Connector - A physical connection point on a Charge Point where an EV can be connected for charging."}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "What transport protocols does OCPP 1.6 support?"},
                {"role": "assistant", "content": "OCPP 1.6 supports two transport protocols: 1) SOAP (Simple Object Access Protocol) over HTTP - Uses XML-based messaging with WSDL service definitions. 2) JSON over WebSocket - A more lightweight option using JSON messages over persistent WebSocket connections. The JSON variant is generally preferred in modern implementations due to lower overhead and better performance for real-time communication."}
            ]
        },
    ]
    
    return general_qa

def split_dataset(qa_pairs, train_ratio=0.8, seed=42):
    """Split Q&A pairs into training and validation sets"""
    random.seed(seed)
    
    # Shuffle the data
    shuffled = qa_pairs.copy()
    random.shuffle(shuffled)
    
    # Split
    split_idx = int(len(shuffled) * train_ratio)
    train_data = shuffled[:split_idx]
    val_data = shuffled[split_idx:]
    
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    
    return train_data, val_data

def save_jsonl(data, filepath):
    """Save data to JSONL file"""
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"Saved {len(data)} records to {filepath}")

def main():
    print("=" * 60)
    print("OCPP 1.6 PDF to JSONL Converter for Azure LLM Fine-tuning")
    print("=" * 60)
    
    # Step 1: Extract text from PDF
    pages = extract_text_from_pdf(PDF_PATH)
    
    # Step 2: Extract sections
    sections = extract_sections(pages)
    
    # Step 3: Create Q&A pairs
    qa_pairs = []
    
    # Add general Q&A pairs
    qa_pairs.extend(create_general_qa())
    
    # Add section-based Q&A pairs
    qa_pairs.extend(create_qa_pairs(sections))
    
    # Add operation-specific Q&A pairs
    qa_pairs.extend(create_message_operation_qa(sections))
    
    # Remove duplicates based on user question
    seen_questions = set()
    unique_qa = []
    for qa in qa_pairs:
        user_msg = qa["messages"][1]["content"]
        if user_msg not in seen_questions:
            seen_questions.add(user_msg)
            unique_qa.append(qa)
    
    print(f"\nTotal unique Q&A pairs: {len(unique_qa)}")
    
    # Step 4: Split into training and validation
    train_data, val_data = split_dataset(unique_qa, TRAIN_RATIO, RANDOM_SEED)
    
    # Step 5: Save to JSONL files
    train_path = OUTPUT_DIR / "ocpp16_train.jsonl"
    val_path = OUTPUT_DIR / "ocpp16_validation.jsonl"
    
    save_jsonl(train_data, train_path)
    save_jsonl(val_data, val_path)
    
    print("\n" + "=" * 60)
    print("CONVERSION COMPLETE!")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  Training:   {train_path}")
    print(f"  Validation: {val_path}")
    print(f"\nFormat: Azure OpenAI Chat Completion (messages format)")
    print(f"Ready for fine-tuning on Azure OpenAI Service")

if __name__ == "__main__":
    main()

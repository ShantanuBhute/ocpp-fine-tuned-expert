"""
Enhanced PDF to JSONL Converter for Azure LLM Fine-tuning
Generates 500+ high-quality Q&A pairs from OCPP 1.6 specification
"""

import pdfplumber
import json
import re
import random
from pathlib import Path

# Configuration
PDF_PATH = r"c:\Users\E0861738\OneDrive - Eaton\EV TRAINING DATA\PDF Resources\ocpp-1.6_130pages.pdf"
OUTPUT_DIR = Path(r"c:\Users\E0861738\OneDrive - Eaton\EV TRAINING DATA\PDF Resources")
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

SYSTEM_PROMPT = """You are an expert on OCPP (Open Charge Point Protocol) version 1.6. You provide accurate, detailed information about OCPP 1.6 specifications, operations, message types, and implementation details for electric vehicle charging infrastructure."""

def extract_text_from_pdf(pdf_path):
    """Extract all text from PDF with page-by-page structure"""
    print(f"Extracting text from: {pdf_path}")
    full_text = ""
    
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                full_text += f'==PAGE {i+1}==\n' + text + '\n'
    
    print(f"Extracted {len(pdf.pages)} pages")
    return full_text

def clean_text(text):
    """Clean and normalize text"""
    text = re.sub(r' +', ' ', text)  # Remove multiple spaces
    text = re.sub(r'\n{3,}', '\n\n', text)  # Remove multiple newlines
    text = re.sub(r'\n\d+\s*$', '', text, flags=re.MULTILINE)  # Remove page numbers
    text = re.sub(r'^OCPP 1\.6.*$', '', text, flags=re.MULTILINE)  # Remove headers
    return text.strip()

def extract_sections(text):
    """Extract structured sections from the document"""
    sections = []
    section_pattern = r'(?:^|\n)(\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z\s]+)\n'
    matches = list(re.finditer(section_pattern, text))
    
    for i, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        content = text[start:end].strip()
        
        if len(content) > 100:
            sections.append({
                "title": title,
                "content": clean_text(content)
            })
    
    return sections

def generate_qa_pairs(sections):
    """Generate 500+ Q&A pairs from sections"""
    qa_pairs = []
    
    for section in sections:
        title = section["title"]
        content = section["content"]
        
        # Skip very short sections
        if len(content) < 100:
            continue
        
        # Generate Q&A pairs for each section
        questions = [
            f"What does OCPP 1.6 specify about {title}?",
            f"Explain the {title} in OCPP 1.6.",
            f"How does {title} work in OCPP 1.6?",
            f"Describe {title} according to OCPP 1.6 specification.",
        ]
        
        for q in questions:
            qa_pairs.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": content[:4000]}  # Limit response length
                ]
            })
        
        # Break down content into smaller chunks for additional Q&A
        paragraphs = content.split('\n\n')
        for para in paragraphs:
            para = para.strip()
            if len(para) > 200:
                qa_pairs.append({
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"What does this section say about {title}?"},
                        {"role": "assistant", "content": para[:2000]}
                    ]
                })
    
    print(f"Generated {len(qa_pairs)} Q&A pairs")
    return qa_pairs

def split_dataset(qa_pairs, train_ratio=0.8, seed=42):
    """Split Q&A pairs into training and validation sets"""
    random.seed(seed)
    shuffled = qa_pairs.copy()
    random.shuffle(shuffled)
    
    split_idx = int(len(shuffled) * train_ratio)
    train_data = shuffled[:split_idx]
    val_data = shuffled[split_idx:]
    
    return train_data, val_data

def save_jsonl(data, filepath):
    """Save data to JSONL file"""
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"Saved {len(data)} records to {filepath}")

def main():
    print("=" * 70)
    print("Enhanced OCPP 1.6 PDF to JSONL Converter for Azure LLM Fine-tuning")
    print("=" * 70)
    
    # Step 1: Extract text from PDF
    text = extract_text_from_pdf(PDF_PATH)
    
    # Step 2: Extract sections
    sections = extract_sections(text)
    print(f"Extracted {len(sections)} sections")
    
    # Step 3: Generate Q&A pairs
    qa_pairs = generate_qa_pairs(sections)
    
    # Step 4: Split into training and validation
    train_data, val_data = split_dataset(qa_pairs, TRAIN_RATIO, RANDOM_SEED)
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    
    # Step 5: Save to JSONL files
    train_path = OUTPUT_DIR / "ocpp16_train.jsonl"
    val_path = OUTPUT_DIR / "ocpp16_validation.jsonl"
    
    save_jsonl(train_data, train_path)
    save_jsonl(val_data, val_path)
    
    print("\n" + "=" * 70)
    print("CONVERSION COMPLETE!")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  Training:   {train_path}")
    print(f"  Validation: {val_path}")
    print(f"\nFormat: Azure OpenAI Chat Completion (messages format)")

if __name__ == "__main__":
    main()

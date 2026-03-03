"""
Enhanced PDF to JSONL Converter for Azure LLM Fine-tuning
Better content extraction and Q&A generation for OCPP 1.6 specification
"""

import pdfplumber
import json
import re
import random
from pathlib import Path
from collections import defaultdict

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
                full_text += text + "\n\n"
                
    print(f"Extracted {len(pdf.pages)} pages")
    return full_text

def clean_text(text):
    """Clean and normalize text"""
    # Remove multiple spaces
    text = re.sub(r' +', ' ', text)
    # Remove multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove page numbers and headers
    text = re.sub(r'\n\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^OCPP 1\.6.*$', '', text, flags=re.MULTILINE)
    return text.strip()

def extract_structured_content(text):
    """Extract structured content from OCPP document"""
    sections = []
    
    # Pattern for main section headers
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

def create_comprehensive_qa_pairs(text):
    """Generate comprehensive Q&A pairs from the document"""
    qa_pairs = []
    
    # 1. General OCPP concepts
    general_qa = [
        {
            "q": "What is OCPP 1.6?",
            "a": "OCPP 1.6 (Open Charge Point Protocol version 1.6) is an open communication protocol that enables standardized communication between Electric Vehicle (EV) charging stations (Charge Points) and back-end management systems (Central System). It supports SOAP over HTTP and JSON over WebSocket as transport mechanisms, allowing for remote management, monitoring, authorization, and control of charging infrastructure."
        },
        {
            "q": "What are the main components in OCPP 1.6 architecture?",
            "a": "The OCPP 1.6 architecture consists of three main components: 1) Charge Point - The physical charging station that provides electrical energy to EVs and communicates with the Central System; 2) Central System - The back-end server that manages multiple Charge Points, handles authorization, monitors charging sessions, and processes transactions; 3) Connector - A physical plug/socket on a Charge Point where an EV connects for charging."
        },
        {
            "q": "What transport protocols does OCPP 1.6 support?",
            "a": "OCPP 1.6 supports two transport protocols: 1) SOAP over HTTP/HTTPS - Uses XML-based SOAP messages with WSDL service definitions; 2) JSON over WebSocket - Uses lightweight JSON messages over persistent WebSocket connections (wss://). The JSON/WebSocket variant is more commonly used in modern implementations due to lower overhead and real-time bidirectional communication."
        },
        {
            "q": "How does authentication work in OCPP 1.6?",
            "a": "In OCPP 1.6, authentication is primarily handled through the Authorize operation. When a user presents an identifier (like an RFID card), the Charge Point sends an Authorize.req to the Central System with the idTag. The Central System responds with authorization status (Accepted, Blocked, Expired, Invalid, or ConcurrentTx) and optionally a parentIdTag for group authorization. Local authorization lists can also be used for offline authorization."
        },
        {
            "q": "What is the difference between OCPP-S and OCPP-J?",
            "a": "OCPP-S refers to the SOAP-based transport using XML over HTTP/HTTPS, while OCPP-J refers to JSON-based transport over WebSocket. OCPP-J is more lightweight with smaller message sizes and maintains a persistent connection for real-time communication. OCPP-S uses request-response over HTTP with XML, which has more overhead but may be preferred in some enterprise environments."
        },
    ]
    
    for item in general_qa:
        qa_pairs.append(create_message_format(item["q"], item["a"]))
    
    # 2. OCPP Operations
    operations_qa = [
        {
            "q": "What is BootNotification in OCPP 1.6?",
            "a": "BootNotification is the first message a Charge Point sends to the Central System after starting up. The request contains chargePointVendor, chargePointModel, and optionally serialNumber, firmwareVersion, iccid, imsi, meterType, and meterSerialNumber. The Central System responds with current time, heartbeat interval, and a status (Accepted, Pending, or Rejected). If Accepted, the Charge Point is registered; if Pending, the CP waits the specified interval before retrying."
        },
        {
            "q": "How does the Heartbeat operation work in OCPP 1.6?",
            "a": "The Heartbeat operation is used by a Charge Point to let the Central System know it is still connected. The Charge Point sends a Heartbeat.req (with no parameters) at the interval specified in the BootNotification response. The Central System responds with Heartbeat.conf containing the current time, which allows the Charge Point to synchronize its internal clock."
        },
        {
            "q": "What is the Authorize operation in OCPP 1.6?",
            "a": "The Authorize operation is used to verify whether an identifier (idTag) is authorized to start a charging session. The Charge Point sends Authorize.req with the idTag, and the Central System responds with idTagInfo containing the authorization status (Accepted, Blocked, Expired, Invalid, or ConcurrentTx), an optional expiryDate, and parentIdTag for group authorization."
        },
        {
            "q": "How do StartTransaction and StopTransaction work in OCPP 1.6?",
            "a": "StartTransaction is sent by the Charge Point when a charging session begins. It includes connectorId, idTag, meterStart, timestamp, and optional reservationId. The Central System responds with transactionId and idTagInfo. StopTransaction is sent when charging ends, containing transactionId, meterStop, timestamp, and optionally idTag and transactionData (meter values). The response confirms the transaction was processed."
        },
        {
            "q": "What is MeterValues in OCPP 1.6?",
            "a": "MeterValues is used to send sampled meter readings from the Charge Point to the Central System. It can be sent during a transaction or for monitoring purposes. The request includes connectorId and an array of meterValue objects, each containing timestamp and sampledValue array with measurand, context, format, location, unit, and value fields. Common measurands include Energy.Active.Import.Register, Power.Active.Import, and Current.Import."
        },
        {
            "q": "How does StatusNotification work in OCPP 1.6?",
            "a": "StatusNotification informs the Central System about the current status of a connector or the Charge Point. The request contains connectorId (0 for Charge Point, >0 for specific connector), errorCode, status, timestamp, and optional info, vendorId, and vendorErrorCode. Possible status values include Available, Preparing, Charging, SuspendedEV, SuspendedEVSE, Finishing, Reserved, Unavailable, and Faulted."
        },
        {
            "q": "What is RemoteStartTransaction in OCPP 1.6?",
            "a": "RemoteStartTransaction allows the Central System to remotely start a charging session on a Charge Point. The request includes idTag and optionally connectorId and chargingProfile. The Charge Point responds with status (Accepted or Rejected). If Accepted, the Charge Point starts the session as if the idTag was presented locally, sending StartTransaction when charging begins."
        },
        {
            "q": "How does RemoteStopTransaction work in OCPP 1.6?",
            "a": "RemoteStopTransaction allows the Central System to remotely stop an ongoing charging transaction. The request contains the transactionId to stop. The Charge Point responds with status (Accepted or Rejected). If Accepted, the Charge Point stops the transaction and sends StopTransaction.req to the Central System with the transaction details."
        },
        {
            "q": "What is UnlockConnector in OCPP 1.6?",
            "a": "UnlockConnector is used by the Central System to unlock a connector on the Charge Point, typically when a user cannot physically unplug their vehicle. The request contains connectorId. The Charge Point attempts to unlock and responds with status (Unlocked, UnlockFailed, or NotSupported). This operation is useful for emergency situations or when the connector lock mechanism is stuck."
        },
        {
            "q": "How does Reset work in OCPP 1.6?",
            "a": "The Reset operation allows the Central System to restart a Charge Point remotely. The request contains a type field with values 'Hard' or 'Soft'. A Hard reset immediately restarts the Charge Point (not recommended during active transactions). A Soft reset allows ongoing transactions to complete before restarting. The Charge Point responds with status (Accepted or Rejected)."
        },
        {
            "q": "What is ChangeAvailability in OCPP 1.6?",
            "a": "ChangeAvailability allows the Central System to change the availability of a Charge Point or specific connector. The request contains connectorId (0 for entire Charge Point) and type (Operative or Inoperative). If set to Inoperative, the connector/Charge Point will not accept new transactions. The response status can be Accepted, Rejected, or Scheduled (if transactions are ongoing)."
        },
        {
            "q": "How does GetConfiguration work in OCPP 1.6?",
            "a": "GetConfiguration retrieves the current configuration from a Charge Point. The Central System can request specific keys or all keys (by omitting the key parameter). The response contains configurationKey array (with key, readonly, value) and unknownKey array for unrecognized keys. Configuration keys control behavior like connection timeout, meter sampling interval, and supported features."
        },
        {
            "q": "What is ChangeConfiguration in OCPP 1.6?",
            "a": "ChangeConfiguration allows the Central System to modify a configuration setting on the Charge Point. The request contains key and value. The response status is Accepted (changed), Rejected (not supported or invalid), RebootRequired (change applied after reboot), or NotSupported. Common configurable keys include HeartbeatInterval, ConnectionTimeOut, and MeterValueSampleInterval."
        },
        {
            "q": "How does ClearCache work in OCPP 1.6?",
            "a": "ClearCache instructs the Charge Point to clear its authorization cache, which stores previously authorized idTags for offline use. The Central System sends ClearCache.req with no parameters. The Charge Point clears the cache and responds with status Accepted or Rejected. This is useful when authorization data has changed and the cache needs to be refreshed."
        },
        {
            "q": "What is the DataTransfer operation in OCPP 1.6?",
            "a": "DataTransfer is a vendor-specific extension mechanism allowing custom data exchange between Charge Point and Central System. It can be initiated by either party. The request contains vendorId, messageId (optional), and data (optional). The response includes status (Accepted, Rejected, UnknownMessageId, UnknownVendorId) and optional data. This enables proprietary functionality while maintaining OCPP compliance."
        },
        {
            "q": "How does ReserveNow work in OCPP 1.6?",
            "a": "ReserveNow allows the Central System to reserve a connector for a specific user. The request contains connectorId, expiryDate, idTag, reservationId, and optionally parentIdTag. The Charge Point reserves the connector and responds with status (Accepted, Faulted, Occupied, Rejected, or Unavailable). The reservation expires at expiryDate or when the user starts charging with the matching idTag."
        },
        {
            "q": "What is CancelReservation in OCPP 1.6?",
            "a": "CancelReservation allows the Central System to cancel an existing reservation. The request contains the reservationId to cancel. The Charge Point releases the reserved connector and responds with status (Accepted or Rejected). After cancellation, the connector becomes available for other users."
        },
        {
            "q": "How does UpdateFirmware work in OCPP 1.6?",
            "a": "UpdateFirmware initiates a firmware update on the Charge Point. The request contains location (URI of firmware), retries (optional), retrieveDate (when to download), and retryInterval. The Charge Point downloads and installs the firmware, sending FirmwareStatusNotification messages (Downloading, Downloaded, Installing, Installed, InstallationFailed, etc.) to report progress."
        },
        {
            "q": "What is GetDiagnostics in OCPP 1.6?",
            "a": "GetDiagnostics requests the Charge Point to upload diagnostic logs to a specified location. The request contains location (upload URI), retries, retryInterval, startTime, and stopTime (optional time range for logs). The Charge Point uploads diagnostics and sends DiagnosticsStatusNotification messages (Idle, Uploading, Uploaded, UploadFailed) to report status."
        },
        {
            "q": "How does TriggerMessage work in OCPP 1.6?",
            "a": "TriggerMessage allows the Central System to request the Charge Point to send a specific message immediately. The request contains requestedMessage (BootNotification, DiagnosticsStatusNotification, FirmwareStatusNotification, Heartbeat, MeterValues, or StatusNotification) and optional connectorId. This is useful for polling status without waiting for scheduled messages."
        },
        {
            "q": "What is SendLocalList in OCPP 1.6?",
            "a": "SendLocalList sends or updates the local authorization list on a Charge Point for offline authorization. The request contains listVersion, localAuthorizationList (array of idTag and idTagInfo), and updateType (Differential or Full). Differential adds/updates entries; Full replaces the entire list. The response indicates Accepted, Failed, NotSupported, or VersionMismatch."
        },
        {
            "q": "How does GetLocalListVersion work in OCPP 1.6?",
            "a": "GetLocalListVersion retrieves the current version number of the local authorization list stored on the Charge Point. The Central System sends GetLocalListVersion.req with no parameters. The Charge Point responds with listVersion (integer). Version 0 means empty list, -1 means not supported. This helps the Central System determine if the list needs updating."
        },
    ]
    
    for item in operations_qa:
        qa_pairs.append(create_message_format(item["q"], item["a"]))
    
    # 3. Charging Profiles
    charging_profiles_qa = [
        {
            "q": "What are Charging Profiles in OCPP 1.6?",
            "a": "Charging Profiles in OCPP 1.6 define charging schedules and power limits for charging sessions. They consist of stackLevel (priority), chargingProfilePurpose (ChargePointMaxProfile, TxDefaultProfile, TxProfile), chargingProfileKind (Absolute, Recurring, Relative), recurrencyKind (Daily, Weekly), validFrom/validTo timestamps, and chargingSchedule containing the actual power/current limits over time periods."
        },
        {
            "q": "What is SetChargingProfile in OCPP 1.6?",
            "a": "SetChargingProfile allows the Central System to set a charging profile on a connector. The request contains connectorId and csChargingProfiles (the profile to set). The Charge Point validates and applies the profile, responding with status (Accepted, Rejected, or NotSupported). Profiles can limit power/current based on time schedules or grid requirements (smart charging)."
        },
        {
            "q": "How does ClearChargingProfile work in OCPP 1.6?",
            "a": "ClearChargingProfile removes charging profiles from a Charge Point. The request can specify id (specific profile), connectorId, chargingProfilePurpose, and stackLevel to filter which profiles to clear. The Charge Point removes matching profiles and responds with status Accepted (at least one cleared) or Unknown (none matched). This is used to cancel smart charging restrictions."
        },
        {
            "q": "What is GetCompositeSchedule in OCPP 1.6?",
            "a": "GetCompositeSchedule requests the Charge Point to calculate the combined effect of all active charging profiles for a connector. The request contains connectorId, duration (seconds to calculate), and optional chargingRateUnit (W or A). The response includes a composite schedule showing the effective power/current limits at each time period, useful for understanding actual charging capacity."
        },
    ]
    
    for item in charging_profiles_qa:
        qa_pairs.append(create_message_format(item["q"], item["a"]))
    
    # 4. Status and Error Handling
    status_qa = [
        {
            "q": "What connector statuses are defined in OCPP 1.6?",
            "a": "OCPP 1.6 defines these connector statuses: Available (ready for new session), Preparing (cable connected, not yet charging), Charging (energy being transferred), SuspendedEV (charging paused by vehicle), SuspendedEVSE (charging paused by charger), Finishing (transaction ending, connector may still be locked), Reserved (reserved for specific user), Unavailable (not available for charging), and Faulted (error condition)."
        },
        {
            "q": "What error codes are available in StatusNotification?",
            "a": "OCPP 1.6 StatusNotification includes these error codes: ConnectorLockFailure, EVCommunicationError, GroundFailure, HighTemperature, InternalError, LocalListConflict, NoError, OtherError, OverCurrentFailure, OverVoltage, PowerMeterFailure, PowerSwitchFailure, ReaderFailure, ResetFailure, UnderVoltage, and WeakSignal. Each indicates a specific fault condition."
        },
        {
            "q": "What authorization statuses exist in OCPP 1.6?",
            "a": "IdTagInfo in OCPP 1.6 can have these authorization statuses: Accepted (identifier valid, charging allowed), Blocked (identifier blocked by Central System), Expired (identifier expired), Invalid (identifier unknown), and ConcurrentTx (identifier already in active transaction elsewhere). The status determines whether a charging session can start or continue."
        },
    ]
    
    for item in status_qa:
        qa_pairs.append(create_message_format(item["q"], item["a"]))
    
    # 5. Configuration Keys
    config_qa = [
        {
            "q": "What are the important configuration keys in OCPP 1.6?",
            "a": "Key OCPP 1.6 configuration parameters include: HeartbeatInterval (seconds between heartbeats), ConnectionTimeOut (seconds waiting for cable connection), MeterValueSampleInterval (seconds between meter readings), ClockAlignedDataInterval (aligned sampling interval), LocalAuthorizeOffline (allow offline authorization), LocalPreAuthorize (pre-authorize before connection), AuthorizationCacheEnabled (enable caching), and WebSocketPingInterval (WebSocket keep-alive)."
        },
        {
            "q": "How does local authorization work in OCPP 1.6?",
            "a": "Local authorization in OCPP 1.6 allows Charge Points to authorize users without contacting the Central System. It uses: 1) Authorization Cache - stores previously authorized idTags with their status and expiry; 2) Local Authorization List - a managed list sent via SendLocalList. Configuration keys LocalAuthorizeOffline and LocalPreAuthorize control behavior. This ensures charging works even when connectivity is lost."
        },
    ]
    
    for item in config_qa:
        qa_pairs.append(create_message_format(item["q"], item["a"]))
    
    # 6. Extract content-based Q&A from the actual PDF text
    content_qa = extract_content_based_qa(text)
    qa_pairs.extend(content_qa)
    
    return qa_pairs

def create_message_format(question, answer):
    """Create Azure OpenAI chat completion format"""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}
        ]
    }

def extract_content_based_qa(text):
    """Extract Q&A pairs from specific content patterns in the text"""
    qa_pairs = []
    
    # Find table definitions
    table_patterns = [
        (r'(\w+)\.req\s*This contains the field definitions[^\n]*\n((?:[^\n]+\n){1,20})', 'request'),
        (r'(\w+)\.conf\s*This contains the field definitions[^\n]*\n((?:[^\n]+\n){1,20})', 'response'),
    ]
    
    # Find specific content blocks about operations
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
    
    for op in operations:
        # Find detailed descriptions
        pattern = rf'{op}\s*\n\s*([^\.]+\.[^\.]+\.)'
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            description = match.group(1).strip()
            if len(description) > 50:
                qa_pairs.append(create_message_format(
                    f"Explain the purpose of {op} in OCPP 1.6",
                    description
                ))
    
    # Extract field definitions
    field_pattern = r'(\w+)\s+([\w\[\]\.]+)\s+(Required|Optional)\s+([^\n]+)'
    field_matches = re.findall(field_pattern, text)
    
    field_definitions = defaultdict(list)
    current_section = "General"
    
    for match in field_matches[:100]:  # Limit to avoid too many
        field_name, field_type, required, description = match
        if len(description) > 10:
            field_definitions[field_name].append({
                "type": field_type,
                "required": required,
                "description": description.strip()
            })
    
    # Create Q&A for field definitions
    for field, definitions in list(field_definitions.items())[:30]:
        if definitions:
            def_text = definitions[0]
            qa_pairs.append(create_message_format(
                f"What is the {field} field in OCPP 1.6?",
                f"The {field} field in OCPP 1.6 is of type {def_text['type']} and is {def_text['required']}. {def_text['description']}"
            ))
    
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

def validate_jsonl(data):
    """Validate JSONL data for Azure OpenAI fine-tuning requirements"""
    valid_records = []
    
    for record in data:
        messages = record.get("messages", [])
        
        # Check required structure
        if len(messages) < 3:
            continue
            
        # Check roles
        roles = [m.get("role") for m in messages]
        if roles != ["system", "user", "assistant"]:
            continue
            
        # Check content exists and is not empty
        if all(m.get("content", "").strip() for m in messages):
            # Truncate very long responses
            if len(messages[2]["content"]) > 4000:
                messages[2]["content"] = messages[2]["content"][:4000]
            valid_records.append(record)
    
    return valid_records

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
    
    # Step 2: Create comprehensive Q&A pairs
    qa_pairs = create_comprehensive_qa_pairs(text)
    print(f"\nGenerated {len(qa_pairs)} Q&A pairs")
    
    # Step 3: Validate records
    valid_qa = validate_jsonl(qa_pairs)
    print(f"Valid records after validation: {len(valid_qa)}")
    
    # Step 4: Remove duplicates
    seen = set()
    unique_qa = []
    for qa in valid_qa:
        key = qa["messages"][1]["content"]
        if key not in seen:
            seen.add(key)
            unique_qa.append(qa)
    print(f"Unique records: {len(unique_qa)}")
    
    # Step 5: Split into training and validation
    train_data, val_data = split_dataset(unique_qa, TRAIN_RATIO, RANDOM_SEED)
    print(f"\nTraining samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    
    # Step 6: Save to JSONL files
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
    print(f"\nSample record structure:")
    print(json.dumps(unique_qa[0], indent=2, ensure_ascii=False)[:500] + "...")
    print("\nReady for fine-tuning on Azure OpenAI Service!")

if __name__ == "__main__":
    main()

"""
OCPP 1.6 Enhanced Training Data Generator
Creates cleaned training data with complex questions for fine-tuning.

This script:
1. Cleans existing training data (removes ==PAGE XX==, Figure refs)
2. Generates new complex Q&A pairs from PDF content
3. Creates train2.jsonl and validate2.jsonl files
"""

import json
import re
import random
from pathlib import Path

# System prompt for all training examples
SYSTEM_PROMPT = (
    "You are an expert on OCPP (Open Charge Point Protocol) version 1.6. "
    "You provide accurate, detailed information about OCPP 1.6 specifications, "
    "operations, message types, and implementation details for electric vehicle "
    "charging infrastructure."
)

def clean_content(text: str) -> str:
    """Remove page markers, figure references, and clean up text."""
    # Remove ==PAGE XX== markers
    text = re.sub(r'==PAGE \d+==\n?', '', text)
    
    # Remove standalone page numbers (e.g., "45\n")
    text = re.sub(r'^\d+\n', '', text)
    
    # Remove Figure XX references at start of lines
    text = re.sub(r'^Figure \d+\.\s*Sequence Diagram:.*?\n', '', text, flags=re.MULTILINE)
    
    # Clean up excessive newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def clean_question(question: str) -> str:
    """Clean and normalize questions."""
    # Remove section numbers at the start if they make the question awkward
    question = re.sub(r'^(What does this section say about|Describe|Explain the|How does)\s+\d+\.\d+\.?\s*', r'\1 ', question)
    
    # Clean up trailing section content that got mixed in
    question = question.split('\n')[0]  # Take only first line
    
    return question.strip()


def load_existing_questions(filepath: str) -> set:
    """Load existing questions to avoid duplicates."""
    questions = set()
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    q = data['messages'][1]['content'].lower()
                    # Normalize for comparison
                    q = re.sub(r'\d+\.\d+\.?', '', q)  # Remove section numbers
                    q = re.sub(r'\s+', ' ', q)  # Normalize whitespace
                    questions.add(q.strip())
    except FileNotFoundError:
        pass
    return questions


def clean_existing_data(input_file: str, output_file: str) -> int:
    """Clean existing training/validation data."""
    cleaned_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as f_in:
        with open(output_file, 'w', encoding='utf-8') as f_out:
            for line in f_in:
                if line.strip():
                    data = json.loads(line)
                    
                    # Clean the assistant's response
                    data['messages'][2]['content'] = clean_content(data['messages'][2]['content'])
                    
                    # Clean the question if needed
                    data['messages'][1]['content'] = clean_question(data['messages'][1]['content'])
                    
                    # Write cleaned data
                    f_out.write(json.dumps(data, ensure_ascii=False) + '\n')
                    cleaned_count += 1
    
    return cleaned_count


# Complex Q&A pairs covering implementation scenarios, comparisons, and edge cases
COMPLEX_QA_PAIRS = [
    # Implementation Scenarios
    {
        "question": "How should a Charge Point handle authorization when it's offline and LocalAuthorizeOffline is enabled?",
        "answer": """When a Charge Point is offline and LocalAuthorizeOffline is enabled (set to true), the Charge Point can start transactions using locally-authorized identifiers without communicating with the Central System.

The authorization flow works as follows:
1. The Charge Point first checks the Local Authorization List for the presented idTag
2. If found and valid (not expired, status is Accepted), the transaction can start immediately
3. If LocalPreAuthorize is also enabled, the Charge Point may check the Authorization Cache
4. The transaction-related messages (StartTransaction.req) are queued and sent when connectivity is restored

When the Charge Point goes back online:
- All queued transaction-related messages must be sent in chronological order
- The Central System will validate the transactions retroactively
- If an idTag is invalidated, the MaxEnergyOnInvalidId configuration key limits energy delivery

This enables continued operation during network outages while maintaining security through the Local Authorization List."""
    },
    {
        "question": "What is the difference between a soft reset and a hard reset in OCPP 1.6, and when should each be used?",
        "answer": """Soft Reset vs Hard Reset in OCPP 1.6:

**Soft Reset:**
- Returns the Charge Point to a state equivalent to just having been booted
- If a transaction is in progress, it is terminated normally (StopTransaction.req is sent)
- Does not require a full system reboot
- Configuration settings and persistent states are preserved
- Used for: Clearing temporary issues, refreshing connections, applying configuration changes

**Hard Reset:**
- Attempts to terminate any transaction in progress normally
- Performs a complete system reboot (like power cycling)
- Used for: Recovering from firmware issues, applying firmware updates, resolving persistent errors

**Important:** Both reset types preserve persistent states. For example, if a Connector was set to Unavailable, it remains Unavailable after the reset.

The Central System sends Reset.req with type='Soft' or type='Hard'. The Charge Point responds with status 'Accepted' or 'Rejected' indicating whether it will attempt the reset."""
    },
    {
        "question": "How do charging profiles stack and what determines which profile takes precedence?",
        "answer": """Charging profiles in OCPP 1.6 use a stacking mechanism determined by two factors:

**1. ChargingProfilePurpose (Priority Order):**
- ChargePointMaxProfile: Highest priority - sets maximum power for entire Charge Point
- TxProfile: Transaction-specific profile - applies only during a transaction
- TxDefaultProfile: Default for new transactions when no TxProfile exists

**2. StackLevel (0-255):**
- Higher stackLevel = higher priority within the same purpose
- If profiles have the same stackLevel and purpose, the newer profile replaces the older one

**Combining Profiles (Composite Schedule):**
The Charge Point calculates the Composite Schedule by taking the MINIMUM value from all applicable profiles at any time interval. This ensures:
- The combined energy flow never exceeds ChargePointMaxProfile limits
- TxProfile constraints are always respected
- Power is limited to the most restrictive active profile

For Charge Points with multiple connectors, ChargePointMaxProfile applies to the sum of all connectors. The combined energy flow of all connectors SHALL NOT exceed this limit."""
    },
    {
        "question": "Explain the complete flow of a RemoteStartTransaction including authorization and smart charging.",
        "answer": """Complete RemoteStartTransaction Flow:

**1. Initiation:**
- Central System sends RemoteStartTransaction.req with idTag and optional connectorId and ChargingProfile
- If connectorId is omitted, Charge Point uses connector 1
- If connectorId is 0, Charge Point selects connector based on idTag

**2. Authorization (differs from local start):**
- The Charge Point SHALL NOT use the Authorization Cache for remote-started transactions
- Regardless of LocalPreAuthorize or AuthorizeRemoteTxRequests settings, the Charge Point MUST send Authorize.req if idTag is not in Local Authorization List
- This ensures fresh authorization data for remote transactions

**3. Response:**
- Charge Point sends RemoteStartTransaction.conf with status 'Accepted' or 'Rejected'
- 'Rejected' if connector unavailable, reserved for another idTag, or authorization failed

**4. Transaction Start (if Accepted):**
- Charge Point sends StartTransaction.req to Central System
- If ChargingProfile was included in RemoteStartTransaction.req, it is applied
- ChargingProfilePurpose MUST be TxProfile
- TransactionId is added to the profile once reported

**5. Cancellation:**
- RemoteStartTransaction cannot be cancelled
- Use RemoteStopTransaction to stop a started transaction"""
    },
    {
        "question": "How should meter values be configured for smart charging scenarios?",
        "answer": """Meter Value Configuration for Smart Charging:

**Key Configuration Keys:**
1. **MeterValueSampleInterval** (seconds): How often to sample meter values during transactions
2. **MeterValuesSampledData** (CSL): Which measurands to include (e.g., "Energy.Active.Import.Register,Power.Active.Import")
3. **ClockAlignedDataInterval** (seconds): Size of clock-aligned intervals (e.g., 900 = 15 minutes)
4. **MeterValuesAlignedData** (CSL): Measurands for clock-aligned readings

**Recommended Smart Charging Measurands:**
- Power.Active.Import: Current power consumption (essential for load management)
- Current.Import: Per-phase current values
- Current.Offered: Maximum current being offered to EV
- Power.Offered: Maximum power being offered to EV
- Energy.Active.Import.Register: Cumulative energy for billing

**Phase Information:**
- Include phase (L1, L2, L3) for three-phase installations
- Example: "Power.Active.Import,Current.Import.L1,Current.Import.L2,Current.Import.L3"

**Context Values:**
- Sample.Periodic: Regular interval readings
- Sample.Clock: Clock-aligned readings
- Transaction.Begin/End: Start and stop meter readings

**For Local Controllers:**
Set MeterValueSampleInterval low (5-15 seconds) to enable responsive load balancing across multiple Charge Points."""
    },
    {
        "question": "What are all the ChargePointStatus values and their transitions during a typical charging session?",
        "answer": """ChargePointStatus Values and Typical Transitions:

**Status Values (Operative states):**
1. **Available**: Connector ready for new user, no EV connected
2. **Preparing**: User identified or cable inserted, but not yet charging
3. **Charging**: Contactor closed, energy transfer active
4. **SuspendedEVSE**: EVSE paused charging (smart charging limit, etc.)
5. **SuspendedEV**: EV paused charging (battery management, full battery)
6. **Finishing**: Charging complete, cable still connected
7. **Reserved**: Reserved for specific idTag via ReserveNow

**Status Values (Inoperative states):**
8. **Unavailable**: Set via ChangeAvailability or Charge Point decision
9. **Faulted**: Error condition, not available for charging

**Typical Session Transitions:**

```
Available → Preparing (user presents RFID or plugs in)
Preparing → Charging (authorization confirmed, cable locked, contactor closed)
Charging → SuspendedEVSE (smart charging limit reached)
SuspendedEVSE → Charging (limit increased)
Charging → SuspendedEV (EV requests pause)
SuspendedEV → Charging (EV resumes)
Charging → Finishing (EV signals charge complete)
Finishing → Available (cable removed)
```

**StatusNotification:**
- Sent when status changes
- connectorId=0 reports main controller status (Available, Unavailable, or Faulted only)
- MinimumStatusDuration config key prevents rapid status change flooding"""
    },
    {
        "question": "How does the Local Authorization List differ from the Authorization Cache and when should each be used?",
        "answer": """Local Authorization List vs Authorization Cache:

**Local Authorization List:**
- Managed by Central System via SendLocalList.req
- Contains idTags with authorization info (status, expiry, parentIdTag)
- Update types: Full (complete replacement) or Differential (add/update/delete entries)
- Has version number for synchronization (GetLocalListVersion.req)
- Size limited by LocalAuthListMaxLength configuration key
- Priority: Always takes precedence over Authorization Cache

**Authorization Cache:**
- Managed locally by Charge Point
- Automatically populated from Authorize.conf and StartTransaction.conf responses
- Must be enabled via AuthorizationCacheEnabled configuration key
- Used for faster authorization when online
- Entries updated/invalidated based on Central System responses

**Key Differences:**
| Aspect | Local Authorization List | Authorization Cache |
|--------|-------------------------|---------------------|
| Control | Central System | Charge Point |
| Updates | Explicit (SendLocalList) | Automatic |
| Offline | Primary source | Secondary source |
| Priority | Higher | Lower |
| Persistence | Defined by implementation | Temporary |

**Usage Guidelines:**
- Local Authorization List: Critical users who must always be authorized, offline reliability
- Authorization Cache: Performance optimization, reduce authorization latency
- Same idTag in both: Local Authorization List entry is used

**Important Rules:**
- idTags in Local Authorization List SHALL NOT be added to Authorization Cache
- On Authorize.conf with different status, update cache (not list)
- ClearCache.req clears only the Authorization Cache, not the List"""
    },
    {
        "question": "What happens when a transaction is stopped and how does StopTransactionOnEVSideDisconnect interact with UnlockConnectorOnEVSideDisconnect?",
        "answer": """Transaction Stop Behavior and Configuration Interaction:

**Normal Transaction Stop Flow:**
1. User presents idTag or sends RemoteStopTransaction
2. Charge Point sends StopTransaction.req with meter values and reason
3. Central System responds with StopTransaction.conf
4. Cable unlocked (if not permanently attached)
5. Connector transitions to Finishing → Available

**StopTransactionOnEVSideDisconnect (boolean):**
- **true**: Transaction stops when cable disconnected at EV
  - Prevents unauthorized energy consumption
  - EV reconnection requires new transaction
  - Recommended for public charging
  
- **false**: Transaction continues even if cable disconnected
  - EV can reconnect and resume charging
  - Risk: Other EVs could charge on same transaction
  - Used for specific use cases (e.g., battery swapping)

**UnlockConnectorOnEVSideDisconnect (boolean):**
- **true**: Unlock cable at Charge Point when EV disconnects
- **false**: Keep cable locked until transaction ends normally

**Configuration Interaction Rules:**
1. If StopTransactionOnEVSideDisconnect=false, this takes PRIORITY over UnlockConnectorOnEVSideDisconnect
2. Cables remain locked when EV disconnects if StopTransactionOnEVSideDisconnect=false

**Reason Values for StopTransaction.req:**
- Local: Normal user-initiated stop
- Remote: Central System requested stop
- EVDisconnected: Cable disconnected
- PowerLoss: Power failure
- Reboot: System reboot
- HardReset/SoftReset: Reset commands
- DeAuthorized: Authorization revoked during transaction
- EmergencyStop: Emergency stop activated
- UnlockCommand: Unlock command received"""
    },
    {
        "question": "How should a Charge Point implement reservations with connector zero support?",
        "answer": """Implementing Reservations with Connector Zero Support:

**Configuration:**
- ReserveConnectorZeroSupported=true enables reserving 'any connector'
- Connector 0 represents the entire Charge Point, not a specific connector

**ReserveNow.req with connectorId=0:**
When receiving a reservation for connector 0:
1. The Charge Point SHALL NOT reserve a specific connector
2. It SHALL ensure at least one connector remains available for the reserved idTag at all times
3. Other users can still use other connectors
4. When reserved idTag presents, any available connector can be used

**ReserveNow.req with specific connectorId (1,2,3...):**
1. That specific connector is reserved
2. Only the reserved idTag (or parentIdTag) can use it
3. Connector status changes to 'Reserved'

**Status Responses:**
- Accepted: Reservation made successfully
- Occupied: Connector(s) in use or already reserved
- Faulted: Connector(s) in faulted state
- Unavailable: Connector(s) unavailable
- Rejected: Charge Point doesn't accept reservations

**Reservation Termination:**
A reservation ends when:
1. Reserved idTag starts a transaction (include reservationId in StartTransaction.req)
2. expiryDate is reached (send StatusNotification: Available)
3. Connector becomes Faulted or Unavailable
4. CancelReservation.req received from Central System

**Authorization with Reservations:**
- Incoming idTag checked against reservation's idTag and parentIdTag
- If not matching, Authorization SHALL be refused on reserved connector
- For connector 0 reservation: refuse only if no other connector available

**Best Practice:**
Validate idTag with Authorize.req after ReserveNow.req and before transaction start to ensure fresh authorization data."""
    },
    {
        "question": "What is the complete message flow for firmware update including status notifications?",
        "answer": """Complete Firmware Update Flow:

**1. Update Initiation:**
Central System sends UpdateFirmware.req containing:
- location: URI where firmware is available (HTTP, HTTPS, FTP, FTPS)
- retrieveDate: When to start download
- retries: Optional retry count
- retryInterval: Optional seconds between retries

Charge Point responds with UpdateFirmware.conf (no status - accepted implicitly)

**2. Download Phase:**
At retrieveDate (or immediately if in past):

FirmwareStatusNotification.req statuses:
- **Downloading**: Download in progress
- **DownloadFailed**: Download failed (will retry if retries > 0)
- **Downloaded**: Download complete, ready to install

**3. Installation Phase:**
FirmwareStatusNotification.req statuses:
- **Installing**: Installation in progress
- **InstallationFailed**: Installation failed
- **Installed**: Installation successful

**4. Post-Installation:**
- Charge Point typically reboots
- Sends BootNotification.req with new firmware version
- Central System can verify update via firmware version field

**Complete Status Flow (Success):**
```
UpdateFirmware.req received
    ↓
Downloading
    ↓
Downloaded
    ↓
Installing
    ↓
Installed
    ↓
[Reboot]
    ↓
BootNotification.req (new firmware version)
```

**Error Handling:**
- On DownloadFailed: Retry up to 'retries' times with 'retryInterval' delay
- On InstallationFailed: Charge Point should remain on previous firmware
- Central System can trigger retry via new UpdateFirmware.req

**Diagnostics During Update:**
- DiagnosticsStatusNotification separate from firmware updates
- GetDiagnostics.req uploads logs to specified URL
- Status: Idle → Uploading → Uploaded (or UploadFailed)

**Configuration Keys:**
- SupportedFeatureProfiles must include 'FirmwareManagement'
- No specific configuration keys for firmware update behavior"""
    },
    {
        "question": "How does OCPP 1.6 handle time synchronization and what are the best practices?",
        "answer": """Time Synchronization in OCPP 1.6:

**Primary Mechanism: Heartbeat**
- Heartbeat.conf contains currentTime from Central System
- Charge Point SHOULD use this to synchronize its internal clock
- Minimum: One heartbeat per 24 hours (especially for WebSocket connections)

**Configuration:**
- HeartbeatInterval: Seconds between heartbeats (required, RW)
- Typical values: 60-300 seconds

**Time Format:**
- All timestamps use ISO 8601 format
- RECOMMENDED: Use UTC for all time values
- Example: "2024-03-15T14:30:00.000Z"

**Synchronization Points:**
1. **Heartbeat.conf**: Primary sync mechanism
2. **BootNotification.conf**: Contains currentTime at registration
3. Any PDU response timing can be used for drift estimation

**Best Practices:**
1. Sync immediately after BootNotification
2. Maintain heartbeat even when other messages are flowing (for WebSocket)
3. Use UTC consistently to avoid DST issues
4. For clock-aligned meter values, accuracy is critical

**Clock-Aligned Data:**
- ClockAlignedDataInterval defines measurement intervals
- Readings transmitted at end of each interval
- Intervals start at 00:00:00 midnight
- Example: 900 seconds = 96 intervals of 15 minutes per day

**Offline Behavior:**
- Charge Point continues using last known time
- Transaction timestamps are queued with local time
- Central System accepts timestamps from offline period

**Transaction Timestamps:**
- StartTransaction.req: timestamp when transaction started
- StopTransaction.req: timestamp when transaction stopped
- MeterValues.req: timestamp for each sample
- Accurate timestamps critical for billing and reporting"""
    },
    {
        "question": "Explain the DataTransfer operation and how vendors should implement custom functionality.",
        "answer": """DataTransfer in OCPP 1.6:

**Purpose:**
Exchange vendor-specific data not standardized in OCPP. Enables:
- Experimental features before standardization
- Vendor-specific extensions
- Custom integrations between specific CP and CS implementations

**Message Structure:**
DataTransfer.req:
- vendorId (required): Unique vendor identifier
- messageId (optional): Specific message type
- data (optional): Payload (string, any format)

DataTransfer.conf:
- status: Accepted, Rejected, UnknownVendor, UnknownMessageId
- data (optional): Response payload

**Bidirectional:**
- Charge Point → Central System (section 4.3)
- Central System → Charge Point (section 5.8)

**vendorId Best Practices:**
Use reversed DNS namespace:
- com.eaton.chargepoint
- org.openchargealliance.experimental
- com.vendor.product

This ensures global uniqueness and identifies the responsible organization.

**Implementation Guidelines:**

1. **Documentation:**
   - Document all custom vendorId/messageId combinations
   - Specify data format (JSON recommended)
   - Define expected responses

2. **Error Handling:**
   - Return UnknownVendor if vendorId not recognized
   - Return UnknownMessageId if messageId not supported
   - Never fail silently

3. **Compatibility:**
   - Custom features must be optional
   - Core OCPP functionality must work without DataTransfer
   - Other vendors' systems should work normally (ignore unknown vendorIds)

**Example Use Cases:**
- Custom display messages
- Proprietary authentication methods
- Extended diagnostics
- Feature toggles
- Integration with vendor cloud services

**Warning:**
From the specification: "Please use with extreme caution and only for optional functionality, since it will impact your compatibility with other systems." Consider OCA consultation before implementation."""
    },
    {
        "question": "What are the Feature Profiles in OCPP 1.6 and which operations belong to each?",
        "answer": """OCPP 1.6 Feature Profiles:

**Core Profile (Mandatory):**
Required for all OCPP 1.6 implementations.

Charge Point → Central System:
- Authorize
- BootNotification
- DataTransfer
- Heartbeat
- MeterValues
- StartTransaction
- StatusNotification
- StopTransaction

Central System → Charge Point:
- ChangeAvailability
- ChangeConfiguration
- ClearCache
- DataTransfer
- GetConfiguration
- RemoteStartTransaction
- RemoteStopTransaction
- Reset
- UnlockConnector

**FirmwareManagement Profile:**
- GetDiagnostics (CS→CP)
- DiagnosticsStatusNotification (CP→CS)
- FirmwareStatusNotification (CP→CS)
- UpdateFirmware (CS→CP)

**LocalAuthListManagement Profile:**
- GetLocalListVersion (CS→CP)
- SendLocalList (CS→CP)

**Reservation Profile:**
- CancelReservation (CS→CP)
- ReserveNow (CS→CP)

**SmartCharging Profile:**
- ClearChargingProfile (CS→CP)
- GetCompositeSchedule (CS→CP)
- SetChargingProfile (CS→CP)

**RemoteTrigger Profile:**
- TriggerMessage (CS→CP)

**Configuration:**
SupportedFeatureProfiles (read-only) lists implemented profiles.
Example: "Core,FirmwareManagement,SmartCharging,RemoteTrigger"

**Profile Dependencies:**
- Core is mandatory base
- Other profiles are optional
- Some operations require specific profiles
- Configuration keys may be profile-specific

**Compliance:**
When a profile is supported, ALL operations in that profile must be implemented. Partial implementation violates the specification."""
    },
    {
        "question": "How does GetCompositeSchedule work and what information does it provide?",
        "answer": """GetCompositeSchedule Operation:

**Purpose:**
Allows Central System to request the calculated charging schedule that the Charge Point will apply, combining all active charging profiles and local constraints.

**Request (GetCompositeSchedule.req):**
- connectorId: Which connector (0 = overall Charge Point)
- duration: How many seconds ahead to calculate
- chargingRateUnit (optional): W (Watts) or A (Amperes)

**Response (GetCompositeSchedule.conf):**
- status: Accepted or Rejected
- connectorId: Echo of requested connector
- scheduleStart: When the schedule starts
- chargingSchedule: The composite schedule

**ChargingSchedule Contents:**
- duration: Length of schedule in seconds
- startSchedule: Start time
- chargingRateUnit: W or A
- chargingSchedulePeriod: Array of time periods with limits

Each ChargingSchedulePeriod contains:
- startPeriod: Seconds from start of schedule
- limit: Power (W) or current (A) limit
- numberPhases (optional): Phases to use

**Calculation Logic:**
The Composite Schedule is calculated by:
1. Collecting all applicable profiles (ChargePointMaxProfile, TxDefaultProfile, TxProfile)
2. For each time interval, taking the MINIMUM value
3. Considering local constraints (hardware limits, IEC 15118 limits, contactor limits)
4. Converting to requested chargingRateUnit if needed

**Use Cases:**
1. **Load Management**: Central System monitors total site load
2. **User Apps**: Display expected charge completion time
3. **Debugging**: Verify charging profiles are applied correctly
4. **Grid Integration**: Report available flexibility to grid operators

**Important Notes:**
- Schedule is a snapshot; actual charging may vary
- Includes IEC 15118 limits if applicable
- EV may draw less than offered
- Real-time monitoring requires MeterValues, not GetCompositeSchedule

**ConnectorId = 0:**
Returns the overall Charge Point schedule, useful for multi-connector stations where ChargePointMaxProfile applies to combined load."""
    },
    {
        "question": "What error handling and retry mechanisms does OCPP 1.6 specify for transaction-related messages?",
        "answer": """Error Handling and Retry Mechanisms in OCPP 1.6:

**Transaction-Related Messages:**
- StartTransaction.req
- StopTransaction.req
- MeterValues.req (during transaction)

**Retry Configuration:**
- TransactionMessageAttempts: Number of retry attempts
- TransactionMessageRetryInterval: Seconds between retries

**Offline Queuing:**
When offline, Charge Point MUST queue transaction messages:
1. Store messages with timestamps
2. Preserve chronological order
3. Retry when connection restored
4. Send oldest messages first

**Message Delivery Rules:**
1. Transaction messages MUST be delivered in order
2. Non-transaction messages MAY bypass queue
3. New transaction messages wait for queue to empty

**Central System Responsibilities:**
- SHOULD always respond, even if data seems invalid
- Sanity check failures should NOT prevent response
- Not responding causes infinite retry loops

**Specific Behaviors:**

StartTransaction.req:
- If no response, continue retrying
- Transaction proceeds locally
- Meter values queued
- StopTransaction queued when transaction ends

StopTransaction.req:
- If no response, continue retrying
- Offline transactions may have delayed reporting
- Central System accepts backdated transactions

MeterValues.req:
- Queue during offline period
- Deliver in order when online
- May include many historical samples

**Error States:**
If Central System returns error in response:
- Update Authorization Cache if needed
- Apply MaxEnergyOnInvalidId if authorization revoked
- Continue with constrained transaction if allowed

**Best Practices:**

1. **Generous Retry Count:**
   TransactionMessageAttempts = 5 or more

2. **Reasonable Retry Interval:**  
   TransactionMessageRetryInterval = 30-60 seconds

3. **Sufficient Storage:**
   Queue capacity for extended offline periods

4. **Clock Accuracy:**
   Maintain accurate timestamps for queued messages

**Recovery Scenarios:**

Connection lost during transaction:
```
[Transaction starts]
StartTransaction.req queued
[Charging continues]
MeterValues queued
[Transaction ends]
StopTransaction.req queued
[Connection restored]
Send StartTransaction.req → receive transactionId
Update queued messages with transactionId
Send MeterValues.req (multiple)
Send StopTransaction.req
```"""
    }
]


def create_training_example(question: str, answer: str) -> dict:
    """Create a training example in the correct format."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}
        ]
    }


def generate_enhanced_data(output_train: str, output_validate: str, existing_questions: set):
    """Generate enhanced training and validation data."""
    
    # Filter out any questions that already exist
    new_qa_pairs = []
    for qa in COMPLEX_QA_PAIRS:
        q_normalized = re.sub(r'\s+', ' ', qa['question'].lower())
        if q_normalized not in existing_questions:
            new_qa_pairs.append(qa)
    
    print(f"Generated {len(new_qa_pairs)} new Q&A pairs (filtered {len(COMPLEX_QA_PAIRS) - len(new_qa_pairs)} duplicates)")
    
    # Shuffle and split 80/20
    random.shuffle(new_qa_pairs)
    split_idx = int(len(new_qa_pairs) * 0.8)
    
    train_pairs = new_qa_pairs[:split_idx]
    validate_pairs = new_qa_pairs[split_idx:]
    
    # Write training data
    with open(output_train, 'w', encoding='utf-8') as f:
        for qa in train_pairs:
            example = create_training_example(qa['question'], qa['answer'])
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    # Write validation data
    with open(output_validate, 'w', encoding='utf-8') as f:
        for qa in validate_pairs:
            example = create_training_example(qa['question'], qa['answer'])
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    return len(train_pairs), len(validate_pairs)


def main():
    base_path = Path(r"C:\Users\E0861738\OneDrive - Eaton\EV TRAINING DATA\PDF Resources")
    
    print("=" * 60)
    print("OCPP 1.6 Enhanced Training Data Generator")
    print("=" * 60)
    
    # Step 1: Clean existing training data
    print("\n[1/3] Cleaning existing training data...")
    train_input = base_path / "ocpp16_train.jsonl"
    train_cleaned = base_path / "ocpp16_train_cleaned.jsonl"
    train_count = clean_existing_data(str(train_input), str(train_cleaned))
    print(f"   Cleaned {train_count} training examples → {train_cleaned.name}")
    
    # Step 2: Clean existing validation data
    print("\n[2/3] Cleaning existing validation data...")
    val_input = base_path / "ocpp16_validation.jsonl"
    val_cleaned = base_path / "ocpp16_validation_cleaned.jsonl"
    val_count = clean_existing_data(str(val_input), str(val_cleaned))
    print(f"   Cleaned {val_count} validation examples → {val_cleaned.name}")
    
    # Step 3: Generate new enhanced data
    print("\n[3/3] Generating enhanced complex Q&A pairs...")
    
    # Load existing questions to avoid duplicates
    existing = load_existing_questions(str(train_input))
    existing.update(load_existing_questions(str(val_input)))
    print(f"   Found {len(existing)} existing questions to avoid duplicating")
    
    train2_path = base_path / "ocpp16_train2.jsonl"
    val2_path = base_path / "ocpp16_validate2.jsonl"
    
    train2_count, val2_count = generate_enhanced_data(
        str(train2_path), 
        str(val2_path),
        existing
    )
    
    print(f"   Created {train2_count} training examples → {train2_path.name}")
    print(f"   Created {val2_count} validation examples → {val2_path.name}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("\nCleaned files (removed ==PAGE XX== and Figure refs):")
    print(f"  - {train_cleaned.name}: {train_count} examples")
    print(f"  - {val_cleaned.name}: {val_count} examples")
    print("\nNew enhanced files (complex Q&A):")
    print(f"  - {train2_path.name}: {train2_count} examples")
    print(f"  - {val2_path.name}: {val2_count} examples")
    
    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print("""
Option A - Retrain current model (Continual Fine-tuning):
  Use: ocpp16_train2.jsonl + ocpp16_validate2.jsonl
  
Option B - Fresh training with all cleaned data:
  Combine: ocpp16_train_cleaned.jsonl + ocpp16_train2.jsonl
  Combine: ocpp16_validation_cleaned.jsonl + ocpp16_validate2.jsonl
  
To combine files, run:
  type ocpp16_train_cleaned.jsonl ocpp16_train2.jsonl > ocpp16_train_combined.jsonl
  type ocpp16_validation_cleaned.jsonl ocpp16_validate2.jsonl > ocpp16_validation_combined.jsonl
""")


if __name__ == "__main__":
    main()

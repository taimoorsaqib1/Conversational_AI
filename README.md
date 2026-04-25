# Voice-Enabled Returns Agent

A Python demo of a voice-based AI returns assistant for an e-commerce brand. The assistant handles incoming phone calls, extracts the customer's Order ID, checks return eligibility via a mock CRM, and guides the customer to the right outcome — all optimised for natural, low-latency voice conversation.

---

## Part 1 — System Architecture & Latency Optimisation

### Architecture Flow

```
Customer speaks
      │
      ▼
┌─────────────┐
│    VAPI     │  ← Manages the phone call (SIP/PSTN)
│  (Phone)    │
└──────┬──────┘
       │ Audio stream
       ▼
┌─────────────┐
│   Whisper   │  ← Speech-to-Text (STT)
│   (OpenAI)  │     Transcribes spoken audio to text
└──────┬──────┘
       │ Transcript text
       ▼
┌──────────────────────────────────┐
│         Logic / LLM Layer        │
│                                  │
│  1. System prompt loaded         │
│  2. Regex fast-path for Order ID │
│  3. GPT-4.1-mini — first call    │
│     └─ tool_call: check_order_   │
│        status(order_id)          │
│  4. Mock CRM executed            │
│  5. GPT-4.1-mini — second call   │
│     └─ Final reply generated     │
└──────┬───────────────────────────┘
       │ Short, conversational text
       ▼
┌─────────────┐
│    TTS      │  ← Text-to-Speech
│  (OpenAI /  │     Converts reply text back to audio
│   VAPI)     │
└──────┬──────┘
       │ Audio stream
       ▼
Customer hears the response
```

---

### Latency Optimisation Techniques

Voice calls are unforgiving — even 500 ms of silence feels awkward. Two techniques are implemented directly in this architecture:

#### 1. Regex Fast-Path for Order ID Detection

Before the first LLM call, a lightweight regex scans the transcript for a 5+ digit numeric pattern:

```python
def extract_order_id_fast(text: str) -> str | None:
    match = re.search(r"\b\d{5,}\b", text)
    return match.group(0) if match else None
```

**Why it helps:** For straightforward inputs like *"my order is 99124"*, the Order ID is already known before the first completion returns. This means the CRM lookup can be pre-staged or the tool_choice hint can be made more aggressive, shaving a round-trip off the perceived wait time.

#### 2. Streaming Pipeline (Production Architecture)

In a production VAPI deployment:

- **VAPI streams audio** to Whisper as the customer speaks (no wait for silence).
- **The LLM streams tokens** back (`stream=True`) so TTS can begin speaking the first sentence before the full response is generated.
- **TTS starts early** — the moment the first natural sentence boundary (`"."`, `"!"`) arrives in the token stream, audio synthesis begins.

This overlapping pipeline cuts time-to-first-audio from ~2–3 s to under 1 s in typical deployments.

#### Additional Production Optimisations

| Technique | Benefit |
|---|---|
| Small, fast model (`gpt-4.1-mini`) | Lower TTFT vs GPT-4o |
| Pre-warmed OpenAI client | No cold-start on each call |
| Short voice-optimised responses | Less tokens to generate and speak |
| CRM client kept warm | No connection overhead per call |

---

## Part 2 — Prompt Engineering & Tool Calling

### System Prompt Design (`prompts.py`)

The prompt gives the assistant a named persona (**Alex**), strict rules about not inventing policy, and explicit handling for every CRM outcome. Key principles:

- **Never decide eligibility without calling `check_order_status`** — prevents hallucination.
- **30-day policy is stated once, non-negotiably** — the model cannot contradict it.
- **Voice-optimised tone rules** — no bullet points, no markdown, short sentences.
- **Off-topic redirect** — politely bounces anything unrelated back to returns.

### Tool Calling Flow (`main.py`)

```
User message
    │
    ▼
First LLM call (tool_choice="auto")
    │
    ├── No tool call → model replied directly (missing ID / off-topic)
    │       └── Return response immediately
    │
    └── Tool call: check_order_status(order_id)
            │
            ▼
        Mock CRM executed (tools.py)
            │
            ▼
        Tool result appended to messages
            │
            ▼
        Second LLM call → final conversational response
            │
            ▼
        Return response
```

### Mock CRM Orders (`tools.py`)

| Order ID | Status | Days Since Delivery | Eligible |
|---|---|---|---|
| `99124` | delivered | 15 | ✅ Yes |
| `99200` | delivered | 45 | ❌ No |
| `99300` | in_transit | — | ❌ No |
| Any other | not_found | — | — |

---

## Part 3 — Automated Testing Strategy

### The Challenge

LLM responses are non-deterministic — you cannot assert `response == "exact string"`. The approach here is to:

1. **Mock the OpenAI client entirely** so tests run without API keys and are fully deterministic.
2. **Keep `check_order_status` unmocked** — it is a pure function and its correctness is tested directly.
3. **Assert on keywords and structure**, not exact phrasing, to tolerate natural variation in real responses.

### Test Coverage (31 tests, 0 failures)

```
TestCheckOrderStatus     (10 tests) — CRM pure function
TestExtractOrderIdFast   ( 9 tests) — Regex fast-path
TestReturnsAgent         (12 tests) — Full agent integration
```

Key edge cases covered:

| Scenario | What is asserted |
|---|---|
| Eligible return (15 days) | Reply contains "eligible" or "return" |
| Ineligible return (45 days) | Reply contains "not eligible", "30", or "passed" |
| Invalid order ID | Reply contains "couldn't find" or "order" |
| No order ID given | Reply asks for order ID, no CRM call made |
| Off-topic question | Reply redirects to returns / support |
| In-transit order | Reply explains item not delivered yet |
| Greeting only | Exactly 1 API call (no tool round-trip) |
| Tool used | Exactly 2 API calls |
| Angry customer | Still redirected politely |
| Correct order ID passed to CRM | Tool message payload inspected |
| Whitespace in order ID | CRM trims and resolves correctly |
| All CRM results are valid JSON | Parsed successfully every time |

### Running Tests

```bash
python -m pytest tests/ -v
```

---

## Project Structure

```
returns-agent/
├── main.py                      # Agent loop — tool calling + orchestration
├── prompts.py                   # System prompt
├── tools.py                     # Mock CRM + OpenAI tool schema
├── schemas.py                   # Pydantic model for CRM response
├── requirements.txt
├── .env.example
└── tests/
    └── test_returns_agent.py    # 31 automated tests (pytest)
```

---

## Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API key

```bash
cp .env.example .env
# then edit .env and add your OpenAI API key
```

### 3. Run the demo

```bash
python main.py
```

The demo sends the exact input from the assignment brief:

> *"Hi, I need to return the shoes I bought, my order number is 99124."*

You will see the regex fast-path fire, the tool call logged, the CRM result, and the final assistant response.

### 4. Run tests (no API key required)

```bash
python -m pytest tests/ -v
```

---

## Assumptions

| # | Assumption | Reasoning |
|---|---|---|
| 1 | Return window is 30 days from delivery | Stated in the assignment brief |
| 2 | Order IDs are numeric strings (e.g. `99124`) | Consistent with the brief's example |
| 3 | The mock CRM is the sole source of truth for eligibility | Prevents the LLM hallucinating policy |
| 4 | The assistant must not decide eligibility without calling `check_order_status` | Enforced via system prompt |
| 5 | Responses are optimised for voice (short, no markdown) | Text goes directly to TTS |
| 6 | VAPI handles phone, STT, and TTS in production | This project implements only the LLM + tool layer |
| 7 | Invalid or missing order IDs are handled gracefully | Covered in both prompt rules and tests |
| 8 | Off-topic questions are redirected, not answered | Out of scope for a returns-only assistant |
| 9 | All tests use deterministic mock CRM outputs | Necessary for reliable CI without live API calls |
| 10 | `gpt-4.1-mini` is used for speed and cost efficiency | Best balance of TTFT, tool calling, and reliability |

# Hardware Store Chatbot: API Handover for Frontend

This document covers everything you need to build a frontend on top of the store chatbot API: the endpoints, request and response shapes, TypeScript types, and the behaviours to handle.

| | |
|---|---|
| **Base URL** | `https://store-ieee-cahtbot.vercel.app/api/v1` |
| **Interactive docs (Swagger)** | https://store-ieee-cahtbot.vercel.app/docs |
| **OpenAPI schema** | https://store-ieee-cahtbot.vercel.app/openapi.json (can generate a typed client) |
| **Reference UI** | https://store-ieee-cahtbot.vercel.app/ui/ (a working chat page that uses this API, handy for comparing behaviour) |
| **Format** | JSON in, JSON out (`Content-Type: application/json`) |

---

## 1. Read this first

1. **Responses are slow.** A chat answer usually takes **10–40 s**, and complex questions can take over a minute. There is no streaming, so the full answer arrives at once. Show a clear loading state, disable the send button while a request is in flight, and set your client timeout to **at least 120 s**.
2. **CORS is not enabled yet.** Browser calls from another origin (for example `localhost:3000` or your own Vercel domain) will be blocked. The backend has to add your origins first, so send them to the backend owner. Until then, use a dev proxy (Vite `server.proxy`, Next.js `rewrites`) or a server-side route.
3. **No authentication right now.** Requests need no key. If `API_KEYS` gets set on the server later, every endpoint except `/health` will require an `X-API-Key: <key>` header. Build the header in now so switching it on is a config change. Never put a key in browser code that real users can see; send it through your own server instead.
4. **Prices are strings.** Decimal fields (`price_min`, `price_max`, `total_min` …) are serialized as strings such as `"4.00"`, not numbers. Convert them with `Number()` or a decimal library before doing arithmetic.
5. **The answer is Markdown.** `answer` contains headings, bold text, lists and tables, plus `[1]`-style citations. Render it with a Markdown renderer that supports GFM tables (see §3.4).

---

## 2. Endpoints at a glance

### For the customer-facing app

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/query` | **Main chat endpoint.** Ask a question and get an answer, sources and structured data. |
| `GET` | `/components` | Browse or filter the product catalog (category, price range, text search). |
| `GET` | `/components/{id}` | One component's details. |
| `GET` | `/health` | Status check; use it for a status indicator if you need one. |

### Admin / internal only

**Do not call these from the public app.** They change data and are currently unprotected (see §1.3).

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/search` | Raw search results without an LLM answer (useful for debugging). |
| `GET` | `/documents` | List documents in the knowledge base. |
| `GET` | `/documents/{id}` | One document and its chunks. |
| `DELETE` | `/documents/{id}` | Delete a document and its data. |
| `POST` | `/ingest/upload` | Upload a PDF/DOCX/CSV/XLSX/TXT file into the knowledge base. |
| `POST` | `/ingest` | Ingest from a URL or server-side path. |
| `GET` | `/jobs/{id}` | Check the status of a background ingestion job. |
| `POST` | `/reindex` | Re-embed every chunk (backend maintenance). |

---

## 3. `POST /query`: the chat endpoint

### 3.1 Request

```json
{
  "question": "Which counter ICs cost less than 25 EGP?",
  "history": [
    { "role": "user", "content": "What is the price of a 74LS85 comparator?" },
    { "role": "assistant", "content": "The 74LS85 / 7485 Comparator costs approximately 25 EGP [1]." }
  ],
  "use_llm": true
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string | yes | 1–2000 characters. |
| `history` | `ChatTurn[]` | no | Earlier turns, oldest first, so follow-ups like "which of these is cheapest?" work. Max **20** turns, each `content` ≤ 8000 chars. The reference UI sends the **last 6** turns. See §3.5. |
| `use_llm` | boolean | no | Default `true`. `false` returns a plain, deterministic answer built from the catalog without the LLM writing step. It's faster and cheaper, but the text is plainer. |
| `filters` | `QueryFilters` | no | Restrict the search, for example `{ "categories": ["Counter"], "max_price": 25, "currency": "EGP" }`. Usually not needed; the question itself is parsed for these. |
| `final_k` | integer 1–8 | no | How many sources to put in the context. Leave it unset. |
| `include_debug` | boolean | no | Adds a `debug` object with retrieval internals. Development only. |

### 3.2 Response

```json
{
  "answer": "Here are the counter ICs from our catalog meeting your criteria...\n\n### Counter ICs Under 25 EGP\n* **74LS161 Counter**: 18 EGP [1]\n...\n\nSources:\n[1] Hardware Components Price List — 74LS161 Counter\n[2] Hardware Components Price List — CD4017 Counter",
  "query_type": "PRICE_FILTER",
  "sources": [
    {
      "source_id": 1,
      "label": "Hardware Components Price List — 74LS161 Counter",
      "kind": "component",
      "document": "hardware_components.csv",
      "document_title": "Hardware Components Price List",
      "document_id": "4fc12dfa-0fd6-4486-a8cd-a81cd9778cb1",
      "source_type": "csv",
      "source_url": null,
      "component": "74LS161 Counter",
      "component_id": "939e29e1-0a31-448f-b8a1-4c207be7ad8a",
      "page": null,
      "section": "Counter",
      "price_text": "18 EGP",
      "chunk_id": "…",
      "score": null
    }
  ],
  "structured_results": [ /* Component[] (see §4) */ ],
  "calculation": null,
  "comparison": null,
  "retrieval_metadata": {
    "query_type": "PRICE_FILTER",
    "no_answer": false,
    "timings_ms": { "total_ms": 12900.4 }
    /* … more internal fields, see §3.7 */
  },
  "debug": null
}
```

| Field | Type | What to do with it |
|---|---|---|
| `answer` | string (Markdown) | The chat bubble text. Strip the trailing `Sources:` block before rendering (§3.4). |
| `query_type` | enum | How the question was understood. Useful for a badge or for choosing a layout (§3.3). |
| `sources` | `Source[]` | Citations. `source_id` matches the `[n]` markers in `answer`. Can be empty. |
| `structured_results` | `Component[]` | The catalog items the answer is based on, with full price data. Good for product cards under the answer. Can be empty. |
| `calculation` | `Calculation \| null` | Itemized cost breakdown for "how much would X + Y cost" questions. Often `null`; see §3.6. |
| `comparison` | `string[] \| null` | Plain-sentence price comparisons, set when `query_type` is `COMPARISON`. |
| `retrieval_metadata` | object | Diagnostics. The only field the UI needs is `no_answer` (§3.7). |
| `debug` | object \| null | Only present when `include_debug: true`. |

### 3.3 `query_type` values

| Value | Example question | Suggested UI |
|---|---|---|
| `FACT_LOOKUP` | "What is the price of a 74LS85?" | Answer plus a product card from `structured_results` |
| `PRICE_FILTER` | "Which counters cost less than 25 EGP?" / "Cheapest 7-segment display?" | Answer plus a product list |
| `COMPARISON` | "Compare the DS1307 and DS3231." | Answer (often contains a table); `comparison[]` can be shown as bullet points |
| `SEMANTIC_SEARCH` | "Give me all components related to counters." | Answer plus a product list |
| `RECOMMENDATION` | "What components do I need for a digital clock?" | Long Markdown answer with sections |
| `PROJECT_GUIDE` | "How do I build a digital clock step by step?" | Long Markdown answer with sections |
| `CALCULATION` | "Estimate the total for 2 NE555 and 5 LEDs." | Answer plus a cost table from `calculation` |

### 3.4 Rendering the answer and citations

The answer ends with a plain-text sources list:

```
...answer body...

Sources:
[1] Hardware Components Price List — NE555 Timer IC
[2] Hardware Components Price List — Standard LED
```

The same information is available as structured data in `sources[]`, so strip that block and render your own:

```ts
export function splitAnswer(text: string): string {
  const i = text.search(/\n\nSources:\n/);
  return i === -1 ? text : text.slice(0, i);
}
```

- Render the result as Markdown (GFM, because comparison answers use tables).
- Optionally turn `[1]`, `[2]` into links or tooltips that point to `sources.find(s => s.source_id === n)`.
- `price_text` on each source is the exact price as written in the store's price list (for example `"15–25 EGP"`). Use it when you want the original wording.

### 3.5 Follow-up questions (history)

The server is **stateless** and keeps no conversation. The client owns the history:

```ts
type ChatTurn = { role: "user" | "assistant"; content: string };

const history: ChatTurn[] = [];

async function ask(question: string) {
  const res = await postQuery({ question, history: history.slice(-6) });
  history.push(
    { role: "user", content: question },
    { role: "assistant", content: splitAnswer(res.answer).slice(0, 4000) },
  );
  return res;
}
```

- Send the assistant text **without** the `Sources:` block, trimmed to about 4000 chars. That keeps requests small and stays within the 8000-char limit.
- "New chat" means clearing the array.

### 3.6 `calculation` (cost breakdown)

When set, it looks like this:

```ts
type Calculation = {
  items: {
    component: string;        // "NE555 Timer IC"
    component_id: string;
    quantity: string;         // decimal as string, e.g. "2"
    unit_price: string;       // formatted, e.g. "4–10 EGP"
    line_total_min: string;   // decimal as string
    line_total_max: string;
    line_total: string;       // formatted, e.g. "8–20 EGP"
    currency: string | null;
    assumed: boolean;         // true = the server guessed which product was meant
    alternatives: string[];   // other products that could match the mention
    mention: string;          // what the user typed, e.g. "NE555"
  }[];
  total_min: string | null;
  total_max: string | null;
  total: string | null;       // formatted, e.g. "33–65 EGP"
  currency: string | null;
  unresolved: string[];       // mentions that matched no product
};
```

Prices are often ranges, so totals are ranges too: show `total`, or `total_min`–`total_max`. If `assumed` is true, show the `alternatives`. List `unresolved` items as "not found in store".

> **Known limitation:** at the moment, many total-cost questions (for example "How much would 2 x NE555, 1 x breadboard and 5 x LED cost?") are classified as `FACT_LOOKUP`. The answer then lists each price, and `calculation` is `null`. Always handle `calculation === null` and fall back to the answer text.

### 3.7 "No answer" responses

If the item isn't in the catalog (for example "price of an ESP32"), you still get **HTTP 200** with:

```json
{
  "answer": "I could not find ESP32 in the current knowledge base, so I cannot give a reliable answer (no price is available for it).",
  "sources": [],
  "structured_results": [],
  "retrieval_metadata": { "no_answer": true, "...": "..." }
}
```

Use `retrieval_metadata.no_answer === true` to style the reply differently (for example a muted bubble, or suggestions to browse the catalog). Other `retrieval_metadata` fields (`timings_ms`, `route_reasons`, `analysis`, `llm_usage`, …) are diagnostics and may change, so don't build UI that depends on them.

---

## 4. Catalog endpoints

### `GET /components`

Query parameters (all optional):

| Param | Type | Notes |
|---|---|---|
| `category` | string, repeatable | `?category=Counter&category=Timer`. Values are listed below. |
| `max_price` | number | Items whose **whole** price range is ≤ this. |
| `min_price` | number | Items whose **whole** price range is ≥ this. |
| `currency` | string | `EGP` (the only currency in the current data). |
| `q` | string | Substring match on name, aliases and part numbers (`q=555`). |
| `sort` | `asc` \| `desc` | By price. |
| `limit` | 1–500 | Default 100. |
| `offset` | ≥ 0 | Default 0, for pagination. |

Example: `GET /components?category=Counter&max_price=25`

```json
{
  "items": [
    {
      "id": "939e29e1-0a31-448f-b8a1-4c207be7ad8a",
      "name": "74LS161 Counter",
      "category": "Counter",
      "aliases": ["74LS161", "74161 Counter", "74161", "4-bit synchronous binary counter", "synchronous counter"],
      "price_min": "18.00",
      "price_max": "18.00",
      "currency": "EGP",
      "price_unit": "piece",
      "price_text": "18 EGP",
      "description": "Synchronous presettable 4-bit binary counter with synchronous load and asynchronous clear.",
      "typical_uses": ["binary counting", "frequency division", "modulo-N counters in digital clocks", "timers"],
      "partial_match": false,
      "matched_by": null,
      "sources": [
        {
          "document_id": "4fc12dfa-…",
          "document_title": "Hardware Components Price List",
          "source_name": "hardware_components.csv",
          "source_type": "csv",
          "source_url": null,
          "price_min": "18.00",
          "price_max": "18.00",
          "currency": "EGP",
          "price_text": "18 EGP",
          "supplier": null
        }
      ]
    }
  ],
  "total": 2,
  "partial_matches": []
}
```

- `total` is the count of all matches, for pagination.
- `partial_matches` holds items whose price range only **partly** fits the filter (for example `15–25 EGP` against `max_price=20`). Show them separately as "may fit".
- **Price display:** when `price_min === price_max`, show one price; otherwise show a range. `price_text` is a ready-made display string.

### `GET /components/{id}`

Returns a single `Component` (same shape as an item above), or **404** `{"detail": "Component not found"}`.

### Categories

`Timer`, `Counter`, `Logic Gate`, `Comparator`, `Flip-Flop`, `Display`, `Display Driver`, `Sensor`, `RTC`, `Input Device`, `Output Device`, `Transistor`, `Passive Component`, `Breadboard`, `Power Supply`, `Voltage Regulator`, `Wiring`, `Microcontroller`, `Other`

The catalog currently has 32 components. The `category` filter also accepts loose spellings (for example `counters`).

---

## 5. `GET /health`

```json
{
  "status": "ok",
  "checks": { "database": "ok", "documents": 1, "chunks": 32, "components": 32, "...": "..." },
  "config": { "llm_model": "gemini-3.8-flash", "embedding_model": "gemini-embedding-001", "...": "..." }
}
```

`status` is `"ok"`, `"degraded"` or `"error"`. The endpoint always returns HTTP 200, so check the `status` field.

---

## 6. Errors

| Status | When | Body |
|---|---|---|
| `422` | Invalid request (for example an empty `question`) | `{"detail": [{"type": "string_too_short", "loc": ["body", "question"], "msg": "String should have at least 1 character", ...}]}` |
| `404` | Unknown component, document or job ID | `{"detail": "Component not found"}` |
| `401` | Only once API keys are enabled: missing or wrong `X-API-Key` | `{"detail": "Invalid or missing API key"}` |
| `500` | Server error | `{"detail": "Internal server error", "error_id": "e6cc16284776"}`. Show a generic message plus "Try again". Include `error_id` in bug reports; the backend can find the exact failure in the logs with it. |
| `504` | Platform timeout on a very slow answer | Vercel HTML/text page, **not JSON**. Handle non-JSON bodies. |

A generic "something went wrong, try again" with a retry button covers 500 and 504. 422 errors mean a frontend bug; `question` must be non-empty and at most 2000 chars.

---

## 7. TypeScript types

```ts
export type QueryType =
  | "FACT_LOOKUP" | "PRICE_FILTER" | "COMPARISON" | "SEMANTIC_SEARCH"
  | "RECOMMENDATION" | "PROJECT_GUIDE" | "CALCULATION";

export type Decimal = string; // e.g. "18.00"

export interface ChatTurn { role: "user" | "assistant"; content: string }

export interface QueryFilters {
  categories?: string[];
  currency?: string;
  max_price?: number;
  min_price?: number;
  document_ids?: string[];
  source_types?: string[];
  supplier?: string;
  country?: string;
}

export interface QueryRequest {
  question: string;
  history?: ChatTurn[];
  use_llm?: boolean;
  filters?: QueryFilters;
  final_k?: number;
  include_debug?: boolean;
}

export interface Source {
  source_id: number;
  label: string;
  kind: "component" | "chunk"; // catalog item vs. passage from a document
  document: string | null;
  document_title: string | null;
  document_id: string | null;
  source_type: string | null; // "csv", "pdf", "web", …
  source_url: string | null;
  component: string | null;
  component_id: string | null;
  page: number | null;
  section: string | null;
  price_text: string | null;
  chunk_id: string | null;
  score: number | null;
}

export interface PriceSource {
  document_id: string | null;
  document_title: string | null;
  source_name: string | null;
  source_type: string | null;
  source_url: string | null;
  price_min: Decimal | null;
  price_max: Decimal | null;
  currency: string | null;
  price_text: string | null;
  supplier: string | null;
}

export interface Component {
  id: string;
  name: string;
  category: string;
  aliases: string[];
  price_min: Decimal | null;
  price_max: Decimal | null;
  currency: string | null;
  price_unit: string | null;  // "piece"
  price_text: string | null;  // "15–25 EGP"
  description: string | null;
  typical_uses: string[];
  partial_match: boolean;
  matched_by: string | null;
  sources: PriceSource[];
}

export interface ComponentList {
  items: Component[];
  total: number;
  partial_matches: Component[];
}

export interface QueryResponse {
  answer: string;
  query_type: QueryType;
  sources: Source[];
  structured_results: Component[];
  calculation: Calculation | null; // see §3.6
  comparison: string[] | null;
  retrieval_metadata: { no_answer?: boolean; [k: string]: unknown };
  debug: Record<string, unknown> | null;
}
```

### Minimal client

```ts
const BASE = "https://store-ieee-cahtbot.vercel.app/api/v1";

async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 120_000);
  try {
    const res = await fetch(BASE + path, {
      ...init,
      signal: ctrl.signal,
      headers: { "Content-Type": "application/json", ...init.headers /* , "X-API-Key": KEY */ },
    });
    const text = await res.text();
    let body: any;
    try { body = JSON.parse(text); } catch { body = { detail: text }; } // 504 pages are not JSON
    if (!res.ok) throw Object.assign(new Error(body?.detail ?? res.statusText), { status: res.status, body });
    return body as T;
  } finally {
    clearTimeout(timer);
  }
}

export const postQuery = (req: QueryRequest) =>
  api<QueryResponse>("/query", { method: "POST", body: JSON.stringify(req) });

export const listComponents = (params: Record<string, string | number | string[]>) => {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) (Array.isArray(v) ? v : [v]).forEach((x) => qs.append(k, String(x)));
  return api<ComponentList>(`/components?${qs}`);
};
```

---

## 8. Example questions for testing

These are the questions shown in the reference UI, with the `query_type` each currently gets:

| Question | `query_type` |
|---|---|
| What is the price of a 74LS85 comparator? | `FACT_LOOKUP` |
| Which counter ICs cost less than 25 EGP? | `PRICE_FILTER` |
| What components can I use to build a digital clock? | `RECOMMENDATION` |
| Compare the DS1307 and DS3231. | `COMPARISON` |
| What is the cheapest 7-segment display? | `PRICE_FILTER` |
| Give me all components related to counters. | `SEMANTIC_SEARCH` |
| What components do I need for a timer circuit? | `RECOMMENDATION` |
| Which sensor is cheaper, HC-SR04 or IR obstacle sensor? | `FACT_LOOKUP` |
| How much would 2 x NE555, 1 x breadboard and 5 x LED cost? | `FACT_LOOKUP` (see §3.6) |
| What is the price of an ESP32? | `FACT_LOOKUP`, no answer (not in catalog) |

---

## 9. Admin endpoints (reference)

For an internal admin screen only. Details and try-it-out forms are at `/docs`.

- **`POST /ingest/upload`**: `multipart/form-data` with `file` (required), plus optional `title`, `source_type` (`pdf`, `docx`, `csv`, `excel`, `text`), `force` (bool, re-ingest an unchanged file), `visibility` (`public` | `organization` | `private`) and `run_in_background` (bool). Returns `{ job_id, status, document_id, chunks_created, components_upserted, replaced_previous, message, stats }`. Vercel limits request bodies to about **4.5 MB**, so larger files will fail even though the server allows 50 MB. Uploaded files are stored temporarily; the extracted content is saved in the database.
- **`POST /ingest`**: `{ "source": "https://…", "source_type": "web", "title": "…", "background": false }`.
- **`GET /jobs/{job_id}`**: poll a job started with `run_in_background` / `background`. `status` goes `pending` → `running` → `completed` | `failed`, and `error` explains failures.
- **`GET /documents?limit=&offset=&source_type=`** → `{ items: Document[], total }`. **`GET /documents/{id}?chunk_limit=20`** → the document plus `chunk_count` and `chunks[]`. **`DELETE /documents/{id}`** → `204`.
- **`POST /search`**: `{ "query": "decade counter", "top_k": 5, "rerank": true }` → `{ hits: [{ chunk_id, document_title, content, section, page, metadata, scores, ranks }], retrieval_metadata }`. Raw retrieval with no answer generated.

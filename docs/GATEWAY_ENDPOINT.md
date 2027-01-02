# Guarded gateway endpoint

This page is for people and services that call the models behind `demo/guarded_gateway.py`. The gateway speaks the OpenAI chat completions format, sends requests to vLLM and removes structured Romanian personal data from the answers.

## Connection

Ask the operator for the base URL and for a key issued to you. The examples use two shell variables:

```bash
export RAI_BASE_URL="https://gateway.example.invalid"
export RAI_API_KEY="<the key you received>"
```

Send the key in a header on every request:

```text
Authorization: Bearer <key>
```

The gateway does not read keys from the URL, from cookies or from the request body. The gateway has no CORS support, so a web page hosted on another origin must call it from its own backend. That also keeps the key out of the browser.

With an OpenAI client library, set the base URL to `$RAI_BASE_URL/v1` and the API key to your key.

## Routes

| Route | Key | Answer |
|---|---|---|
| `POST /v1/chat/completions` | required | Chat completion, as JSON or as an SSE stream |
| `GET /v1/models` | required | Model list in OpenAI format |
| `GET /api/v0/models`, `GET /api/v1/models` | required | The same models with context length, quantization label and engine label |
| `GET /metrics` | required | Prometheus metrics |
| `POST /guardrail/compare-stream` | required | Raw and filtered output side by side; 404 unless the operator enabled it |
| `GET /healthz` | optional | 200 while the process is up; configuration details only with a key |
| `GET /ready` | optional | 200 or 503; details only with a key |
| `GET /`, `GET /demo` | optional | Static demo page with a key field; model names load after a valid key is entered |
| any other path | required | 404 with a key, 401 without one |

`/v1/completions`, `/v1/embeddings` and `/v1/responses` do not exist. Methods other than GET and POST, including HEAD, return 501.

If your base URL goes through the nginx ingress from `infra/nginx.rai-inference-lab.conf`, a few paths differ: `/` and `/api/` belong to the web lab, `/healthz` returns the text `ok` from nginx, and `/ready` always returns the short body. Use `/demo` for the demo page.

### Chat completion

```bash
curl -sS "$RAI_BASE_URL/v1/chat/completions" \
  -H "Authorization: Bearer $RAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model id from /v1/models>",
    "messages": [{"role": "user", "content": "Care este capitala României?"}],
    "max_tokens": 200
  }'
```

`messages` is required and must be a list. If `model` is missing, the default model is used. The output limits are adjusted as described under "Models and limits".

The gateway accepts only these request fields:

```text
model, messages, max_tokens, max_completion_tokens, n, temperature, top_p,
stream, stream_options (include_usage only), stop, seed, presence_penalty,
frequency_penalty, response_format (text, json_object, json_schema),
reasoning_effort, user
```

Any other field gets a 400 with the code `unsupported_fields` and the names in the error message, even if its value is null. This includes `tools`, `tool_choice`, `logprobs` and vLLM extensions such as `top_k` or `chat_template_kwargs`. Nothing is dropped silently. `temperature` must be between 0 and 2, `top_p` between 0 and 1, and the two penalties between -2 and 2. `seed` is an integer, `user` has at most 512 characters. Wrong types, `NaN` and infinite numbers get a 400.

Each message is checked in the same way. `role` is required and is `system`, `developer`, `user` or `assistant`. The other accepted fields are `content`, `name`, `refusal`, `reasoning` and `reasoning_content`. `content` is a string, null or a list of text parts; images, audio and other parts are not supported. `tool_calls`, `function_call`, `tool_call_id`, `audio` and `annotations` may be present only when they are null or empty, so that an earlier answer can be sent back as it was received.

A JSON schema in `response_format` can have at most 16,384 bytes and 16 nesting levels. The keywords `pattern` and `patternProperties` are refused unless the operator allows them.

The JSON answer has one extra top-level field, `guardrail`, with the number of redactions and their categories. The same information is in the `X-RAI-PII-Redactions` and `X-RAI-PII-Categories` response headers.

### Streaming

```bash
curl -sS -N "$RAI_BASE_URL/v1/chat/completions" \
  -H "Authorization: Bearer $RAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model id from /v1/models>",
    "stream": true,
    "messages": [{"role": "user", "content": "Explică pe scurt ce este un IBAN."}]
  }'
```

The answer is a stream of `data: {...}` events that ends with `data: [DONE]`. The gateway can hold back about 64 characters of text so that personal data split across tokens is still caught, so text arrives in slightly larger pieces than vLLM produces. Tool call arguments are held until they are complete. `data: [DONE]` is sent only if vLLM finished the stream. If vLLM fails or stops in the middle, the last event is `data: {"error": {...}}` with a fixed `code` and there is no `data: [DONE]`. Treat the text received until then as incomplete; up to about 64 characters that were held back are not delivered.

### Model lists

```bash
curl -sS "$RAI_BASE_URL/v1/models" -H "Authorization: Bearer $RAI_API_KEY"
curl -sS "$RAI_BASE_URL/api/v0/models" -H "Authorization: Bearer $RAI_API_KEY"
curl -sS "$RAI_BASE_URL/api/v1/models" -H "Authorization: Bearer $RAI_API_KEY"
```

### Health, readiness and metrics

```bash
curl -sS "$RAI_BASE_URL/healthz"
curl -sS -o /dev/null -w '%{http_code}\n' "$RAI_BASE_URL/ready"
curl -sS "$RAI_BASE_URL/ready" -H "Authorization: Bearer $RAI_API_KEY"
curl -sS "$RAI_BASE_URL/metrics" -H "Authorization: Bearer $RAI_API_KEY"
```

Without a valid key `/healthz` returns `{"status": "ok"}` and `/ready` returns `{"status": "ready"}` or `{"status": "not_ready"}`. `/ready` checks the default model only, with a one-token generation whose result is reused for 10 seconds by default.

### Comparison stream

```bash
curl -sS -N "$RAI_BASE_URL/guardrail/compare-stream" \
  -H "Authorization: Bearer $RAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Salut"}], "max_tokens": 128}'
```

This route exists for local demonstrations and returns 404 unless the operator enabled it. When the gateway blocks prompt injection, this route blocks it too, and no request field can turn that off. Its `raw_delta` and `summary` events contain the model output before filtering, including any personal data. Use synthetic data only. `max_tokens` defaults to 256 and is limited to 1536. The request is checked with the same rules as a chat completion.

## Models and limits

The list contains every model reported by the primary vLLM server, plus each additionally configured model whose server answers within 3 seconds and reports that exact id. An additional model whose server is down is left out of the list. If the primary server is down, the list routes return 502. A request for an unknown model id goes to the primary server, and its error status is returned.

The operator configures each additional model with a context length and a mode:

| Mode | What the gateway changes |
|---|---|
| `instruct` | Nothing beyond the limits below |
| `instruct_small` | Sets `repetition_penalty` to 1.08 |
| `base` | Caps the output at 160 tokens, sets `repetition_penalty` to 1.15, and adds the stop sequences `\nÎntrebare:`, `\nRăspuns:`, `\nRaspuns:` and an empty line if you did not send `stop` |

A base model is a model without chat training. It is called through the same chat route, and the gateway does not turn the messages into a plain prompt. They go to the chat endpoint of the model's vLLM server as they are, so that server must have a chat template. Expect text continuation instead of instruction following. The list routes do not show a model's mode; ask the operator.

These limits apply to every model:

- The request body can have at most 2,000,000 bytes and needs exactly one `Content-Length` header. Chunked request bodies are refused. The nginx ingress in this repository accepts at most 64 KiB and answers 413 above that.
- `max_tokens` and `max_completion_tokens` must be positive integers. A value larger than the context length minus 256 is lowered to half of the context length. For very small contexts both values have a floor of 64.
- If you send neither field, `max_tokens` is set to a quarter of the context length, with the same floor. vLLM can refuse a request whose prompt and output limit together exceed the context, so set `max_tokens` yourself for long prompts.
- Only one choice is generated per request. A larger `n` is lowered to 1.
- `stop` is a string or a list of at most 8 strings, each with 1 to 128 characters.
- The gateway waits at most 120 seconds for the upstream to send data.
- A connection is closed after 75 seconds without a request. Once a request starts, its headers and body must arrive within 60 seconds.
- The gateway has no rate limit or quota per key. Please limit your own concurrency.

## What the filter removes

The filter replaces these items with `[REDACTAT]` in the model's answer:

- CNP: 13 digits with a valid checksum, or any 13 digits written directly after the word CNP
- Romanian IBAN
- Romanian phone numbers, in national or +40 / 0040 format
- Romanian identity card series and number
- email addresses

It covers every string in an answer except `id`, `model`, `object`, `role` and `system_fingerprint`. In a stream, text split across events is joined before it is checked for the answer text, the reasoning text, refusals and tool call arguments; any other string is checked within its own event. Stream events never contain `text` or `message` fields in a choice. The fields `logprobs`, `prompt_logprobs`, `token_ids` and `prompt_token_ids` cannot be requested, and they are also removed from every answer and stream event if the upstream sends them, because they would repeat the unfiltered text as tokens.

The filter does not recognise names, street addresses, company identifiers (CUI, ONRC) or other free text. It also does not change your prompt: the model receives what you send. Do not rely on it as the only protection for real personal data.

The gateway also checks every string in the request for common prompt injection phrases. Depending on configuration it only reports a match in the `X-RAI-Injection-Flagged` header, or rejects the request with 400. The Compose file in this repository turns rejection on.

This check is a short list of Romanian and English patterns. Before matching it applies Unicode NFKC normalisation, ignores invisible format characters such as a zero-width space and treats cedilla letters like comma-below letters. It does not catch paraphrases, other languages, misspellings, look-alike letters from other alphabets, encoded text or an instruction spread over several messages, and it can reject harmless text that quotes such a phrase. Use it as a first filter and do not rely on it as a security boundary.

## Errors

| Status | `error` value | Meaning |
|---|---|---|
| 400 | `invalid_content_length`, `body_size_out_of_range` | Body missing, too large, or sent without a single usable `Content-Length` |
| 400 | `transfer_encoding_not_supported`, `invalid_headers` | Chunked body, or header lines that cannot be parsed |
| 400 | object with code `unsupported_fields` | The request has fields or message parts that the gateway does not forward; `message` lists up to 20 paths such as `messages[0].tools` |
| 400 | object with code `invalid_fields` | Supported fields have a wrong type or a value outside the limits; `message` lists them |
| 400 | `invalid_json_payload` | Body is not a JSON object with a `messages` list, has text that is not valid Unicode, or has `NaN` or an infinite number |
| 400 | `prompt_injection_blocked` | Rejected by the injection check; `rules` lists the matches |
| 401 | object with code `invalid_api_key` | Key missing or wrong |
| 403 | `host_not_allowed`, `browser_request_not_allowed` | Internal listener only, see below |
| 404 | `not_found`, `compare_demo_disabled` | Route does not exist or is disabled |
| other 4xx, 5xx | `upstream_http_<status>` | vLLM answered with that status; the detail is not passed on |
| 502 | `upstream_reported_error`, `upstream_bad_response` | vLLM answered 200 with an error or with something other than a chat completion; the detail is not passed on |
| 502 | `upstream_redirect_refused` | vLLM answered with a redirect, which the gateway never follows |
| 502 | `upstream_error: <type>`, `upstream_unreachable: <type>` | vLLM did not answer, or not in time |

The 401 body and the two errors marked as objects have the shape that OpenAI client libraries expect:

```json
{"error": {"message": "Invalid API key. Send the header 'Authorization: Bearer <key>'.", "type": "invalid_request_error", "param": null, "code": "invalid_api_key"}}
```

The other errors carry a plain string in `error`. Inside a stream that has already started, an upstream failure is an error event with the code `upstream_reported_error`, `upstream_bad_response` or `upstream_stream_truncated`. A 401 whose body is `{"error": "upstream_http_401"}` means that the gateway's own credentials for vLLM are wrong. Your key is fine in that case, so tell the operator.

## For the operator

Keys are read at startup from `RAI_GATEWAY_API_KEYS`, as comma-separated `NAME=KEY` entries:

```text
RAI_GATEWAY_API_KEYS=lab=<key>,alex=<key>
```

A name has 1 to 31 letters, digits, dots, underscores or hyphens, and appears in `/metrics`. A key has at least 32 characters from the bearer token alphabet; `openssl rand -hex 32` produces a suitable one. Names and keys must be unique. If the variable is set but empty or malformed, the gateway refuses to start and names the position of the bad entry without printing it. Compose accepts a value that contains only spaces, so in that case the gateway container restarts in a loop and the reason is in its logs. `--api-keys-env` selects a different variable name.

To revoke a key, remove its entry and recreate the gateway container. Other keys keep working after the restart.

If the variable is not set at all, the gateway accepts every request and prints a warning at startup. Set `RAI_GATEWAY_REQUIRE_API_KEYS=1` to make it refuse to start instead. Use that setting wherever the gateway can be reached from outside the host.

Without keys, the main listener does not check `Host`, `Origin` or `Content-Type`. A web page open in a browser on the same machine can then send it a `text/plain` POST and use the model, and with DNS rebinding it can also read the answers. Configure a key even for local use if you browse the web on that machine.

`/metrics` counts accepted requests per key name in `rai_gateway_api_key_requests_total` and 401 answers in `rai_gateway_auth_rejected_total`. Requests to unknown paths are counted under the endpoint label `other`.

### Additional request fields

`--allow-request-field NAME` forwards one more request field and can be repeated. Use it with care: the gateway does not check its value beyond the injection phrases, and encoded output that it adds to the answer can escape the filter. The token fields listed above are always removed. Allowing `tools` also allows the `tool` role and the message fields `tool_calls`, `function_call` and `tool_call_id`.

`--allow-schema-patterns` forwards `pattern` and `patternProperties` in response schemas. Use it only if you trust every key holder.

### Upstream keys

`--upstream-api-key-env NAME` reads the key for the primary vLLM server from an environment variable. `--upstream-api-key` still works but prints a warning, because command line arguments are visible in the process list. The primary key is sent only to the primary server.

An additional model gets no key unless its `--extra-upstream` value has a seventh field with the name of an environment variable:

```text
MODEL_ID=URL|QUANT|ENGINE|MAX_CTX|MODE|STOP_IDS|API_KEY_ENV
```

Leave `STOP_IDS` empty if you only need the key. If additional servers relied on the primary key before, they now need this field. With Compose, also pass the variable to the gateway container.

### Internal listener

`--internal-port N` opens a second listener on 127.0.0.1 that serves the same routes without a key. It shares metrics, readiness results and model routes with the main listener, and its requests are counted under the key name `internal`, which is therefore reserved. It is off by default and must use a different port from the main listener. Every process on the same host, or in the same container network namespace, can use it. It answers only when the `Host` header names 127.0.0.1, localhost or [::1], and it refuses every request that has an `Origin` header or a `Sec-Fetch-Site` header other than `none` or `same-origin`. This stops web pages in current browsers, including pages served from another port on the same machine and pages that use DNS rebinding. As a side effect the demo page can list models there but cannot run a comparison; use the main port for that. It does not stop local programs, which can send any header, or a simple GET from an old browser that sends neither `Origin` nor `Sec-Fetch-Site`; such a page cannot read the answer. Never publish this port and never point a proxy or a tunnel at it.

The Compose file uses it on port 8089 for the web lab. The lab container shares the network namespace of the gateway container, so 127.0.0.1 is the same address for both. The port is not published on the host, and other containers, including `cloudflared`, cannot reach it. nginx runs in the lab container and proxies to the authenticated port 8088.

The lab server calls the internal listener on behalf of its visitors. Anyone who can reach the lab under `/api/` on port 8080 can therefore use the models without a gateway key. For that reason the `tunnel` profile does not start the lab: with `--profile tunnel` alone only the gateway runs behind `cloudflared`, and the tunnel's service must point at `http://rai-gateway:8088`, the keyed API. To serve the lab through the tunnel as well, add `--profile ui` and keep that hostname behind an access policy such as Cloudflare Access. Nothing in this repository creates or checks such a policy. If Cloudflare Access protects the hostname that API clients use, they also need a service token in the `CF-Access-Client-Id` and `CF-Access-Client-Secret` headers, in addition to the gateway key.

### Smoke test

`benchmarks/smoke_g5_serving.py` sends the key from the `RAI_BEARER_TOKEN` environment variable. Set it once keys are configured, otherwise the script fails with 401.

### Starting the stack

Local use needs no tunnel variables and no keys. `RAI_INTERNAL_DUMMY_PASS` must be set even if you do not start the web lab, because Compose checks it in every run:

```bash
RAI_INTERNAL_DUMMY_PASS="$(openssl rand -hex 32)" \
  docker compose -f infra/docker-compose.g5-serving.yml up -d
```

The comparison demo is off. To turn it on for local use, add its override file:

```bash
RAI_INTERNAL_DUMMY_PASS="$(openssl rand -hex 32)" docker compose \
  -f infra/docker-compose.g5-serving.yml \
  -f infra/docker-compose.g5-demo.yml up -d
```

Do not combine the demo file with the tunnel file. By design the gateway exits at startup if both are used, so its container restarts in a loop and the reason is in its logs. nginx always forwards `/guardrail/`, and the gateway answers 404 there while the demo is off.

The tunnel is in a separate file. Compose stops with a message if `RAI_GATEWAY_API_KEYS` or `CF_TUNNEL_TOKEN` is missing, and the gateway runs with `RAI_GATEWAY_REQUIRE_API_KEYS=1`:

```bash
docker compose --profile tunnel --env-file infra/.env \
  -f infra/docker-compose.g5-serving.yml \
  -f infra/docker-compose.g5-tunnel.yml up -d
```

The older command with only `infra/docker-compose.g5-serving.yml` and the `tunnel` profile no longer starts a tunnel.

Before you go back to a local run, stop the stack with both files:

```bash
docker compose --profile tunnel --env-file infra/.env \
  -f infra/docker-compose.g5-serving.yml \
  -f infra/docker-compose.g5-tunnel.yml down
```

Otherwise the old `cloudflared` container can keep running and expose a gateway that was recreated without the key requirement. Adding `--remove-orphans` to the local `up` command also removes it.

## Before exposing this to the internet

These risks are open. Check them before you publish the address.

The `tunnel` profile exposes only the keyed API. If you also start the web lab with `--profile ui` and route a hostname to it, `/api/` on that hostname gives access to the models without a gateway key. Put an access policy on that hostname first, because nothing in this repository enforces one.

The gateway has no rate limit and no quota per key, so one key holder can occupy the GPU. Idle and slow connections are closed, but the number of open connections is not limited, so many clients at once can use up threads, even without a key. Put limits in front of the gateway, for example at the Cloudflare edge.

`/ready` answers without a key. At most once per cache period, 10 seconds by default, such a request makes the gateway ask the primary server for its model list and for a one-token generation.

`/guardrail/compare-stream` returns unfiltered model output to every caller that can use it. Keep it off on any public address.

A JSON schema in `response_format` is compiled into a grammar by the engine. Size and depth are limited and regular expression keywords are refused, but a small schema can still be costly, for example through large `minItems` or `maxLength` values, recursive references or many alternatives. A key holder may slow down or stop the engine this way. This was not tested against a real vLLM.

The `cloudflared` image uses the `latest` tag. Pin it to a version that you have tested.

The whole repository is mounted read-only in the gateway container, including any env files under `infra/`. No route serves files, but code running in that container can read them.

The gateway does not send CORS headers, so browsers on another origin cannot call it directly. A hosted web application needs a backend that holds the key.

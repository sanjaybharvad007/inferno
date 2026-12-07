// k6 load test for the HTTP gateway (or any OpenAI-compatible server).
//
//   k6 run -e URL=http://localhost:8000 -e VUS=32 -e DURATION=60s bench/k6/load.js
//   k6 run -e URL=http://localhost:8001 -e MODEL=<served-model> -e VUS=32 bench/k6/load.js   # vLLM
//
// Non-streaming requests: k6 measures end-to-end latency and this script
// derives tokens/second from the usage block. For time-to-first-token and
// inter-token latency use bench/loadgen.py, which reads the SSE stream.
import http from 'k6/http';
import { check } from 'k6';
import { Counter, Trend } from 'k6/metrics';

const URL = __ENV.URL || 'http://localhost:8000';
const MODEL = __ENV.MODEL || 'inferno';
const MAX_TOKENS = parseInt(__ENV.MAX_TOKENS || '64');

const tokens = new Counter('completion_tokens');
const perToken = new Trend('ms_per_token', true);
const shed = new Counter('shed_429');

export const options = {
  scenarios: {
    closed_loop: {
      executor: 'constant-vus',
      vus: parseInt(__ENV.VUS || '8'),
      duration: __ENV.DURATION || '30s',
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
  },
  summaryTrendStats: ['avg', 'med', 'p(95)', 'p(99)', 'max'],
};

const WORDS = 'the of and to in is that for it as was with be by on not he this are or his from at which'.split(' ');
function prompt(n) {
  let out = [];
  for (let i = 0; i < n; i++) out.push(WORDS[Math.floor(Math.random() * WORDS.length)]);
  return out.join(' ');
}

export default function () {
  const body = JSON.stringify({ model: MODEL, prompt: prompt(50), max_tokens: MAX_TOKENS, temperature: 0 });
  const res = http.post(`${URL}/v1/completions`, body, {
    headers: { 'Content-Type': 'application/json' },
    timeout: '120s',
    responseCallback: http.expectedStatuses(200, 429),
  });
  if (res.status === 429) {
    shed.add(1);
    return;
  }
  const ok = check(res, { 'status 200': (r) => r.status === 200 });
  if (!ok) return;
  const n = res.json('usage.completion_tokens') || 0;
  tokens.add(n);
  if (n > 0) perToken.add(res.timings.duration / n);
}

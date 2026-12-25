// One step of the load test: a number of callers who each wait for an answer and then ask again.
// loadtest/run.sh runs the steps.
import { check } from "k6";
import exec from "k6/execution";
import http from "k6/http";

const { KIND, CALLERS, SECONDS, CHECKS, KEY, URL } = __ENV;
const requests = JSON.parse(open("./requests.json"));
// A question about another state is a new question, so no answer comes from a cache.
const STATES = "AL,AZ,AR,CA,CO,CT,DE,FL,GA,ID,IL,IN,IA,KS,KY,LA,ME,MD,MI,MN,MS,MO,MT,NE,NV,NH,NM,NY".split(",");

const vus = Number(CALLERS);
export const options = {
  scenarios: {
    load:
      KIND === "lookup"
        ? { executor: "constant-vus", vus, duration: `${SECONDS}s`, gracefulStop: "30s" }
        : { executor: "shared-iterations", vus, iterations: Number(CHECKS), maxDuration: "30m" },
  },
  summaryTrendStats: ["med", "p(95)", "max", "count"],
};

function question(number) {
  if (KIND !== "lookup") return requests.checks[number % requests.checks.length];
  const { lookups } = requests;
  const state = STATES[Math.floor(number / lookups.length) % STATES.length];
  return { ...lookups[number % lookups.length], state };
}

// An answer from a cache says nothing about load, so it counts as failed.
function isFresh(result) {
  if (result.from_cache) return false;
  return KIND === "lookup" || (result.calls.length > 0 && !result.calls.some((call) => call.cached));
}

export default function () {
  const reply = http.post(URL, JSON.stringify(question(exec.scenario.iterationInTest)), {
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${KEY}` },
    timeout: "600s",
  });
  check(reply, { answered: (r) => r.status === 200 && isFresh(r.json()) });
}

export function handleSummary({ metrics, state }) {
  const time = metrics.http_req_duration.values;
  const answered = metrics.checks.values.rate;
  const perMinute = (time.count / state.testRunDurationMs) * 60000;
  const seconds = (ms) => (ms / 1000).toFixed(2);
  const cells = [vus, time.count, perMinute.toFixed(1), seconds(time.med), seconds(time["p(95)"]), seconds(time.max), `${Math.round((1 - answered) * 100)}%`];
  return { stdout: cells.map((cell) => String(cell).padStart(9)).join("") + "\n" };
}

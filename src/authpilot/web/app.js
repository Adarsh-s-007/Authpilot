"use strict";

// Everything on this page is put in as text and never as HTML, because policies, charts and model
// answers are not to be trusted.

const STATUS = {
  required: ["Prior authorization is required", "The insurer must approve this before it is done."],
  not_required: ["No prior authorization needed", "According to the insurer's list, you do not have to send a request."],
  conditional: ["It depends", "The insurer's rule needs something that the request leaves out. See the points to check."],
  not_found: ["Not settled", "The insurer's documents do not answer this. Ask the insurer."],
};
// What needs work comes first.
const VERDICT = {
  not_met: ["✕", "Not met"],
  missing_evidence: ["?", "Missing evidence"],
  met: ["✓", "Met"],
};
const EXAMPLES = [
  ["A document is missing", "Lumbar MRI", "Lumbar spine MRI (CPT 72148) for patient #1043, payer: UnitedHealthcare commercial"],
  ["Everything is met", "Lumbar MRI", "Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare commercial"],
  ["Something is not met", "Gastric bypass", "Laparoscopic gastric bypass (CPT 43644) for patient #1303, payer: UnitedHealthcare commercial"],
  ["No patient, only the insurer's rule", "Lumbar MRI, Cigna", "Lumbar spine MRI (CPT 72148), payer: Cigna"],
];

const $ = (id) => document.getElementById(id);
const answer = $("answer");
let key = sessionStorage.getItem("key") || "";

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function list(items) {
  const node = el("ul");
  node.append(...items.map((item) => el("li", item)));
  return node;
}

function part(title, ...nodes) {
  const node = el("section");
  node.append(el("h3", title), ...nodes);
  return node;
}

// Clinics file paper charts with one colored label per digit, so that a wrong folder stands out.
function digits(number) {
  const node = el("span", "", "digits");
  const labels = [...number].map((digit) => el("span", digit, /\d/.test(digit) ? `d${digit}` : ""));
  for (const label of labels) label.setAttribute("aria-hidden", "true");
  node.append(el("span", `#${number}`, "hidden"), ...labels);
  return node;
}

function count(number, one, many) {
  return `${number} ${number === 1 ? one : many}`;
}

function link(citation) {
  const words = `${citation.title}, version ${citation.version}, ${citation.locator}`;
  if (!/^https?:\/\//.test(citation.source_url)) return el("span", words);
  const node = el("a", words);
  node.href = citation.source_url;
  node.target = "_blank";
  node.rel = "noopener noreferrer";
  return node;
}

function sources(citations) {
  const node = el("p", citations.length ? "Policy: " : "", "meta");
  citations.forEach((citation, index) => node.append(index ? "; " : "", link(citation)));
  return node;
}

// The draft holds the chart entries that the answer rests on.
function chartEntries(draft) {
  const found = {};
  for (const { resource } of draft?.bundle.entry ?? []) {
    const name = resource.code?.text ?? resource.medicationCodeableConcept?.text;
    if (!name) continue;
    const period = resource.performedPeriod ?? resource.effectivePeriod;
    const day = period
      ? `${period.start} to ${period.end ?? "now"}`
      : resource.onsetDateTime ?? resource.performedDateTime ?? resource.effectiveDateTime ?? resource.authoredOn;
    const value = resource.valueQuantity && `${resource.valueQuantity.value} ${resource.valueQuantity.unit ?? ""}`;
    const notes = (resource.note ?? []).map((note) => note.text);
    found[`${resource.resourceType}/${resource.id}`] = [day, name, value, ...notes].filter(Boolean).join(" · ");
  }
  return found;
}

function badge(verdict) {
  const [sign, words] = VERDICT[verdict];
  const node = el("span", "", "badge");
  const icon = el("span", sign, "sign");
  icon.setAttribute("aria-hidden", "true");
  node.append(icon, words);
  return node;
}

function criterion(item, entries) {
  const node = el("li", "", item.verdict);
  const policy = el("div");
  policy.append(el("h4", "The policy asks for"), el("blockquote", item.criterion), sources(item.citations));
  const chart = el("div");
  const shown = item.evidence.map((ref) => entries[ref] ?? ref);
  chart.append(el("h4", "The chart shows"), shown.length ? list(shown) : el("p", "Nothing about this.", "meta"));
  const why = el("details");
  why.append(el("summary", "The model's explanation"), el("p", item.rationale));
  chart.append(why);
  const both = el("div", "", "compare");
  both.append(policy, chart);
  const top = el("div", "", "top");
  top.append(badge(item.verdict), review(node, item));
  node.append(top, both);
  return node;
}

// Two buttons of which at most one is pressed.
function review(node, item) {
  const group = el("div", "", "review");
  group.setAttribute("role", "group");
  group.setAttribute("aria-label", "Your review");
  group.dataset.criterion = item.criterion;
  const choices = { seen: "I checked it", other: "Does not apply" };
  group.append(...Object.entries(choices).map(([value, words]) => {
    const choice = button(words, () => {
      group.dataset.mark = group.dataset.mark === value ? "" : value;
      for (const each of group.children) each.setAttribute("aria-pressed", String(each.dataset.value === group.dataset.mark));
      node.classList.toggle("other", group.dataset.mark === "other");
      countSeen();
    });
    choice.dataset.value = value;
    choice.setAttribute("aria-pressed", "false");
    return choice;
  }));
  return group;
}

function marks() {
  return [...answer.querySelectorAll(".review")];
}

function countSeen() {
  const seen = marks().filter((group) => group.dataset.mark).length;
  for (const node of answer.querySelectorAll(".seen")) node.textContent = `${seen} of ${marks().length} checked`;
}

// AuthPilot sometimes lists a criterion that is for other patients. A person can say so in the draft.
function reviewed(packet) {
  const others = marks().filter((group) => group.dataset.mark === "other").map((group) => `- ${group.dataset.criterion.replaceAll("\n", " ")}`);
  return others.length ? `${packet.trimEnd()}\n\n## Does not apply to this patient, according to the reviewer\n\n${others.join("\n")}\n` : packet;
}

function save(name, type, text) {
  const node = el("a");
  node.href = URL.createObjectURL(new Blob([text], { type }));
  node.download = name;
  node.click();
  URL.revokeObjectURL(node.href);
}

function button(text, action, className = "plain") {
  const node = el("button", text, className);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function draftPart(draft, request) {
  const name = `${request.patient_id}-${request.code}-${request.date_of_service}`;
  const copy = button("Copy the draft", async () => {
    await navigator.clipboard.writeText(reviewed(draft.packet));
    copy.textContent = "Copied ✓";
    setTimeout(() => (copy.textContent = "Copy the draft"), 2500);
  }, "main");
  const actions = el("div", "", "actions");
  actions.append(
    copy,
    button("Save as text", () => save(`${name}.md`, "text/markdown", reviewed(draft.packet))),
    button("Save as FHIR", () => save(`${name}.json`, "application/json", JSON.stringify(draft.bundle, null, 2))),
  );
  const text = el("details");
  text.append(el("summary", "Read the draft"), el("pre", draft.packet));
  const note = el("p", "Nothing has been sent. ", "meta");
  note.append(el("span", "", "seen"), ".");
  const node = part("Your draft", note, actions, text);
  node.className = "draft";
  return node;
}

function nextSteps({ criteria, warnings }, draft) {
  const having = (verdict) => criteria.filter((item) => item.verdict === verdict).length;
  const steps = [];
  const documents = draft.missing_documents.length;
  if (documents) steps.push(`Get ${count(documents, "missing document", "missing documents")}.`);
  if (having("not_met")) steps.push(`Show the doctor ${count(having("not_met"), "point that is", "points that are")} not met. The insurer may refuse.`);
  if (warnings.length) steps.push("Read the points to check.");
  if (criteria.length) steps.push("Compare each thing the policy asks for with the chart.");
  steps.push("Complete the open items.", "Copy the draft and send it to the insurer yourself.");
  const node = el("ol");
  node.append(...steps.map((step) => el("li", step)));
  const next = part("What to do next", node);
  next.className = "next";
  return next;
}

// Without a patient there is no chart to compare, which is easy to overlook.
function patientPart(request) {
  const input = Object.assign(el("input"), { id: "add-patient", placeholder: "1042", autocomplete: "off" });
  const label = el("label", "Patient number");
  label.htmlFor = input.id;
  const row = el("form", "", "row");
  row.append(input, el("button", "Continue"));
  row.addEventListener("submit", (event) => {
    event.preventDefault();
    const patient_id = input.value.trim().replace(/^#/, "");
    if (patient_id) send({ ...request, patient_id });
    else input.focus();
  });
  const words = "Add a patient number, and AuthPilot drafts the request from the chart. If it has the insurer's coverage policy, it also compares the chart with it.";
  const node = part("Go on with a patient", el("p", words), label, row);
  node.className = "go-on";
  return node;
}

function banner(kind, title, words) {
  const node = el("div", "", `banner ${kind}`);
  const heading = el("h2", title);
  heading.tabIndex = -1;
  node.append(heading, el("p", words));
  return node;
}

function tally(criteria) {
  const node = el("ul", "", "tally");
  for (const verdict of Object.keys(VERDICT)) {
    const number = criteria.filter((item) => item.verdict === verdict).length;
    if (!number) continue;
    const share = el("li", `${number} ${VERDICT[verdict][1].toLowerCase()}`, verdict);
    share.style.flexGrow = number;
    node.append(share);
  }
  return node;
}

function about(request) {
  const node = el("dl", "", "about");
  const facts = {
    Patient: request.patient_id && digits(request.patient_id),
    Procedure: request.procedure,
    Code: request.code,
    Date: request.date_of_service,
  };
  for (const [name, value] of Object.entries(facts)) {
    if (!value) continue;
    const pair = el("div");
    const shown = el("dd");
    shown.append(value);
    pair.append(el("dt", name), shown);
    node.append(pair);
  }
  return node;
}

function show({ question, check, draft }) {
  if (question) return present(banner("conditional", "One question first", question), el("p", "Add it to your request and press Check again."));
  const { request, requirement, criteria, warnings } = check;
  const overview = el("div", "", "overview");
  if (draft) overview.append(nextSteps(check, draft));
  overview.append(part("Why", el("p", requirement.rationale), sources(requirement.citations)));
  if (warnings.length) overview.append(part("Points to check", list(warnings)));
  const nodes = [banner(requirement.status, ...STATUS[requirement.status]), about(request), overview];
  if (!request.patient_id && requirement.status !== "not_required") nodes.push(patientPart(request));
  if (draft?.missing_documents.length) {
    const missing = part("Missing documents", list(draft.missing_documents));
    missing.className = "note";
    nodes.push(missing);
  }
  if (criteria.length) {
    const entries = chartEntries(draft);
    const order = Object.keys(VERDICT);
    const sorted = [...criteria].sort((one, two) => order.indexOf(one.verdict) - order.indexOf(two.verdict));
    const node = el("ul", "", "criteria");
    node.append(...sorted.map((item) => criterion(item, entries)));
    nodes.push(part("What the policy asks for", tally(criteria), node));
  }
  if (draft) nodes.push(part("Open items", list(draft.to_complete)), draftPart(draft, request));
  present(...nodes);
  countSeen();
}

function present(...nodes) {
  answer.replaceChildren(...nodes);
  answer.querySelector("h2")?.focus({ preventScroll: true });
  // Below the form on a narrow screen, where nobody would see it appear.
  if (matchMedia("(max-width: 900px)").matches) answer.scrollIntoView({ behavior: "smooth" });
}

function mode() {
  return document.querySelector("[name=mode]:checked").value;
}

function question() {
  if (mode() === "text") return { text: $("text").value.trim() };
  const [payer, lob] = $("plan").value.split("/");
  const given = (id) => $(id).value.trim() || null;
  return {
    payer,
    lob,
    code: given("code")?.toUpperCase() ?? null,
    procedure: given("procedure") ?? given("code") ?? "",
    date_of_service: $("day").value,
    patient_id: given("patient")?.replace(/^#/, "") ?? null,
    site_of_service: given("site"),
    state: given("state"),
  };
}

const HELP = {
  0: ["AuthPilot cannot be reached", "Check that `authpilot serve` is still running. After a start it needs about a minute."],
  401: ["An access key is needed", "Enter your key on the left and press Check again."],
  404: ["Patient not found", "Check the patient number."],
  422: ["Something is missing", "Name the procedure with its code, such as 72148."],
  429: ["The limit for today is reached", "Try again tomorrow, or ask your administrator."],
  503: ["The AI model does not answer", "Start the model server, wait until it is ready, and press Check again."],
};

function complain(status, detail) {
  const [title, help] = HELP[status] ?? ["Something went wrong", "Try again."];
  // FastAPI describes a wrong field as a list.
  const words = Array.isArray(detail) ? detail.map((item) => `${item.loc.at(-1)}: ${item.msg}`).join("; ") : detail;
  present(banner("problem", title, help), ...(words ? [el("p", words, "meta")] : []));
}

function wait(patient) {
  const started = Date.now();
  const clock = el("p", "", "meta");
  const node = el("div", "", "waiting");
  const words = patient ? "Reading the insurer's list, the chart and the policy" : "Looking it up";
  node.append(el("p", words), el("div", "", "bar"), clock);
  const tick = () => {
    const seconds = Math.round((Date.now() - started) / 1000);
    const usual = patient ? "Usually 10 to 30 seconds." : "Usually a few seconds.";
    clock.textContent = `${seconds} s. ${seconds > 40 ? "Longer than usual. The first check after a start is slow." : usual}`;
  };
  tick();
  present(node);
  $("status").textContent = `${words}.`;
  return setInterval(tick, 1000);
}

async function send(body) {
  key = $("key").value.trim() || key;
  const buttons = document.querySelectorAll("button");
  for (const each of buttons) each.disabled = true;
  const timer = wait(body.patient_id || (body.text && NEEDS.patient(body.text)));
  try {
    const headers = { "Content-Type": "application/json" };
    if (key) headers.Authorization = `Bearer ${key}`;
    const reply = await fetch("/v1/requests", { method: "POST", headers, body: JSON.stringify(body) });
    const found = await reply.json().catch(() => ({}));
    if (reply.status === 401) $("access").hidden = false;
    if (!reply.ok) return complain(reply.status, found.detail);
    if (key) sessionStorage.setItem("key", key);
    show(found);
  } catch {
    complain(0);
  } finally {
    clearInterval(timer);
    for (const each of buttons) each.disabled = false;
    $("status").textContent = answer.querySelector("h2")?.textContent ?? "";
  }
}

function ask(event) {
  event.preventDefault();
  const body = question();
  if (body.text || body.procedure) return send(body);
  $(mode() === "text" ? "text" : "procedure").focus();
}

// Only a help while typing. The server reads the request itself.
let insurers = [];
const PATIENT = /(?:#|\b(?:patient|pt)\b[^\d,.;]{0,12})\s*(\d+)/i;
const NEEDS = {
  code: (text) => text.replace(PATIENT, "").match(/\b(?:\d{4}[0-9A-Z]|[A-V]\d{4})\b/i)?.[0].toUpperCase(),
  payer: (text) => insurers.find(({ word }) => text.toLowerCase().replace(/[^a-z]/g, "").includes(word))?.name,
  patient: (text) => text.match(PATIENT)?.[1],
};

function showNeeds() {
  for (const node of document.querySelectorAll("[data-need]")) {
    const found = NEEDS[node.dataset.need]($("text").value);
    node.classList.toggle("found", Boolean(found));
    node.querySelector("b").replaceChildren(node.dataset.need === "patient" && found ? digits(found) : found ?? "");
  }
}

function showExamples() {
  $("examples").append(...EXAMPLES.map(([title, short, text]) => {
    const node = button("", () => {
      $("text").value = text;
      showNeeds();
      $("go").focus();
    }, "example");
    const patient = NEEDS.patient(text);
    node.append(el("strong", title), el("small", short));
    if (patient) node.append(digits(patient));
    return node;
  }));
}

async function start() {
  const now = new Date();
  $("day").value = new Date(now - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  showExamples();
  const plans = await (await fetch("/v1/payers")).json();
  $("plan").append(...plans.map((plan) => Object.assign(el("option", plan.name), { value: `${plan.payer}/${plan.lob}` })));
  insurers = plans.flatMap(({ payer, name }) => [payer, name.split(" ")[0].toLowerCase()].map((word) => ({ word, name })));
  showNeeds();
}

for (const choice of document.querySelectorAll("[name=mode]")) {
  choice.addEventListener("change", () => {
    for (const node of document.querySelectorAll("[data-mode]")) node.hidden = node.dataset.mode !== mode();
  });
}
$("text").addEventListener("input", showNeeds);
$("text").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("ask").requestSubmit();
});
$("ask").addEventListener("submit", ask);
start();

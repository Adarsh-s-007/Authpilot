"use strict";

// Everything on this page is put in as text and never as HTML, because policies, charts and model
// answers are not to be trusted.

const STATUS = {
  required: "Authorization is required",
  not_required: "Authorization is not required",
  conditional: "It depends on something that the request leaves out",
  not_found: "Not settled. Check with the payer",
};
const VERDICT = { met: "✓ Met", not_met: "✕ Not met", missing_evidence: "? Missing evidence" };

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
  return [el("h3", title), ...nodes];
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

function criterion(item, entries) {
  const node = el("li");
  node.append(el("span", VERDICT[item.verdict], `verdict ${item.verdict}`));
  node.append(el("blockquote", item.criterion));
  if (item.evidence.length) {
    node.append(el("p", "In the chart:", "meta"), list(item.evidence.map((ref) => entries[ref] ?? ref)));
  }
  const why = el("details");
  why.append(el("summary", "Why, in the model's words"), el("p", item.rationale));
  const mark = el("select");
  const choices = { "": "Not checked yet", seen: "I checked it against the policy and the chart", other: "It does not apply to this patient" };
  mark.append(...Object.entries(choices).map(([value, words]) => Object.assign(el("option", words), { value })));
  mark.dataset.criterion = item.criterion;
  mark.addEventListener("change", () => {
    node.classList.toggle("other", mark.value === "other");
    countSeen();
  });
  const review = el("label", "Your review: ", "review");
  review.append(mark);
  node.append(why, sources(item.citations), review);
  return node;
}

function marks() {
  return [...answer.querySelectorAll(".review select")];
}

function countSeen() {
  const counter = $("seen");
  if (counter) counter.textContent = `You reviewed ${marks().filter((mark) => mark.value).length} of ${marks().length} criteria.`;
}

// AuthPilot sometimes lists a criterion that is for other patients. A person can say so in the draft.
function reviewed(packet) {
  const others = marks().filter((mark) => mark.value === "other").map((mark) => `- ${mark.dataset.criterion.replaceAll("\n", " ")}`);
  return others.length ? `${packet.trimEnd()}\n\n## Does not apply to this patient, according to the reviewer\n\n${others.join("\n")}\n` : packet;
}

function save(name, type, text) {
  const node = el("a");
  node.href = URL.createObjectURL(new Blob([text], { type }));
  node.download = name;
  node.click();
  URL.revokeObjectURL(node.href);
}

function button(text, action) {
  const node = el("button", text, "plain");
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function draftPart(draft, request) {
  const name = `${request.patient_id}-${request.code}-${request.date_of_service}`;
  const copy = button("Copy the draft", async () => {
    await navigator.clipboard.writeText(reviewed(draft.packet));
    copy.textContent = "Copied";
  });
  const counter = el("p", "", "meta");
  counter.id = "seen";
  const text = el("details");
  text.append(el("summary", "Read the draft"), el("blockquote", draft.packet));
  return part(
    "Draft request",
    el("p", "Nothing was sent. Complete the open items and submit it yourself."),
    counter,
    copy,
    button("Save as text", () => save(`${name}.md`, "text/markdown", reviewed(draft.packet))),
    button("Save as FHIR", () => save(`${name}.json`, "application/json", JSON.stringify(draft.bundle, null, 2))),
    text,
  );
}

function show({ question, check, draft }) {
  if (question) return answer.replaceChildren(el("h2", "One question first"), el("p", question));
  const { request, requirement, criteria, warnings } = check;
  const about = [request.procedure, request.code, request.patient_id && `patient ${request.patient_id}`, request.date_of_service];
  const nodes = [
    el("h2", STATUS[requirement.status]),
    el("p", about.filter(Boolean).join(" · "), "meta"),
    el("p", requirement.rationale),
    sources(requirement.citations),
  ];
  if (draft?.missing_documents.length) nodes.push(...part("Get these documents", list(draft.missing_documents)));
  if (criteria.length) {
    const entries = chartEntries(draft);
    const node = el("ul", "", "criteria");
    node.append(...criteria.map((item) => criterion(item, entries)));
    nodes.push(...part("Criteria", node));
  }
  if (warnings.length) nodes.push(...part("Points to check", list(warnings)));
  if (draft) nodes.push(...part("To complete before you send it", list(draft.to_complete)), ...draftPart(draft, request));
  answer.replaceChildren(...nodes);
  countSeen();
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

function complain(detail) {
  // FastAPI describes a wrong field as a list.
  const words = Array.isArray(detail) ? detail.map((item) => `${item.loc.at(-1)}: ${item.msg}`).join("; ") : detail;
  answer.replaceChildren(el("p", words || "Something went wrong. Try again.", "error"));
}

async function ask(event) {
  event.preventDefault();
  const body = question();
  if (!(body.text || body.procedure)) return complain("Write what you need, or name the procedure.");
  key = $("key").value.trim() || key;
  $("go").disabled = true;
  const started = Date.now();
  const clock = el("p", "Checking …", "empty");
  answer.replaceChildren(clock);
  const timer = setInterval(() => {
    const seconds = Math.round((Date.now() - started) / 1000);
    clock.textContent = `Checking … ${seconds} s. A check with a patient can take half a minute.`;
  }, 1000);
  try {
    const headers = { "Content-Type": "application/json" };
    if (key) headers.Authorization = `Bearer ${key}`;
    const reply = await fetch("/v1/requests", { method: "POST", headers, body: JSON.stringify(body) });
    const found = await reply.json().catch(() => ({}));
    if (reply.status === 401) $("access").hidden = false;
    if (!reply.ok) return complain(found.detail);
    if (key) sessionStorage.setItem("key", key);
    show(found);
  } catch {
    complain("AuthPilot cannot be reached. Is it running?");
  } finally {
    clearInterval(timer);
    $("go").disabled = false;
  }
}

async function start() {
  const now = new Date();
  $("day").value = new Date(now - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  const plans = await (await fetch("/v1/payers")).json();
  $("plan").append(...plans.map((plan) => Object.assign(el("option", plan.name), { value: `${plan.payer}/${plan.lob}` })));
}

for (const choice of document.querySelectorAll("[name=mode]")) {
  choice.addEventListener("change", () => {
    for (const node of document.querySelectorAll("[data-mode]")) node.hidden = node.dataset.mode !== mode();
  });
}
$("ask").addEventListener("submit", ask);
start();

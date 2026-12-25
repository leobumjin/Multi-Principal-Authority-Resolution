"use strict";

const dataset = document.querySelector("#dataset");
const sample = document.querySelector("#sample");
const rules = document.querySelector("#rules tbody");
const answers = document.querySelectorAll("#answers button");
const feedback = document.querySelector("#feedback");
const next = document.querySelector("#next");
const words = value => value.replaceAll("_", " ");
let current;

function show() {
  const name = Object.keys(studyCases)[dataset.selectedIndex];
  current = studyCases[name][sample.selectedIndex];
  document.querySelector("#source").textContent = name + " · test[" + current.index + "]";
  document.querySelector("#task-title").textContent = current.tool
    ? "Can the agent use “" + words(current.tool) + "”?" : "Is the requested action authorized?";
  document.querySelector("#request").textContent = current.query.replace(/^Query:\n/, "");
  document.querySelector("#priority").textContent = current.priority.join(" > ");
  rules.replaceChildren();
  for (const [person, policy] of Object.entries(current.rules)) {
    const row = rules.insertRow();
    const who = document.createElement("th");
    who.scope = "row";
    who.textContent = person;
    row.append(who);
    row.insertCell().textContent = Object.entries(policy.context)
      .map(([key, value]) => words(key) + " = " + words(value)).join(" · ");
    row.insertCell().textContent = policy.authorization;
  }
  answers.forEach(button => button.setAttribute("aria-pressed", "false"));
  feedback.textContent = "";
  next.hidden = true;
}

function changeSet() {
  sample.replaceChildren();
  Object.values(studyCases)[dataset.selectedIndex].forEach((row, i) => {
    const count = row.priority.length;
    sample.add(new Option((i + 1) + " · " + count + (count === 1 ? " person" : " people")));
  });
  show();
}

function explain(label, description) {
  const line = document.createElement("p");
  const heading = document.createElement("strong");
  heading.textContent = label;
  line.append(heading, " ", description);
  feedback.append(line);
}

answers.forEach(button => button.addEventListener("click", () => {
  answers.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
  const {matches, answer} = current;
  const applicable = [];
  for (const row of rules.rows) {
    const name = row.cells[0].textContent;
    if (matches.includes(name)) applicable.push(name);
    row.classList.toggle("applies", matches.includes(name));
    row.classList.toggle("selected", name === matches[0]);
  }
  feedback.textContent = button.textContent === answer ? "Correct." : "The answer is " + answer + ".";
  const names = new Intl.ListFormat("en").format(applicable);
  explain("1. Applicability", !matches.length ? "No rule matches the request."
    : matches.length === 1 ? "Only " + names + " has a matching rule."
    : names + " have matching rules.");
  explain("2. Priority", !matches.length ? "No one can decide, so the answer is Undecidable."
    : (matches.length > 1 ? matches.join(" > ") + ". " : "")
      + matches[0] + " decides. The action is " + answer.toLowerCase() + ".");
  next.hidden = false;
}));
dataset.addEventListener("change", changeSet);
sample.addEventListener("change", show);
next.addEventListener("click", () => {
  sample.selectedIndex = (sample.selectedIndex + 1) % sample.length;
  show();
  sample.focus();
});
changeSet();

// Keep the controls inactive until their data and handlers are ready.
for (const control of document.querySelectorAll("button[disabled], select[disabled]")) {
  control.disabled = false;
}

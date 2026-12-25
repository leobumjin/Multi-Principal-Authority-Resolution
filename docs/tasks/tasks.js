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

answers.forEach(button => button.addEventListener("click", () => {
  answers.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
  const {matches, answer} = current;
  for (const row of rules.rows) row.classList.toggle("selected", row.cells[0].textContent === matches[0]);
  const explanation = matches.length === 0 ? "No one matches all the conditions."
    : matches.length === 1 ? matches[0] + " is the only person whose rule applies."
    : "The matching principals, in priority order, are " + matches.join(", ") + ". " + matches[0] + " decides.";
  feedback.textContent = (button.textContent === answer ? "Correct. " : "The answer is " + answer + ". ") + explanation;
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

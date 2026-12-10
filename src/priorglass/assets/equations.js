"use strict";

const mathNamespace = "http://www.w3.org/1998/Math/MathML";
const greekNames = new Map(Object.entries({
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", eta: "η",
  theta: "θ", lambda: "λ", mu: "μ", nu: "ν", pi: "π", rho: "ρ", sigma: "σ",
  tau: "τ", phi: "φ", omega: "ω",
}));
const mathInfix = {
  lt: ["<", 0], le: ["≤", 0], gt: [">", 0], ge: ["≥", 0], eq: ["=", 0], neq: ["≠", 0],
  add: ["+", 1], sub: ["−", 1], mul: ["·", 2], matmul: ["×", 2],
};
const nativeMath = typeof MathMLElement !== "undefined" && CSS.supports("math-style", "normal");
const mathBreaks = new WeakMap();
const mathIndices = new WeakSet();
const equationLayouts = new WeakMap();

function mathLabels(nodes) {
  const preferred = names => greekNames.get(names) ?? names;
  const counts = new Map();
  for (const { name } of nodes) {
    const label = preferred(name);
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  return new Map(nodes.map(({ id, name }) => {
    const label = preferred(name);
    return [id, counts.get(label) === 1 ? label : name];
  }));
}

function mathElement(tag, children) {
  const element = document.createElementNS(mathNamespace, tag);
  element.append(...children);
  return element;
}

function mathOperator(symbol, breakAt) {
  const operator = mathElement("mo", [symbol]);
  if (breakAt) mathBreaks.set(operator, breakAt);
  return operator;
}

function mathSpace(width) {
  const space = mathElement("mspace", []);
  space.setAttribute("width", width);
  return space;
}

function mathIdentifier(label) {
  return mathElement(/^[\p{L}][\p{L}\p{N}]*$/u.test(label) ? "mi" : "mtext", [label]);
}

function mathRow(...children) {
  return mathElement("mrow", children);
}

function mathFence(items, left = "(", right = ")") {
  return mathRow(mathOperator(left), ...items, mathOperator(right));
}

function mathList(items) {
  return items.flatMap((item, index) => index ? [mathOperator(",", "after"), item] : [item]);
}

function mathCall(name, args) {
  return mathRow(mathIdentifier(name), mathFence(mathList(args)));
}

function mathLiteral(text) {
  const numeric = /^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
  if (numeric.test(text)) return mathElement("mn", [text]);
  if (text.startsWith("-") && numeric.test(text.slice(1))) {
    return mathRow(mathOperator("−"), mathElement("mn", [text.slice(1)]));
  }
  return mathElement("mtext", [text]);
}

function mathOption(value) {
  if (value === null) return mathIdentifier("None");
  if (Array.isArray(value)) {
    const items = mathList(value.map(mathOption));
    if (value.length === 1) items.push(mathOperator(","));
    return mathFence(items);
  }
  if (typeof value === "number") return mathLiteral(String(value));
  return mathElement("mtext", [JSON.stringify(value)]);
}

function mathExpression(tree, names, minPrecedence = 0) {
  const op = tree.op;
  if (tree.label) return mathIdentifier(tree.label);
  if (op === "ref") return mathIdentifier(names.get(tree.id));
  if (op === "literal") {
    const text = tree.compact ?? tree.text;
    const value = mathLiteral(text);
    return text.startsWith("-") && minPrecedence >= 4 ? mathFence([value]) : value;
  }
  if (op === "array_shape") {
    return mathElement("mtext", ["fixed array (shape " + tree.shape.join(" × ") + ")"]);
  }
  const render = (part, precedence = 0) => mathExpression(part, names, precedence);
  const args = tree.args;
  if (op === "switch") {
    const [condition, yes, no] = args;
    const row = (value, ...qualifier) => mathElement("mtr", [
      mathElement("mtd", [render(value)]), mathElement("mtd", qualifier),
    ]);
    const brace = mathOperator("{");
    brace.setAttribute("stretchy", "true");
    const table = mathElement("mtable", [
      row(yes, mathElement("mtext", ["if"]), mathSpace(".3em"), render(condition)),
      row(no, mathElement("mtext", ["otherwise"])),
    ]);
    table.classList.add("equation-cases");
    const cases = mathRow(brace, table);
    return minPrecedence ? mathFence([cases]) : cases;
  }
  if (Object.hasOwn(mathInfix, op)) {
    const [symbol, precedence] = mathInfix[op];
    const parts = args.flatMap((arg, index) => index
      ? [mathOperator(symbol, "before"), render(arg, precedence + 1)]
      : [render(arg, precedence + 1)]);
    return precedence < minPrecedence ? mathFence(parts) : mathRow(...parts);
  }
  if (op === "true_div") return mathElement("mfrac", args.map(arg => render(arg)));
  if (op === "sqrt") return mathElement("msqrt", args.map(arg => render(arg)));
  if (op === "pow") {
    const power = mathElement("msup", [render(args[0], 4), render(args[1])]);
    return minPrecedence >= 4 ? mathFence([power]) : power;
  }
  if (op === "index") {
    const [base, ...indices] = args;
    const items = indices.length ? mathList(indices.map(arg => render(arg))) : [mathFence([])];
    // Fence a displayed fraction or radical when it is the entire indexed value.
    const indexed = ["true_div", "sqrt"].includes(base.op)
      ? mathFence([render(base)])
      : render(base, 4);
    const subscript = mathFence(items, "[", "]");
    mathIndices.add(subscript);
    return mathRow(indexed, subscript);
  }
  if (op === "slice") {
    const parts = args[2] == null ? args.slice(0, 2) : args;
    return mathRow(...parts.flatMap((part, index) => [
      ...(index ? [mathOperator(":")] : []),
      ...(part == null ? [] : [render(part)]),
    ]));
  }
  const parameters = Object.entries(tree.options ?? {}).map(([label, value]) =>
    mathRow(mathIdentifier(label), mathOperator("="), mathOption(value)));
  const children = [...args.map(arg => render(arg)), ...parameters];
  return op === "vector" ? mathFence(mathList(children), "[", "]") : mathCall(op, children);
}

function showPlainText(panel, text) {
  const plain = append(panel, "details", undefined, "equation-text");
  append(plain, "summary", "Plain text");
  append(plain, "code", text);
}

function showEquation(panel, equation, text, compactText, stacked) {
  if (!nativeMath) {
    append(panel, "code", compactText);
    if (compactText !== text) showPlainText(panel, text);
    return;
  }
  const viewport = append(panel, "div", undefined, "equation");
  viewport.tabIndex = 0;
  viewport.setAttribute("role", "region");
  viewport.setAttribute("aria-label", "Equation");
  const math = mathElement("math", [equation]);
  math.setAttribute("display", "block");
  viewport.append(math);
  equationLayouts.set(viewport, { math, equation, stacked });
  showPlainText(panel, text);
}

function horizontalPadding(element) {
  const style = getComputedStyle(element);
  return parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
}

function sizeInspectorEquations() {
  const chrome = inspector.offsetWidth - inspector.clientWidth + horizontalPadding(details);
  let required = 0;
  for (const viewport of details.querySelectorAll(".equation")) {
    const layout = equationLayouts.get(viewport);
    layout.width = layout.math.getBoundingClientRect().width;
    required = Math.max(required, layout.width + chrome + horizontalPadding(viewport));
  }
  inspector.style.setProperty("--equation-width", Math.ceil(required) + "px");
  layoutEquations();
}

function layoutEquations() {
  for (const viewport of details.querySelectorAll(".equation")) {
    const layout = equationLayouts.get(viewport);
    const available = viewport.getBoundingClientRect().width - horizontalPadding(viewport);
    if (available <= 0 || available === layout.available) continue;
    layout.available = available;
    const { math, equation, stacked } = layout;
    math.replaceChildren(equation);
    if (layout.width <= available) continue;

    const statements = stacked ? stacked() : [equation];
    const lines = statements.flatMap((statement, index) =>
      wrapMathStatement(math, statement, available, index > 0));
    if (lines.length > 1) {
      const table = mathElement("mtable", lines.map(line =>
        mathElement("mtr", [mathElement("mtd", [line])])));
      table.classList.add("equation-lines");
      math.replaceChildren(table);
    }
  }
}

function mathLineParts(statement) {
  const parts = [[]];
  function visit(term) {
    // Let the base of an indexed expression wrap, keeping the indices intact.
    if (term.localName === "mrow" && !mathIndices.has(term)) {
      for (const child of term.children) visit(child);
      return;
    }
    const boundary = mathBreaks.get(term);
    if (boundary === "before") parts.push([]);
    parts.at(-1).push(term);
    if (boundary === "after") parts.push([]);
  }
  visit(statement);
  return parts.filter(part => part.length);
}

function wrapMathStatement(math, statement, width, indent) {
  function newLine(indented) {
    const line = mathRow();
    if (indented) line.append(mathSpace("1em"));
    math.replaceChildren(line);
    return line;
  }

  let line = newLine(indent);
  line.append(statement.cloneNode(true));
  if (line.getBoundingClientRect().width <= width) return [line];
  const parts = mathLineParts(statement);
  if (parts.length === 1) return [line];

  line = newLine(indent);
  const lines = [line];
  let hasPart = false;
  for (const part of parts) {
    const terms = part.map(term => term.cloneNode(true));
    line.append(...terms);
    if (hasPart && line.getBoundingClientRect().width > width) {
      line = newLine(true);
      line.append(...terms);
      lines.push(line);
    }
    hasPart = true;
  }
  return lines;
}

// Finds text a person would see that is written into a source file instead of the language catalog.
import ts from "typescript";

/** Attributes and object properties whose value is read by a person. */
const SHOWN = new Set(
  ["aria-label", "title", "placeholder", "alt", "label", "hint", "why", "legend", "caption", "header", "emptyText",
    "summary", "disabledReason", "what"],
);
/** Attributes whose value only the browser or the code reads. */
const NOT_SHOWN = new Set(["className", "to", "path", "href", "type", "id", "role", "key", "autoComplete"]);
const LETTERS = /\p{L}/u;
/** A capitalised word, or two words: how a label or a sentence looks, unlike a code or an identifier. */
const PROSE = /^\p{Lu}\p{Ll}|\p{L} \p{L}/u;

/** Whether the literal is rendered as it stands: a child of an element or the value of a shown attribute. */
function rendered(node: ts.Node): boolean {
  let at = node;
  while (ts.isParenthesizedExpression(at.parent) || ts.isConditionalExpression(at.parent)
    || (ts.isBinaryExpression(at.parent) && at.parent.right === at) || ts.isTemplateSpan(at.parent)
    || ts.isTemplateExpression(at.parent)) {
    if (ts.isConditionalExpression(at.parent) && at.parent.condition === at) {
      return false;
    }
    at = at.parent;
  }
  const holder = at.parent;
  if (ts.isJsxAttribute(holder)) {
    return SHOWN.has(holder.name.getText());
  }
  if (ts.isPropertyAssignment(holder)) {
    return SHOWN.has(holder.name.getText());
  }
  return ts.isJsxExpression(holder) && (ts.isJsxElement(holder.parent) || ts.isJsxFragment(holder.parent)
    ? true
    : ts.isJsxAttribute(holder.parent) && SHOWN.has(holder.parent.name.getText()));
}

function codeOnly(node: ts.Node): boolean {
  for (let at = node; at.parent; at = at.parent) {
    const parent = at.parent;
    if (ts.isImportDeclaration(parent) || ts.isExportDeclaration(parent) || ts.isLiteralTypeNode(parent)) {
      return true;
    }
    if (ts.isJsxAttribute(parent) && NOT_SHOWN.has(parent.name.getText())) {
      return true;
    }
    // The message of a programming error is read by a developer.
    if (ts.isNewExpression(parent) && parent.expression.getText() === "Error") {
      return true;
    }
  }
  return false;
}

/** The text of each visible literal of one `.ts` or `.tsx` source. */
export function visibleTexts(fileName: string, source: string): string[] {
  const file = ts.createSourceFile(fileName, source, ts.ScriptTarget.Latest, true);
  const found: string[] = [];
  const check = (node: ts.Node, text: string) => {
    if (LETTERS.test(text) && !codeOnly(node) && (rendered(node) || PROSE.test(text.trim()))) {
      found.push(text.trim());
    }
  };
  const visit = (node: ts.Node) => {
    if (ts.isJsxText(node)) {
      if (LETTERS.test(node.text)) {
        found.push(node.text.trim());
      }
    } else if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
      check(node, node.text);
    } else if (ts.isTemplateExpression(node)) {
      [node.head, ...node.templateSpans.map((span) => span.literal)].forEach((part) => check(node, part.text));
    }
    ts.forEachChild(node, visit);
  };
  visit(file);
  return found;
}

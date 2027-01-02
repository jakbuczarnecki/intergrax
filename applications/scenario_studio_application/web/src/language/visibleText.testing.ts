// Finds text a person would see that is written into a source file instead of the language catalog.
import ts from "typescript";
import { sharedTexts } from "./catalog/shared";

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

const CLIENT_MESSAGES: Readonly<Record<string, string>> = sharedTexts.en.client;

/**
 * The layers below the catalog write the English message of a `client.*` error themselves; the screen says it from the
 * catalog by its code. Allowed only while both say the same.
 */
function isCatalogMessage(error: ts.NewExpression, argument: ts.Node): boolean {
  const [code, message] = error.arguments ?? [];
  return message === argument && code !== undefined && ts.isStringLiteral(code) && ts.isStringLiteral(message)
    && CLIENT_MESSAGES[code.text] === message.text;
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
    // What stands in `<code>` is a code, shown as it is stored.
    if (ts.isJsxElement(parent) && parent.openingElement.tagName.getText() === "code") {
      return true;
    }
    // The name of an error class.
    if (ts.isBinaryExpression(parent) && parent.left.getText() === "this.name") {
      return true;
    }
    if (ts.isNewExpression(parent) && parent.expression.getText() === "SfxError" && isCatalogMessage(parent, at)) {
      return true;
    }
    // The headers of a request are read by the server.
    if (ts.isPropertyAssignment(parent) && parent.name.getText() === "headers") {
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

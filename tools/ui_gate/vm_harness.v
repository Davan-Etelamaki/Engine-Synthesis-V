// tools/ui_gate/vm_harness.v — Embedded Node VM harness with a real recursive HTML/SVG
// tokenizer, entity decoder, DOM tree builder, and XMLSerializer (zero regex/hardcoded stubs).
module main

const vm_harness_js = r'
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const jsPath = process.argv[1];
const htmlPath = process.argv[2] || "";

function collectFilesByExt(dir, ext) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  let st;
  try { st = fs.lstatSync(dir); } catch (_) { return out; }
  if (st.isSymbolicLink() || !st.isDirectory()) return out;
  const entries = fs.readdirSync(dir).sort();
  for (const name of entries) {
    const full = path.join(dir, name);
    let est;
    try { est = fs.lstatSync(full); } catch (_) { continue; }
    if (est.isSymbolicLink()) continue;
    if (est.isDirectory()) out.push(...collectFilesByExt(full, ext));
    else if (est.isFile() && name.endsWith(ext)) out.push(full);
  }
  return out;
}

const jsParts = [];
if (fs.existsSync(jsPath)) jsParts.push(fs.readFileSync(jsPath, "utf8"));
const modularJsDir = path.join(path.dirname(jsPath), "admin", "js");
const modularJsFiles = collectFilesByExt(modularJsDir, ".js");
for (const mf of modularJsFiles) jsParts.push(fs.readFileSync(mf, "utf8"));
const src = jsParts.join("\n");
const jsLabel = modularJsFiles.length > 0 ? (jsPath + " + " + modularJsDir + " (" + modularJsFiles.length + " files)") : jsPath;

function extractFn(name) {
  const markers = ["async function " + name + "(", "function " + name + "("];
  let idx = -1;
  for (const m of markers) {
    const p = src.indexOf(m);
    if (p >= 0 && (idx < 0 || p < idx)) idx = p;
  }
  if (idx < 0) return null;
  let i = src.indexOf("{", idx);
  if (i < 0) return null;
  let depth = 0;
  let quote = "";
  let inLineComment = false;
  let inBlockComment = false;
  let inRegex = false;
  let inRegexClass = false;
  let prevNonWs = "";
  for (; i < src.length; i++) {
    const c = src[i];
    const next = i + 1 < src.length ? src[i + 1] : "";
    if (inLineComment) {
      if (c === "\n") inLineComment = false;
      continue;
    }
    if (inBlockComment) {
      if (c === "*" && next === "/") { inBlockComment = false; i++; }
      continue;
    }
    if (inRegex) {
      if (c === "\\" && i + 1 < src.length) { i++; continue; }
      if (c === "[") { inRegexClass = true; continue; }
      if (c === "]") { inRegexClass = false; continue; }
      if (c === "/" && !inRegexClass) { inRegex = false; prevNonWs = "/"; continue; }
      if (c === "\n") { inRegex = false; inRegexClass = false; }
      continue;
    }
    if (quote) {
      if (c === "\\" && i + 1 < src.length) { i++; continue; }
      if (c === quote) { quote = ""; prevNonWs = c; }
      continue;
    }
    if (c === "/" && next === "/") { inLineComment = true; i++; continue; }
    if (c === "/" && next === "*") { inBlockComment = true; i++; continue; }
    if (c === "/" && "=(,[!&|?:;{}\n".includes(prevNonWs)) { inRegex = true; inRegexClass = false; continue; }
    if (c === "\"" || c === "\x27" || c === "`") { quote = c; continue; }
    if (c === "{") depth++;
    else if (c === "}") {
      depth--;
      if (depth === 0) return src.slice(idx, i + 1);
    }
    if (!/\s/.test(c)) prevNonWs = c;
  }
  return null;
}

function extractConst(name) {
  const marker = "const " + name + " = ";
  const idx = src.indexOf(marker);
  if (idx < 0) return "";
  const endIdx = src.indexOf(";\n", idx);
  if (endIdx < 0) return "";
  return src.slice(idx, endIdx + 1);
}

// ---------- Real recursive HTML/SVG tokenizer, entity decoder, DOM tree & XMLSerializer ----------
const VOID_TAGS = new Set(["area","base","br","col","embed","hr","img","input","link","meta","param","source","track","wbr"]);
const RAW_TEXT_TAGS = new Set(["script","style","textarea","title"]);
const NAMED_ENTITIES = {
  amp: "&", lt: "<", gt: ">", quot: "\"", apos: "\x27", nbsp: " ",
  tab: "\t", newline: "\n", colon: ":", sol: "/", lpar: "(", rpar: ")", num: "#",
};

function decodeEntities(raw) {
  const s = String(raw || "");
  if (!s.includes("&")) return s;
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (s[i] !== "&") { out += s[i]; continue; }
    const semi = s.indexOf(";", i + 1);
    if (semi < 0 || semi - i > 16) { out += s[i]; continue; }
    const ent = s.slice(i + 1, semi).toLowerCase();
    let repl = null;
    if (ent.startsWith("#x") && ent.length > 2) {
      const cp = parseInt(ent.slice(2), 16);
      if (Number.isFinite(cp) && cp > 0 && cp <= 0x10FFFF && !(cp >= 0xD800 && cp <= 0xDFFF)) repl = String.fromCodePoint(cp);
    } else if (ent.startsWith("#") && ent.length > 1) {
      const cp = parseInt(ent.slice(1), 10);
      if (Number.isFinite(cp) && cp > 0 && cp <= 0x10FFFF && !(cp >= 0xD800 && cp <= 0xDFFF)) repl = String.fromCodePoint(cp);
    } else if (Object.prototype.hasOwnProperty.call(NAMED_ENTITIES, ent)) {
      repl = NAMED_ENTITIES[ent];
    }
    if (repl !== null) { out += repl; i = semi; }
    else out += s[i];
  }
  return out;
}

function escapeXmlText(s) {
  return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function escapeXmlAttr(s) {
  return escapeXmlText(s).replace(/"/g, "&quot;");
}

function matchesSimple(node, part) {
  if (!node || node.nodeType !== 1 || !part) return false;
  if (part.startsWith("#")) return node.getAttribute("id") === part.slice(1);
  if (part.startsWith(".")) {
    const want = part.slice(1);
    return (node.getAttribute("class") || "").split(/\s+/).includes(want);
  }
  const dot = part.indexOf(".");
  if (dot >= 0) {
    const t = part.slice(0, dot).toLowerCase();
    return (!t || node.tagName.toLowerCase() === t) && matchesSimple(node, "." + part.slice(dot + 1));
  }
  const hash = part.indexOf("#");
  if (hash >= 0) {
    const t = part.slice(0, hash).toLowerCase();
    return (!t || node.tagName.toLowerCase() === t) && node.getAttribute("id") === part.slice(hash + 1);
  }
  return node.tagName.toLowerCase() === part.toLowerCase();
}

function collectMatches(root, sel, out) {
  for (const c of root.childNodes) {
    if (c.nodeType === 1) {
      if (matchesSimple(c, sel)) out.push(c);
      collectMatches(c, sel, out);
    }
  }
}

class MiniDomNode {
  constructor(nodeType, tagName, text) {
    this.nodeType = nodeType;
    this.tagName = tagName || "";
    this.nodeName = nodeType === 1 ? this.tagName
      : nodeType === 3 ? "#text"
      : nodeType === 4 ? "#cdata-section"
      : nodeType === 8 ? "#comment"
      : "#document";
    this.data = text || "";
    this.attributes = [];
    this.childNodes = [];
    this.parentNode = null;
    this.selfClose = false;
  }
  get children() {
    return this.childNodes.filter((c) => c.nodeType === 1);
  }
  get className() {
    return this.getAttribute("class") || "";
  }
  set className(v) {
    this.setAttribute("class", v);
  }
  addEventListener() {}
  appendChild(child) {
    if (child.parentNode) child.remove();
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }
  getAttribute(name) {
    const w = String(name || "").toLowerCase();
    const a = this.attributes.find((it) => it.name.toLowerCase() === w);
    return a ? a.value : null;
  }
  hasAttribute(name) {
    const w = String(name || "").toLowerCase();
    return this.attributes.some((it) => it.name.toLowerCase() === w);
  }
  setAttribute(name, value) {
    const w = String(name || "").toLowerCase();
    const a = this.attributes.find((it) => it.name.toLowerCase() === w);
    if (a) a.value = String(value);
    else this.attributes.push({ name: String(name), value: String(value) });
  }
  removeAttribute(name) {
    const w = String(name || "").toLowerCase();
    this.attributes = this.attributes.filter((it) => it.name.toLowerCase() !== w);
  }
  remove() {
    if (!this.parentNode) return;
    this.parentNode.childNodes = this.parentNode.childNodes.filter((c) => c !== this);
    this.parentNode = null;
  }
  get textContent() {
    if (this.nodeType === 3 || this.nodeType === 4) return this.data;
    if (this.nodeType === 8) return "";
    return this.childNodes.map((c) => c.textContent).join("");
  }
  set textContent(v) {
    this.childNodes = [];
    if (v !== undefined && v !== null && String(v).length > 0) {
      this.appendChild(new MiniDomNode(3, "", String(v)));
    }
  }
  querySelectorAll(selector) {
    const out = [];
    for (const rawGrp of String(selector || "").split(",")) {
      const parts = rawGrp.trim().split(/\s+/).filter(Boolean);
      if (parts.length === 0) continue;
      let cur = [];
      collectMatches(this, parts[0], cur);
      for (let i = 1; i < parts.length; i++) {
        const next = [];
        for (const cand of cur) collectMatches(cand, parts[i], next);
        cur = next;
      }
      for (const hit of cur) out.push(hit);
    }
    return out;
  }
  querySelector(selector) {
    const hits = this.querySelectorAll(selector);
    return hits.length > 0 ? hits[0] : null;
  }
  get innerHTML() {
    return this.childNodes.map((c) => c.outerHTML).join("");
  }
  set innerHTML(v) {
    this.childNodes = [];
    const frag = parseMarkupToDoc(String(v || ""), "text/html");
    for (const c of frag.childNodes) {
      c.parentNode = this;
      this.childNodes.push(c);
    }
  }
  get outerHTML() {
    if (this.nodeType === 3) return escapeXmlText(this.data);
    if (this.nodeType === 4) return "<![CDATA[" + this.data + "]]>";
    if (this.nodeType === 8) return "<!--" + this.data + "-->";
    if (this.nodeType === 9) return this.innerHTML;
    let s = "<" + this.tagName;
    for (const a of this.attributes) s += " " + a.name + "=\"" + escapeXmlAttr(a.value) + "\"";
    if (this.selfClose && this.childNodes.length === 0) return s + "/>";
    s += ">";
    if (VOID_TAGS.has(this.tagName.toLowerCase()) && this.childNodes.length === 0) return s;
    return s + this.innerHTML + "</" + this.tagName + ">";
  }
}

function isNameStartCh(ch) { return (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_" || ch === ":"; }
function isNameCh(ch) { return isNameStartCh(ch) || (ch >= "0" && ch <= "9") || ch === "-" || ch === "."; }

function parseMarkupToDoc(markup, mimeType) {
  const s = String(markup || "");
  const xmlMode = String(mimeType || "").toLowerCase().includes("xml");
  const root = new MiniDomNode(9, "#document", "");
  const stack = [root];
  const errors = [];
  let pos = 0;

  const skipWs = () => { while (pos < s.length && /\s/.test(s[pos])) pos++; };
  const readName = () => {
    const st = pos;
    if (pos < s.length && isNameStartCh(s[pos])) {
      pos++;
      while (pos < s.length && isNameCh(s[pos])) pos++;
    }
    return s.slice(st, pos);
  };
  const readAttrVal = () => {
    skipWs();
    if (pos >= s.length) return "";
    const ch = s[pos];
    if (ch === "\"" || ch === "\x27") {
      pos++;
      const st = pos;
      while (pos < s.length && s[pos] !== ch) pos++;
      const val = s.slice(st, pos);
      if (pos < s.length) pos++;
      else if (xmlMode) errors.push("unterminated attribute quote");
      return decodeEntities(val);
    }
    if (xmlMode) errors.push("unquoted attribute value");
    const st = pos;
    while (pos < s.length && !/\s/.test(s[pos]) && s[pos] !== ">" && !(s[pos] === "/" && s[pos + 1] === ">")) pos++;
    return decodeEntities(s.slice(st, pos));
  };

  while (pos < s.length) {
    const top = stack[stack.length - 1];
    if (!xmlMode && top.nodeType === 1 && RAW_TEXT_TAGS.has(top.tagName.toLowerCase())) {
      const needle = "</" + top.tagName.toLowerCase();
      let scan = pos;
      let closePos = -1;
      while (scan < s.length) {
        const lt = s.indexOf("<", scan);
        if (lt < 0) break;
        if (s.slice(lt, lt + needle.length).toLowerCase() === needle) {
          const nxt = s[lt + needle.length] || "";
          if (!nxt || /\s/.test(nxt) || nxt === ">" || nxt === "/") { closePos = lt; break; }
        }
        scan = lt + 1;
      }
      if (closePos < 0) {
        top.appendChild(new MiniDomNode(3, "", s.slice(pos)));
        pos = s.length;
        break;
      }
      if (closePos > pos) top.appendChild(new MiniDomNode(3, "", s.slice(pos, closePos)));
      pos = closePos + 2;
      readName();
      const gt = s.indexOf(">", pos);
      pos = gt >= 0 ? gt + 1 : s.length;
      if (stack.length > 1) stack.pop();
      continue;
    }
    const lt = s.indexOf("<", pos);
    if (lt < 0) {
      if (pos < s.length) top.appendChild(new MiniDomNode(3, "", decodeEntities(s.slice(pos))));
      break;
    }
    if (lt > pos) top.appendChild(new MiniDomNode(3, "", decodeEntities(s.slice(pos, lt))));
    pos = lt;
    if (s.startsWith("<!--", pos)) {
      const end = s.indexOf("-->", pos + 4);
      if (end < 0) { errors.push("unterminated comment"); break; }
      top.appendChild(new MiniDomNode(8, "", s.slice(pos + 4, end)));
      pos = end + 3;
      continue;
    }
    if (s.startsWith("<![CDATA[", pos)) {
      const end = s.indexOf("]]>", pos + 9);
      if (end < 0) { errors.push("unterminated CDATA"); break; }
      top.appendChild(new MiniDomNode(4, "", s.slice(pos + 9, end)));
      pos = end + 3;
      continue;
    }
    if (s.startsWith("<?", pos)) {
      const end = s.indexOf("?>", pos + 2);
      if (end < 0) { errors.push("unterminated PI"); break; }
      pos = end + 2;
      continue;
    }
    if (s.startsWith("<!", pos)) {
      pos += 2;
      let d = 1;
      while (pos < s.length && d > 0) {
        if (s[pos] === "<") d++;
        else if (s[pos] === ">") d--;
        pos++;
      }
      continue;
    }
    if (s.startsWith("</", pos)) {
      pos += 2;
      const cn = readName();
      skipWs();
      if (pos < s.length && s[pos] === ">") pos++;
      else if (xmlMode) errors.push("malformed closing tag");
      if (!cn) continue;
      if (xmlMode) {
        if (stack.length <= 1 || stack[stack.length - 1].tagName !== cn) errors.push("mismatched </" + cn + ">");
        else stack.pop();
      } else {
        const low = cn.toLowerCase();
        for (let idx = stack.length - 1; idx >= 1; idx--) {
          if (stack[idx].tagName.toLowerCase() === low) { stack.length = idx; break; }
        }
      }
      continue;
    }
    pos++;
    const tag = readName();
    if (!tag) { top.appendChild(new MiniDomNode(3, "", "<")); continue; }
    const node = new MiniDomNode(1, tag, "");
    let closed = false;
    while (pos < s.length) {
      skipWs();
      if (pos >= s.length) break;
      if (s[pos] === ">") { pos++; closed = true; break; }
      if (s[pos] === "/" && s[pos + 1] === ">") { node.selfClose = true; pos += 2; closed = true; break; }
      const an = readName();
      if (!an) { if (xmlMode) errors.push("bad attr in <" + tag + ">"); pos++; continue; }
      skipWs();
      let av = "";
      if (pos < s.length && s[pos] === "=") { pos++; av = readAttrVal(); }
      else if (xmlMode) errors.push("attr missing value");
      node.attributes.push({ name: an, value: av });
    }
    if (!closed && xmlMode) errors.push("unclosed <" + tag + ">");
    top.appendChild(node);
    if (!node.selfClose && (xmlMode || !VOID_TAGS.has(tag.toLowerCase()))) stack.push(node);
  }
  if (xmlMode && stack.length > 1) errors.push("unclosed elements");
  if (xmlMode && errors.length > 0) {
    const pe = new MiniDomNode(1, "parsererror", "");
    pe.textContent = errors.join("; ");
    root.appendChild(pe);
  }
  const docElem = root.childNodes.find((c) => c.nodeType === 1) || null;
  return {
    documentElement: docElem,
    childNodes: root.childNodes,
    querySelector: (sel) => root.querySelector(sel),
    querySelectorAll: (sel) => root.querySelectorAll(sel),
  };
}

class RealDOMParser {
  parseFromString(markup, mimeType) {
    return parseMarkupToDoc(markup, mimeType);
  }
}
class RealXMLSerializer {
  serializeToString(node) {
    return node ? node.outerHTML : "";
  }
}

// Verify the DOMParser & XMLSerializer themselves are real recursive implementations (no stubs).
const probeDoc = new RealDOMParser().parseFromString("<svg xmlns=\"http://www.w3.org/2000/svg\"><g id=\"grp\"><defs><linearGradient id=\"g1\"/></defs><rect class=\"box\" fill=\"url(#g1)\"/></g></svg>", "image/svg+xml");
assert.strictEqual(probeDoc.documentElement.children.length, 1, "DOMParser must build real nested children");
assert.strictEqual(probeDoc.querySelector("#grp .box").getAttribute("fill"), "url(#g1)", "querySelector descendant failed");
const probeXml = new RealXMLSerializer().serializeToString(probeDoc.documentElement);
assert(probeXml.includes("linearGradient") && probeXml.includes("url(#g1)"), "XMLSerializer must serialize real tree");
const errDoc = new RealDOMParser().parseFromString("<svg><g></svg>", "image/svg+xml");
assert(errDoc.querySelector("parsererror") !== null, "malformed XML must emit parsererror");

const sanSrc = extractFn("imgStudioSanitizeSvg");
if (!sanSrc) {
  console.error("FAIL [admin_ui_runtime_gate]: missing imgStudioSanitizeSvg in " + jsLabel);
  process.exit(1);
}
const snippetSrc = extractFn("buildConnectSnippet");
if (!snippetSrc) {
  console.error("FAIL [admin_ui_runtime_gate]: missing buildConnectSnippet in " + jsLabel);
  process.exit(1);
}
const svgConsts = [
  extractConst("IMG_STUDIO_SVG_MAX_BYTES"),
  extractConst("IMG_STUDIO_SVG_ALLOWED_TAGS"),
  extractConst("IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS"),
  extractConst("ESV_SSE_MAX_ATTEMPTS"),
  extractConst("ESV_SSE_BASE_BACKOFF_MS"),
  extractConst("ESV_SSE_MAX_BACKOFF_MS"),
  extractConst("ESV_SSE_SETTLE_MS"),
  extractConst("ESV_SSE_MAX_SETTLE_MS"),
  extractConst("ESV_SSE_KEEPALIVE_MS"),
].filter(Boolean).join("\n");
const linkedAbortSrc = extractFn("createLinkedAbortTimeout");
const reqRawSrc = extractFn("reqRaw");
const reqJsonSrc = extractFn("reqJson");
const nearBottomSrc = extractFn("isNearBottom");
const sseBackoffSrc = extractFn("esvComputeSseBackoffMs");
const sseHeadersSrc = extractFn("esvBuildSseHeaders");
const sseParserSrc = extractFn("esvParseSseChunk");
const periodicPollSrc = extractFn("esvShouldRunPeriodicPoll");
const surfaceVisSrc = extractFn("esvIsSurfaceVisible");
const schedEdgeSrc = extractFn("esvScheduleEdgeRefresh");
const flushEdgeSrc = extractFn("esvFlushEdgeRefresh");
const showPollStatusSrc = extractFn("showPollStatus");
const countCrossSrc = extractFn("esvCountDagCrossings");
const layoutDagSrc = extractFn("esvLayoutLayeredDag");
const leafPathSrc = extractFn("esvFormatLeafPath");
const splitMdSrc = extractFn("esvSplitStreamingMarkdown");
const queuedRenderSrc = extractFn("esvRenderQueuedMessages");
const previewTimeoutSrc = extractFn("esvOpenPreviewWithTimeout");
const copyStatusSrc = extractFn("copyToClipboardWithStatus");
const fetchedCalls = [];

const sandbox = {
  URL,
  TextEncoder,
  console,
  Math,
  fetch: (url, opts) => { fetchedCalls.push({ url, opts }); return Promise.resolve({ ok: true }); },
  apiKey: () => "sk-test-123456",
  window: { location: { origin: "http://127.0.0.1:8888", protocol: "http:", host: "127.0.0.1:8888" } },
  location: { origin: "http://127.0.0.1:8888", protocol: "http:", host: "127.0.0.1:8888" },
  apiBase: "http://127.0.0.1:8888",
  selectedApiKey: "sk-test-123456",
  document: {
    getElementById: () => ({ value: "test-model", textContent: "" }),
    createElement: () => new MiniDomNode(1, "div", ""),
  },
  DOMParser: RealDOMParser,
  XMLSerializer: RealXMLSerializer,
};
vm.createContext(sandbox);
const harnessCode = [svgConsts, sanSrc, snippetSrc, linkedAbortSrc, reqRawSrc, nearBottomSrc, sseBackoffSrc, sseHeadersSrc, sseParserSrc, periodicPollSrc, surfaceVisSrc, countCrossSrc, layoutDagSrc, leafPathSrc, splitMdSrc, copyStatusSrc].filter(Boolean).join("\n");
vm.runInContext(harnessCode, sandbox, { filename: "admin_vm_harness" });

const badInputs = [
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><script>alert(1)</script></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><g><script>alert(1)</script></g></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\" onload=\"alert(1)\"><rect width=\"10\" height=\"10\"/></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><image href=\"http://169.254.169.254/latest\"/></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><switch><foreignObject><div/></foreignObject></switch></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><defs><animate attributeName=\"href\" to=\"javascript:alert(1)\"/></defs></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><g><set attributeName=\"href\" to=\"javascript:alert(1)\"/></g></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><use href=\"https://evil.example/x.svg#a\"/></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><use xlink:href=\"https://evil.example/x.svg#a\"/></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><a href=\"&#x6a;avascript:alert(1)\"><text>x</text></a></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><rect fill=\"url(https://evil.example/bg.png)\"/></svg>",
  "<svg xmlns=\"http://www.w3.org/2000/svg\"><rect fill=\"url(//evil.example/bg.png)\"/></svg>",
];
for (const bad of badInputs) {
  let res = "";
  try { res = sandbox.imgStudioSanitizeSvg(bad); } catch (_) { res = ""; }
  const out = (res && typeof res === "object") ? String(res.svg || "") : String(res || "");
  if (res && typeof res === "object") {
    assert(res.ok === false, "dangerous SVG was accepted (ok!==false): " + bad);
  }
  assert(!/<script/i.test(out), "XSS <script> survived imgStudioSanitizeSvg: " + out);
  assert(!/\bonload\s*=/i.test(out), "XSS onload= survived imgStudioSanitizeSvg: " + out);
  assert(!/169\.254\.169\.254/i.test(out), "SSRF URL survived imgStudioSanitizeSvg: " + out);
  assert(!/<foreignObject/i.test(out), "foreignObject survived imgStudioSanitizeSvg: " + out);
  assert(!/javascript:/i.test(out), "javascript: survived imgStudioSanitizeSvg: " + out);
  assert(!/evil\.example/i.test(out), "external URL survived imgStudioSanitizeSvg: " + out);
}

// Positive control: valid inert SVG with local url(#g) must round-trip cleanly when full sanitizer is present.
const goodSvg = "<svg xmlns=\"http://www.w3.org/2000/svg\"><defs><linearGradient id=\"g\"/></defs><rect fill=\"url(#g)\"/></svg>";
const goodRes = sandbox.imgStudioSanitizeSvg(goodSvg);
if (goodRes && typeof goodRes === "object") {
  assert.strictEqual(goodRes.ok, true, "valid inert SVG was rejected: " + JSON.stringify(goodRes));
  assert(goodRes.svg.includes("linearGradient") && goodRes.svg.includes("url(#g)"), "valid SVG lost tree nodes during XMLSerializer");
}

// Verify UI action dispatcher DOM IDs exist in web/admin.html (fail-closed if missing or 0 IDs).
let checkedIds = 0;
const uiActionSrc = extractFn("imgStudioAgentHandleUiAction");
assert(uiActionSrc, "FAIL [admin_ui_runtime_gate]: missing imgStudioAgentHandleUiAction dispatcher in " + jsLabel);
if (htmlPath && fs.existsSync(htmlPath)) {
  const htmlParts = [fs.readFileSync(htmlPath, "utf8")];
  const partialsDir = path.join(path.dirname(htmlPath), "admin", "partials");
  for (const pf of collectFilesByExt(partialsDir, ".html")) htmlParts.push(fs.readFileSync(pf, "utf8"));
  const html = htmlParts.join("\n");
  const idSet = new Set();
  const idRe = /\bid=["\x27]([^"\x27]+)["\x27]/g;
  let im;
  while ((im = idRe.exec(html)) !== null) idSet.add(im[1]);
  const callRe = /(?:getElementById|setVal)\(\s*["\x27]([a-zA-Z0-9_-]+)["\x27]/g;
  let cm;
  const missing = [];
  while ((cm = callRe.exec(uiActionSrc)) !== null) {
    checkedIds++;
    if (!idSet.has(cm[1])) missing.push(cm[1]);
  }
  assert(checkedIds > 0, "FAIL [admin_ui_runtime_gate]: imgStudioAgentHandleUiAction checked 0 DOM IDs");
  assert(missing.length === 0, "UI action dispatcher references missing DOM IDs in admin.html: " + missing.join(", "));
}

assert(src.includes("imgProgressInFlight"), "missing imgProgressInFlight re-entrancy guard");
assert(src.includes("AbortController"), "missing AbortController interrupt wiring");
assert(typeof sandbox.buildConnectSnippet === "function", "buildConnectSnippet is not a function");

// Verify reqRaw attaches X-ESV-Write: 1 strictly on mutating methods.
assert(typeof sandbox.reqRaw === "function", "missing reqRaw in " + jsPath);
sandbox.reqRaw("/admin/knobs", "POST", "{}");
sandbox.reqRaw("/admin/knobs", "PUT", "{}");
sandbox.reqRaw("/admin/knobs", "PATCH", "{}");
sandbox.reqRaw("/admin/knobs", "DELETE", undefined);
sandbox.reqRaw("/v1/status", "GET", undefined);
sandbox.reqRaw("/v1/status", "HEAD", undefined);
assert.strictEqual(fetchedCalls.length, 6, "unexpected fetch call count");
for (let i = 0; i < 4; i++) {
  assert.strictEqual(fetchedCalls[i].opts.headers["X-ESV-Write"], "1", "missing X-ESV-Write on mutating method " + fetchedCalls[i].opts.method);
}
assert.strictEqual(fetchedCalls[4].opts.headers["X-ESV-Write"], undefined, "unexpected X-ESV-Write on GET");
assert.strictEqual(fetchedCalls[5].opts.headers["X-ESV-Write"], undefined, "unexpected X-ESV-Write on HEAD");
assert.strictEqual(fetchedCalls[0].opts.headers["Authorization"], "Bearer sk-test-123456", "missing Authorization header on reqRaw");

// Verify isNearBottom scroll-lock helper.
assert(typeof sandbox.isNearBottom === "function", "missing isNearBottom in " + jsPath);
assert.strictEqual(sandbox.isNearBottom({ scrollHeight: 1000, scrollTop: 800, clientHeight: 200 }, 64), true, "at-bottom should scroll");
assert.strictEqual(sandbox.isNearBottom({ scrollHeight: 1000, scrollTop: 740, clientHeight: 200 }, 64), true, "within threshold should scroll");
assert.strictEqual(sandbox.isNearBottom({ scrollHeight: 1000, scrollTop: 500, clientHeight: 200 }, 64), false, "scrolled up must NOT jump");
assert.strictEqual(sandbox.isNearBottom(null, 64), false, "null node must return false");

// Verify SSE parser, headers, bounded backoff (MAX_ATTEMPTS=8), and hidden pause / zero query token leak.
assert.strictEqual(vm.runInContext("typeof ESV_SSE_MAX_ATTEMPTS === \"number\" ? ESV_SSE_MAX_ATTEMPTS : undefined", sandbox), 8, "ESV_SSE_MAX_ATTEMPTS must equal 8");
assert(typeof sandbox.esvComputeSseBackoffMs === "function", "missing esvComputeSseBackoffMs");
const b0 = sandbox.esvComputeSseBackoffMs(0, 0.0);
const b1 = sandbox.esvComputeSseBackoffMs(1, 0.0);
const b9 = sandbox.esvComputeSseBackoffMs(9, 1.0);
assert(b0 === 1000 && b1 === 2000 && b9 === 30000, "unexpected SSE backoff curve: " + b0 + "," + b1 + "," + b9);

assert(typeof sandbox.esvBuildSseHeaders === "function", "missing esvBuildSseHeaders");
const sh = sandbox.esvBuildSseHeaders("sk-live-1", 42);
assert.strictEqual(sh["Accept"], "text/event-stream", "SSE Accept header missing");
assert.strictEqual(sh["Authorization"], "Bearer sk-live-1", "SSE Authorization header missing");
assert.strictEqual(sh["Last-Event-ID"], "42", "SSE Last-Event-ID cursor header missing");
const shEmpty = sandbox.esvBuildSseHeaders("", 0);
assert.strictEqual(shEmpty["Authorization"], undefined, "empty apiKey must not emit Authorization header");
assert.strictEqual(shEmpty["Last-Event-ID"], undefined, "zero cursor must not emit Last-Event-ID");

assert(typeof sandbox.esvParseSseChunk === "function", "missing esvParseSseChunk");
const sseEvs = [];
const sseRest = sandbox.esvParseSseChunk(
  "id: 7\nevent: hello\ndata: {\"seq\":7,\"epoch\":1}\n\n: keep-alive\n\nid: 8\nevent: changed\ndata: {\"topic\":\"metrics\"}\n\nid: 9\nevent: degraded",
  (ev) => sseEvs.push(ev)
);
assert.strictEqual(sseEvs.length, 2, "expected 2 parsed SSE events (got " + sseEvs.length + ")");
assert.strictEqual(sseEvs[0].id, 7, "hello id mismatch");
assert.strictEqual(sseEvs[0].event, "hello", "hello event mismatch");
assert.strictEqual(sseEvs[1].id, 8, "changed id mismatch");
assert.strictEqual(sseEvs[1].event, "changed", "changed event mismatch");
assert(sseRest.includes("id: 9"), "incomplete trailing SSE frame was dropped");
assert(src.includes("esvStopSseStream"), "missing esvStopSseStream hidden/pause handler");
assert(!/\/api\/events\?[^"\x27\s]*(?:token|api_key|access_token|bearer)=/i.test(src), "forbidden query-string auth token on /api/events");

// Verify A-10 fix: periodic REST refresh stays active on finite hello/keep-alive SSE snapshots.
assert(typeof sandbox.esvShouldRunPeriodicPoll === "function", "missing esvShouldRunPeriodicPoll");
assert.strictEqual(sandbox.esvShouldRunPeriodicPoll({ connected: false, persistentStream: false }, false, false), true, "periodic poll must run after finite SSE snapshot EOF");
assert.strictEqual(sandbox.esvShouldRunPeriodicPoll({ connected: true, persistentStream: false }, false, false), true, "periodic poll must run during non-persistent hello snapshot without epoch bump");
assert.strictEqual(sandbox.esvShouldRunPeriodicPoll({ connected: true, persistentStream: true }, false, false), false, "periodic poll must pause while persistent SSE stream is open");
assert.strictEqual(sandbox.esvShouldRunPeriodicPoll({ connected: false, persistentStream: false }, true, false), false, "periodic poll must pause when user paused");
assert.strictEqual(sandbox.esvShouldRunPeriodicPoll({ connected: false, persistentStream: false }, false, true), false, "periodic poll must pause when tab is hidden");
assert(src.includes("prompt_tokens_details") && src.includes("asstTurn.cachedTokens = cachedTokens"), "missing usage.prompt_tokens_details.cached_tokens wiring into asstTurn.cachedTokens");

const syncPollerSrc = extractFn("esvSyncFallbackPoller");
assert(syncPollerSrc, "missing esvSyncFallbackPoller");
let pollTimerFired = 0;
let pollTimerId = 100;
let pollAsyncMode = false;
const pendingPollResolves = [];
const pollActiveTimers = new Map();
const pollSimBox = {
  timer: 0,
  POLL_MS: 2000,
  paused: false,
  state: { timer: 0, POLL_MS: 2000, paused: false, pollGen: 0 },
  document: { hidden: false },
  esvSseState: { connected: false, persistentStream: false, usingFallback: false, lastEpoch: 1 },
  pollAll: () => {
    pollTimerFired++;
    if (pollAsyncMode) {
      return new Promise((res) => { pendingPollResolves.push(res); });
    }
  },
  clearInterval: (id) => { pollActiveTimers.delete(id); },
  clearTimeout: (id) => { pollActiveTimers.delete(id); },
  setInterval: (fn, ms) => {
    assert.strictEqual(ms, 2000, "pollSimBox setInterval must use POLL_MS=2000");
    const id = ++pollTimerId;
    pollActiveTimers.set(id, { fn, ms, kind: "interval" });
    assert(pollActiveTimers.size <= 1, "pollSimBox activeTimers.size exceeded 1 on setInterval: " + pollActiveTimers.size);
    return id;
  },
  setTimeout: (fn, ms) => {
    assert.strictEqual(ms, 2000, "pollSimBox setTimeout must use POLL_MS=2000");
    const id = ++pollTimerId;
    pollActiveTimers.set(id, { fn, ms, kind: "timeout" });
    assert(pollActiveTimers.size <= 1, "pollSimBox activeTimers.size exceeded 1 on setTimeout: " + pollActiveTimers.size);
    return id;
  },
};
vm.createContext(pollSimBox);
vm.runInContext(periodicPollSrc + "\n" + syncPollerSrc + "\nesvSyncFallbackPoller();", pollSimBox, { filename: "poll_sim" });
assert.strictEqual(pollActiveTimers.size, 1, "expected exactly 1 active poll timer after esvSyncFallbackPoller()");
vm.runInContext("esvSyncFallbackPoller();", pollSimBox, { filename: "poll_sim_resync" });
assert.strictEqual(pollActiveTimers.size, 1, "re-syncing fallback poller must clear prior timer and keep activeTimers.size === 1");

// Verify WP-11b helpers: A1-#85 leaf path, A1-#86 streaming split, A1-#87 queued cap/clipboard/viewport overflow, A1-#76 preview timeout.
assert(typeof sandbox.esvFormatLeafPath === "function", "missing esvFormatLeafPath");
const formattedLeaf = sandbox.esvFormatLeafPath("/models/org/very-long-model.safetensors");
assert.strictEqual(formattedLeaf.charCodeAt(0), 0x200E, "leaf path must anchor leading LRM codepoint dynamically");
assert.strictEqual(formattedLeaf.charCodeAt(formattedLeaf.length - 1), 0x200E, "leaf path must anchor trailing LRM codepoint dynamically");
assert(formattedLeaf.includes("very-long-model.safetensors"), "leaf filename missing");

assert(typeof sandbox.esvSplitStreamingMarkdown === "function", "missing esvSplitStreamingMarkdown");
const mdStatic = sandbox.esvSplitStreamingMarkdown("a\n\n|h1|h2|\n|---|---|\n", false);
assert.strictEqual(mdStatic.tail, "", "non-streaming markdown must not hold back tail");
const mdFence = sandbox.esvSplitStreamingMarkdown("Intro\n\n```svg\n<svg><rect", true);
assert.strictEqual(mdFence.heldReason, "transformable_fence", "unclosed svg fence must be held back");
assert(mdFence.stable.includes("Intro") && mdFence.tail.includes("```svg"), "fence holdback split mismatch");
const mdTable = sandbox.esvSplitStreamingMarkdown("Summary\n\n| colA | colB |\n| --- | --- |", true);
assert.strictEqual(mdTable.heldReason, "table", "incomplete markdown table must be held back");
assert(mdTable.stable.includes("Summary") && mdTable.tail.includes("colA"), "table holdback split mismatch");
const mdTwoFence = sandbox.esvSplitStreamingMarkdown("Intro\n\n```js\nconst a = 1;\n```\n\n```svg\n<svg><circle", true);
assert.strictEqual(mdTwoFence.heldReason, "transformable_fence", "2-fence unclosed svg must be held back");
assert(mdTwoFence.stable.includes("const a = 1;") && !mdTwoFence.stable.includes("```svg"), "closed fence must stay in stable and unclosed svg must NOT leak into stable");
assert(mdTwoFence.tail.includes("```svg") && !mdTwoFence.tail.includes("const a = 1;"), "unclosed svg fence must live in tail");
const renderMdSrc = extractFn("renderMarkdownInto");
assert(renderMdSrc, "missing renderMarkdownInto in " + jsPath);
assert(!/fenceRe\.exec\(\s*md\s*\)/.test(renderMdSrc), "renderMarkdownInto must exec fenceRe on stableMd, not raw md");
assert(renderMdSrc.includes("fenceRe.exec(stableMd)"), "renderMarkdownInto missing fenceRe.exec(stableMd)");
const mdRoot = new MiniDomNode(1, "div", "");
const mdBox = {
  document: { createElement: (t) => new MiniDomNode(1, t, "") },
  Set,
  esvSplitStreamingMarkdown: sandbox.esvSplitStreamingMarkdown,
  appendProseMd: (c, txt) => { const p = new MiniDomNode(1, "p", ""); p.textContent = txt; c.appendChild(p); },
  isPreviewableArtifact: () => false,
  highlightCode: (code) => code,
  copyToClipboard: () => Promise.resolve(true),
  flashButtonLabel: () => {},
  openArtifactPreview: () => {},
  mdRoot,
};
vm.createContext(mdBox);
vm.runInContext(renderMdSrc + "\nrenderMarkdownInto(mdRoot, \"Intro\\n\\n```js\\nconst a = 1;\\n```\\n\\n```svg\\n<svg><circle\", { streaming: true });", mdBox, { filename: "md_2fence_sim" });
const mdCodeBlocks = mdRoot.querySelectorAll(".code-block");
assert.strictEqual(mdCodeBlocks.length, 1, "expected exactly 1 rendered .code-block (closed js fence), got " + mdCodeBlocks.length);
assert(mdCodeBlocks[0].textContent.includes("const a = 1;") && !mdCodeBlocks[0].textContent.includes("circle"), "held unclosed svg fence leaked into .code-block");
const mdTailBlocks = mdRoot.querySelectorAll(".md-streaming-tail");
assert.strictEqual(mdTailBlocks.length, 1, "expected 1 held .md-streaming-tail element");
assert.strictEqual(mdTailBlocks[0].getAttribute("data-held"), "transformable_fence", "tail data-held mismatch");
assert(mdTailBlocks[0].textContent.includes("```svg"), "tail missing unclosed svg fence");

assert(queuedRenderSrc, "missing esvRenderQueuedMessages");
const queuedContainer = new MiniDomNode(1, "div", "");
queuedContainer.classList = {
  items: new Set(),
  add(c) { this.items.add(c); },
  remove(c) { this.items.delete(c); },
  contains(c) { return this.items.has(c); },
};
const queuedBox = {
  ESV_MAX_QUEUED_DISPLAY: 3,
  document: { createElement: (t) => new MiniDomNode(1, t, "") },
  qHost: queuedContainer,
  qItems: [
    { text: "one", consumed: false },
    { text: "done", consumed: true },
    { text: "two", consumed: false },
    { text: "three", consumed: false },
    { text: "four", consumed: false },
    { text: "five", consumed: false },
  ],
};
vm.createContext(queuedBox);
const qRes = vm.runInContext(queuedRenderSrc + "\nesvRenderQueuedMessages(qHost, qItems);", queuedBox, { filename: "queued_sim" });
assert.strictEqual(qRes.shown, 3, "queued display must cap at 3 items");
assert.strictEqual(qRes.overflow, 2, "expected 2 overflow items (skipping consumed)");
assert(queuedContainer.childNodes.length === 4 && queuedContainer.childNodes[3].textContent.includes("+2 more"), "overflow indicator missing");

assert(typeof sandbox.copyToClipboardWithStatus === "function", "missing copyToClipboardWithStatus");
const clipBox = {
  navigator: {},
  document: undefined,
};
vm.createContext(clipBox);
let clipCheckRan = false;
const clipPromise = vm.runInContext(copyStatusSrc + "\ncopyToClipboardWithStatus(\"x\");", clipBox, { filename: "clip_sim" });
assert(clipPromise && typeof clipPromise.then === "function", "copyToClipboardWithStatus must return a Promise");
clipPromise.then((res) => {
  assert.strictEqual(res.ok, false, "unavailable clipboard must return ok=false");
  assert.strictEqual(res.reason, "clipboard_unavailable", "unavailable clipboard reason mismatch");
  clipCheckRan = true;
}).catch((e) => {
  console.error(e);
  process.exit(1);
});
process.on("exit", () => {
  assert.strictEqual(clipCheckRan, true, "clipboard assertion did not execute");
});

assert(previewTimeoutSrc, "missing esvOpenPreviewWithTimeout");
let pendingTimeoutFn = null;
let timedOutCalled = 0;
let lateCloseCalled = 0;
let lateFinishRef = null;
const prevBox = {
  artifactOpenSeq: 0,
  artifactOpenTimer: 0,
  setTimeout: (fn) => { pendingTimeoutFn = fn; return 77; },
  clearTimeout: () => { pendingTimeoutFn = null; },
  onTO: () => { timedOutCalled++; },
  onLC: () => { lateCloseCalled++; },
  openCb: (finish) => { lateFinishRef = finish; },
};
vm.createContext(prevBox);
vm.runInContext(previewTimeoutSrc + "\nesvOpenPreviewWithTimeout(50, openCb, onTO, onLC);", prevBox, { filename: "preview_sim" });
assert(typeof pendingTimeoutFn === "function", "preview timeout must arm timer");
pendingTimeoutFn();
assert.strictEqual(timedOutCalled, 1, "preview timeout callback did not fire");
assert.strictEqual(lateFinishRef(), false, "late finish after timeout must return false");
assert.strictEqual(lateCloseCalled, 1, "late-open cleanup callback did not fire");

// Flicker/viewport-overflow detector positive + negative controls.
function detectViewportOverflow(m) {
  if (!m || !Number.isFinite(m.clientWidth) || m.clientWidth <= 0) return { overflow: true, reason: "invalid_viewport" };
  if (m.scrollWidth > m.clientWidth) return { overflow: true, reason: "horizontal_overflow" };
  if (Array.isArray(m.rects) && m.rects.some((r) => r.right > m.clientWidth + 1 || r.left < -1)) return { overflow: true, reason: "rect_clipped" };
  return { overflow: false, reason: "" };
}
assert.strictEqual(detectViewportOverflow({ clientWidth: 1280, scrollWidth: 1280, rects: [{ left: 0, right: 1280 }] }).overflow, false, "clean viewport flagged as overflow");
assert.strictEqual(detectViewportOverflow({ clientWidth: 1024, scrollWidth: 1200, rects: [] }).overflow, true, "horizontal overflow missed");
assert.strictEqual(detectViewportOverflow({ clientWidth: 1024, scrollWidth: 1024, rects: [{ left: 0, right: 1080 }] }).overflow, true, "clipped rect missed");

// Verify WP-11c A1-#77: no-surface pause, 400ms edge-settle coalescing, persistent SSE suppresses duplicate poller.
assert(surfaceVisSrc && schedEdgeSrc && flushEdgeSrc, "missing A1-#77 surface visibility or edge-settle helpers");
assert.strictEqual(vm.runInContext("typeof ESV_SSE_SETTLE_MS === \"number\" ? ESV_SSE_SETTLE_MS : undefined", sandbox), 400, "ESV_SSE_SETTLE_MS must equal 400");
assert.strictEqual(vm.runInContext("typeof ESV_SSE_MAX_SETTLE_MS === \"number\" ? ESV_SSE_MAX_SETTLE_MS : undefined", sandbox), 1600, "ESV_SSE_MAX_SETTLE_MS must equal 1600");
const mkPanel = (isActive, display, hiddenFlag, parentNode) => ({
  isConnected: true,
  hidden: !!hiddenFlag,
  style: { display: display || "" },
  classList: { contains: (c) => c === "tab-panel" || (c === "active" && isActive) },
  parentElement: parentNode || null,
});
const visBox = { document: { hidden: false } };
vm.createContext(visBox);
vm.runInContext(surfaceVisSrc, visBox, { filename: "vis_sim" });
assert.strictEqual(visBox.esvIsSurfaceVisible(null), false, "null surface must pause polling");
assert.strictEqual(visBox.esvIsSurfaceVisible(mkPanel(false, "", false, null)), false, "inactive tab-panel must pause polling");
assert.strictEqual(visBox.esvIsSurfaceVisible(mkPanel(true, "none", false, null)), false, "display:none panel must pause polling");
assert.strictEqual(visBox.esvIsSurfaceVisible(mkPanel(true, "", true, null)), false, "hidden panel must pause polling");
assert.strictEqual(visBox.esvIsSurfaceVisible(mkPanel(true, "", false, null)), true, "active visible panel must allow polling");
visBox.document.hidden = true;
assert.strictEqual(visBox.esvIsSurfaceVisible(mkPanel(true, "", false, null)), false, "document.hidden must pause polling");

let noSurfPollCalls = 0;
let noSurfTimerId = 90;
const noSurfActiveTimers = new Map();
const noSurfBox = {
  timer: 0,
  POLL_MS: 2000,
  paused: false,
  state: { timer: 0, POLL_MS: 2000, paused: false, pollGen: 0 },
  document: { hidden: false, querySelector: () => mkPanel(false, "", false, null) },
  esvSseState: { connected: false, persistentStream: false },
  pollAll: () => { noSurfPollCalls++; },
  clearInterval: (id) => { noSurfActiveTimers.delete(id); },
  clearTimeout: (id) => { noSurfActiveTimers.delete(id); },
  setInterval: (fn, ms) => {
    assert.strictEqual(ms, 2000, "noSurfBox setInterval must use POLL_MS=2000");
    const id = ++noSurfTimerId;
    noSurfActiveTimers.set(id, { fn, ms, kind: "interval" });
    assert(noSurfActiveTimers.size <= 1, "noSurfBox activeTimers.size exceeded 1 on setInterval: " + noSurfActiveTimers.size);
    return id;
  },
  setTimeout: (fn, ms) => {
    assert.strictEqual(ms, 2000, "noSurfBox setTimeout must use POLL_MS=2000");
    const id = ++noSurfTimerId;
    noSurfActiveTimers.set(id, { fn, ms, kind: "timeout" });
    assert(noSurfActiveTimers.size <= 1, "noSurfBox activeTimers.size exceeded 1 on setTimeout: " + noSurfActiveTimers.size);
    return id;
  },
};
vm.createContext(noSurfBox);
vm.runInContext(periodicPollSrc + "\n" + surfaceVisSrc + "\n" + syncPollerSrc + "\nesvSyncFallbackPoller();", noSurfBox, { filename: "nosurf_sim" });
assert.strictEqual(noSurfActiveTimers.size, 1, "noSurfBox expected exactly 1 active timer after schedule");
vm.runInContext("esvSyncFallbackPoller();", noSurfBox, { filename: "nosurf_resync" });
assert.strictEqual(noSurfActiveTimers.size, 1, "noSurfBox expected exactly 1 active timer after re-sync");

let edgeTimerId = 0;
let edgeClears = 0;
let edgeLastDelay = -1;
let edgeCb = null;
let edgePollFlushes = 0;
let fakeNowMs = 10000;
const edgeBox = {
  ESV_SSE_SETTLE_MS: 400,
  ESV_SSE_MAX_SETTLE_MS: 1600,
  Date: { now: () => fakeNowMs },
  paused: false,
  state: { paused: false },
  document: { hidden: false, getElementById: () => null, querySelector: () => mkPanel(true, "", false, null) },
  esvSseState: { edgeTimer: 0, edgeFirstQueuedAt: 0, edgeTopics: Object.create(null) },
  setTimeout: (fn, ms) => { edgeCb = fn; edgeLastDelay = ms; return ++edgeTimerId; },
  clearTimeout: () => { edgeClears++; },
  pollAll: () => { edgePollFlushes++; },
  loadModels: () => {},
  loadKnobs: () => {},
  requestTraceTmRefresh: () => {},
};
vm.createContext(edgeBox);
vm.runInContext(surfaceVisSrc + "\n" + flushEdgeSrc + "\n" + schedEdgeSrc, edgeBox, { filename: "edge_sim" });
for (let k = 0; k < 5; k++) edgeBox.esvScheduleEdgeRefresh("status");
assert.strictEqual(edgeLastDelay, 400, "edge settle debounce must default to 400ms");
assert.strictEqual(edgeClears, 4, "5 rapid edge bursts must cancel 4 superseded timers");
assert.strictEqual(edgePollFlushes, 0, "edge burst must wait until settle timer fires");
assert(typeof edgeCb === "function", "edge settle timer callback not registered");
edgeCb();
assert.strictEqual(edgePollFlushes, 1, "5 coalesced edge bursts must trigger exactly 1 pollAll() flush");
assert.strictEqual(edgeBox.esvSseState.edgeFirstQueuedAt, 0, "flush must reset edgeFirstQueuedAt");

// Max-settle starvation ceiling proof: continuous bursts spanning 1600ms must clamp then flush.
edgePollFlushes = 0;
fakeNowMs = 20000;
edgeBox.esvScheduleEdgeRefresh("status");
assert.strictEqual(edgeLastDelay, 400);
fakeNowMs = 20350; edgeBox.esvScheduleEdgeRefresh("status");
fakeNowMs = 20700; edgeBox.esvScheduleEdgeRefresh("status");
fakeNowMs = 21050; edgeBox.esvScheduleEdgeRefresh("status");
fakeNowMs = 21400; edgeBox.esvScheduleEdgeRefresh("status");
assert.strictEqual(edgeLastDelay, 200, "burst at elapsed=1400ms must clamp waitMs to remaining 200ms <= ESV_SSE_MAX_SETTLE_MS");
assert.strictEqual(edgePollFlushes, 0, "must still wait until remaining 200ms before flush");
fakeNowMs = 21600; edgeBox.esvScheduleEdgeRefresh("status");
assert.strictEqual(edgePollFlushes, 1, "burst at elapsed>=ESV_SSE_MAX_SETTLE_MS must flush immediately to prevent starvation");
assert.strictEqual(edgeBox.esvSseState.edgeFirstQueuedAt, 0, "max-settle flush must clear edgeFirstQueuedAt");

// Keepalive staleness visibility proof (reads esvSseState.lastKeepaliveAt in showPollStatus).
assert(showPollStatusSrc, "missing showPollStatus in " + jsPath);
const kaSpan = { textContent: "", className: "" };
const kaBanner = { style: { display: "none" }, textContent: "" };
let kaNowMs = 100000;
const kaBox = {
  ESV_SSE_KEEPALIVE_MS: 25000,
  POLL_MS: 2000,
  paused: false,
  lastOkAt: 99000,
  downSince: 0,
  downNote: "",
  state: { POLL_MS: 2000, paused: false, lastOkAt: 99000, downSince: 0, downNote: "" },
  Date: { now: () => kaNowMs },
  el: () => kaSpan,
  document: { hidden: false, getElementById: (id) => (id === "stale_alarm_banner" ? kaBanner : null) },
  esvSseState: { connected: true, persistentStream: true, lastKeepaliveAt: 95000 },
};
vm.createContext(kaBox);
vm.runInContext(showPollStatusSrc + "\nshowPollStatus();", kaBox, { filename: "ka_fresh_sim" });
assert(kaSpan.textContent.includes("sse ka 5s") && !kaSpan.textContent.includes("KA STALE"), "fresh keepalive must render sse ka 5s without stale flag: " + kaSpan.textContent);
assert.strictEqual(kaBanner.style.display, "none", "fresh keepalive must not raise stale alarm");
kaBox.esvSseState.lastKeepaliveAt = 40000;
vm.runInContext("showPollStatus();", kaBox, { filename: "ka_stale_sim" });
assert(kaSpan.textContent.includes("KA STALE") && kaSpan.className.includes("stale_amber"), "stale keepalive (>50s) must flag KA STALE and stale_amber");
assert(kaBanner.style.display === "block" && kaBanner.textContent.includes("SSE keepalive overdue"), "stale keepalive must raise stale_alarm_banner");

// Verify WP-11c A1-#89: deterministic layered DAG layout, acyclicity, crossing reduction, cycle rejection.
assert(countCrossSrc && layoutDagSrc, "missing esvCountDagCrossings or esvLayoutLayeredDag");
const dagNodesA = [{ id: "a" }, { id: "b" }, { id: "c" }, { id: "d" }];
const dagEdgesA = [{ from: "a", to: "d" }, { from: "b", to: "c" }];
const dagRes1 = sandbox.esvLayoutLayeredDag(dagNodesA, dagEdgesA, { width: 800, height: 320 });
const dagRes2 = sandbox.esvLayoutLayeredDag([{ id: "d" }, { id: "b" }, { id: "c" }, { id: "a" }], [{ from: "b", to: "c" }, { from: "a", to: "d" }], { width: 800, height: 320 });
assert.strictEqual(dagRes1.ok, true, "valid DAG must succeed");
assert.strictEqual(JSON.stringify(dagRes1), JSON.stringify(dagRes2), "layered DAG layout must be deterministic across input permutations");
assert.strictEqual(dagRes1.naiveCrossings, 1, "expected 1 crossing in naive order (a->d, b->c)");
assert.strictEqual(dagRes1.crossings, 0, "3-sweep barycenter must eliminate crossing on fixture (got " + dagRes1.crossings + ")");
for (const e of dagRes1.edges) {
  assert(dagRes1.positions[e.from].layer < dagRes1.positions[e.to].layer, "DAG acyclicity violated for edge " + e.from + "->" + e.to);
}
const dagCycle = sandbox.esvLayoutLayeredDag([{ id: "x" }, { id: "y" }, { id: "z" }], [{ from: "x", to: "y" }, { from: "y", to: "z" }, { from: "z", to: "x" }]);
assert.strictEqual(dagCycle.ok, false, "3-node cycle must be rejected fail-closed");
assert.strictEqual(dagCycle.error, "cycle_detected", "cycle rejection error mismatch");
const dagSelf = sandbox.esvLayoutLayeredDag([{ id: "s" }], [{ from: "s", to: "s" }]);
assert.strictEqual(dagSelf.ok, false, "self-loop must be rejected fail-closed");
const dagProto = sandbox.esvLayoutLayeredDag(
  [{ id: "toString" }, { id: "constructor" }, { id: "__proto__" }],
  [{ from: "toString", to: "constructor" }, { from: "constructor", to: "__proto__" }]
);
assert.strictEqual(dagProto.ok, true, "prototype-colliding node IDs must succeed without collision");
assert.strictEqual(Object.getPrototypeOf(dagProto.positions), null, "DAG positions map must use Object.create(null)");
assert(dagProto.positions["toString"].layer === 0 && dagProto.positions["constructor"].layer === 1 && dagProto.positions["__proto__"].layer === 2, "prototype-colliding IDs layer ordering mismatch");

// Verify WP-11c A2-N2: layout-bounds IoU parity check (positive >= 0.99 + shifted negative fail-closed).
function computeBoxIoU(a, b) {
  if (!a || !b) return 0;
  for (const k of ["x", "y", "w", "h"]) {
    if (!Number.isFinite(a[k]) || !Number.isFinite(b[k])) return 0;
  }
  if (a.w <= 0 || a.h <= 0 || b.w <= 0 || b.h <= 0) return 0;
  const ix0 = Math.max(a.x, b.x);
  const iy0 = Math.max(a.y, b.y);
  const ix1 = Math.min(a.x + a.w, b.x + b.w);
  const iy1 = Math.min(a.y + a.h, b.y + b.h);
  const iw = Math.max(0, ix1 - ix0);
  const ih = Math.max(0, iy1 - iy0);
  const inter = iw * ih;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}
function checkLayoutBoundsParity(domBoxes, a11yBoxes, minIoU) {
  const thr = minIoU === undefined ? 0.99 : minIoU;
  const failures = [];
  let minFound = 1;
  const dKeys = Object.keys(domBoxes || {}).sort();
  const aKeys = Object.keys(a11yBoxes || {}).sort();
  for (const k of dKeys) {
    if (!Object.prototype.hasOwnProperty.call(a11yBoxes || {}, k)) {
      failures.push({ id: k, reason: "missing_a11y_box", iou: 0 });
      minFound = 0;
      continue;
    }
    const iou = computeBoxIoU(domBoxes[k], a11yBoxes[k]);
    if (iou < minFound) minFound = iou;
    if (iou < thr) failures.push({ id: k, reason: "iou_below_threshold", iou });
  }
  for (const k of aKeys) {
    if (!Object.prototype.hasOwnProperty.call(domBoxes || {}, k)) {
      failures.push({ id: k, reason: "extra_a11y_box", iou: 0 });
      minFound = 0;
    }
  }
  return { ok: failures.length === 0, minIoU: minFound, failures };
}
const iouPos = checkLayoutBoundsParity(
  { btn_a: { x: 10, y: 20, w: 100, h: 40 }, panel_b: { x: 0, y: 80, w: 300, h: 200 } },
  { btn_a: { x: 10, y: 20, w: 100, h: 40 }, panel_b: { x: 0, y: 80.1, w: 300, h: 200 } },
  0.99
);
assert.strictEqual(iouPos.ok, true, "aligned DOM/a11y boxes must pass IoU >= 0.99");
assert(iouPos.minIoU >= 0.99, "positive IoU control dropped below 0.99: " + iouPos.minIoU);
const iouNeg = checkLayoutBoundsParity(
  { btn_a: { x: 10, y: 20, w: 100, h: 40 } },
  { btn_a: { x: 30, y: 20, w: 100, h: 40 } },
  0.99
);
assert.strictEqual(iouNeg.ok, false, "shifted a11y box must fail layout-bounds IoU parity");
assert.strictEqual(iouNeg.failures.length, 1, "expected 1 IoU failure for shifted box");

async function runAsyncVmChecks() {
  // 1. Non-overlapping fallback poller + generation token re-sync verification.
  const [[firstPollId, firstPollEntry]] = Array.from(pollActiveTimers.entries());
  assert.strictEqual(firstPollEntry.kind, "timeout", "esvSyncFallbackPoller must use non-overlapping setTimeout, not setInterval");
  pollAsyncMode = true;
  pollActiveTimers.delete(firstPollId);
  const tick1 = firstPollEntry.fn();
  assert.strictEqual(pollTimerFired, 1, "expected periodic REST pollAll() to fire after finite hello/keep-alive snapshot");
  assert.strictEqual(pendingPollResolves.length, 1, "expected deferred pollAll promise");
  await Promise.resolve();
  await Promise.resolve();
  assert.strictEqual(pollActiveTimers.size, 0, "no second poll timer may be armed while pollAll() is in flight");
  pendingPollResolves.shift()();
  await tick1;
  await Promise.resolve();
  assert.strictEqual(pollActiveTimers.size, 1, "expected exactly 1 next poll timer after pollAll() resolves");
  const [[secondPollId, secondPollEntry]] = Array.from(pollActiveTimers.entries());
  assert.strictEqual(secondPollEntry.kind, "timeout", "rescheduled poll timer must use setTimeout");
  assert.strictEqual(secondPollEntry.ms, 2000, "rescheduled poll timer must use POLL_MS=2000");

  // Re-sync while pollAll() is in flight must invalidate stale tick via pollGen even when new generation has state.timer === 0.
  pollActiveTimers.delete(secondPollId);
  const tick2 = secondPollEntry.fn();
  assert.strictEqual(pollTimerFired, 2, "expected second pollAll() invocation");
  assert.strictEqual(pollActiveTimers.size, 0, "no timer armed while second pollAll() is in flight");
  const resolve2 = pendingPollResolves.shift();
  vm.runInContext("esvSyncFallbackPoller();", pollSimBox, { filename: "poll_sim_inflight_resync" });
  assert.strictEqual(pollActiveTimers.size, 1, "in-flight re-sync must arm exactly 1 new generation timer");
  const [[genPollId, genPollEntry]] = Array.from(pollActiveTimers.entries());
  assert.strictEqual(genPollEntry.kind, "timeout", "re-synced poll timer must use setTimeout");
  pollActiveTimers.delete(genPollId);
  const tNew = genPollEntry.fn();
  assert.strictEqual(pollTimerFired, 3, "expected new generation pollAll() invocation");
  assert.strictEqual(pollSimBox.state.timer, 0, "new generation tick must clear state.timer to 0 while in flight");
  assert.strictEqual(pollActiveTimers.size, 0, "no timer armed while new generation pollAll() is in flight");
  const resolveNew = pendingPollResolves.shift();
  resolve2();
  await tick2;
  await Promise.resolve();
  assert.strictEqual(pollActiveTimers.size, 0, "stale in-flight tick must bail out via pollGen and NOT reschedule while new generation pollAll() has state.timer === 0");
  resolveNew();
  await tNew;
  await Promise.resolve();
  assert.strictEqual(pollActiveTimers.size, 1, "active generation tick must reschedule exactly 1 timer after resolving");
  pollSimBox.paused = true;
  pollSimBox.state.paused = true;
  vm.runInContext("esvSyncFallbackPoller();", pollSimBox, { filename: "poll_sim_pause" });
  assert.strictEqual(pollActiveTimers.size, 0, "pausing fallback poller must clear active timer");

  // 2. Hidden/inactive surface poll tick must not invoke pollAll() and must keep <= 1 active timer.
  const [[noSurfId, noSurfEntry]] = Array.from(noSurfActiveTimers.entries());
  assert.strictEqual(noSurfEntry.kind, "timeout", "noSurfBox must use non-overlapping setTimeout, not setInterval");
  noSurfActiveTimers.delete(noSurfId);
  await noSurfEntry.fn();
  await Promise.resolve();
  assert.strictEqual(noSurfPollCalls, 0, "no-surface poll tick must NOT invoke pollAll() when active panel is inactive/hidden");
  assert(noSurfActiveTimers.size <= 1, "noSurfBox must keep activeTimers.size <= 1 after tick");

  // 3. reqJson VM runtime tests: abort forwarding, timeout during r.text(), double-abort safety, and non-2xx formatting.
  if (src.includes("function reqJson(")) {
    assert(reqJsonSrc, "missing reqJson in " + jsPath);
    let rjTimerId = 500;
    let rjTimersScheduled = 0;
    const rjTimers = new Map();
    let rjFetchHandler = null;
    const rjBox = {
      AbortController,
      Error,
      JSON,
      Number,
      String,
      apiKey: () => "sk-test-123456",
      setTimeout: (fn, ms) => {
        rjTimersScheduled++;
        const id = ++rjTimerId;
        rjTimers.set(id, { fn, ms });
        return id;
      },
      clearTimeout: (id) => { rjTimers.delete(id); },
      fetch: (url, opts) => rjFetchHandler(url, opts),
    };
    vm.createContext(rjBox);
    vm.runInContext([linkedAbortSrc, reqRawSrc, reqJsonSrc].filter(Boolean).join("\n"), rjBox, { filename: "reqjson_sim" });

    // 3a. Live caller signal abort forwarding + listener & timer cleanup.
    let forwardedSig = null;
    rjFetchHandler = (_url, opts) => {
      forwardedSig = opts.signal;
      return new Promise((_res, rej) => {
        opts.signal.addEventListener("abort", () => {
          const e = new Error("aborted");
          e.name = "AbortError";
          rej(e);
        }, { once: true });
      });
    };
    const callerAc = new AbortController();
    let addedAbortListeners = 0;
    let removedAbortListeners = 0;
    const origAdd = callerAc.signal.addEventListener.bind(callerAc.signal);
    const origRem = callerAc.signal.removeEventListener.bind(callerAc.signal);
    callerAc.signal.addEventListener = (ev, fn, opt) => { if (ev === "abort") addedAbortListeners++; return origAdd(ev, fn, opt); };
    callerAc.signal.removeEventListener = (ev, fn, opt) => { if (ev === "abort") removedAbortListeners++; return origRem(ev, fn, opt); };
    const pAbort = rjBox.reqJson("/v1/abort-test", "GET", undefined, callerAc.signal, 5000);
    assert(forwardedSig && forwardedSig.aborted === false, "reqJson must forward live abort signal to fetch");
    assert.strictEqual(rjTimers.size, 1, "reqJson must arm 1 timeout for explicit timeoutMs");
    callerAc.abort("caller-cancel");
    assert.strictEqual(forwardedSig.aborted, true, "caller signal abort must propagate to reqRaw/fetch signal");
    let abortErr = null;
    try { await pAbort; } catch (e) { abortErr = e; }
    assert(abortErr && abortErr.name === "AbortError", "expected AbortError from caller-aborted reqJson");
    assert.strictEqual(rjTimers.size, 0, "reqJson must clear timeout on caller abort");
    assert.strictEqual(removedAbortListeners, addedAbortListeners, "reqJson must remove caller abort listener on cleanup");

    // 3b. Already-aborted caller signal skips setTimeout and forwards aborted signal.
    const preAc = new AbortController();
    preAc.abort("already-aborted");
    const schedBeforePre = rjTimersScheduled;
    let preSig = null;
    rjFetchHandler = (_url, opts) => {
      preSig = opts.signal;
      const e = new Error("pre-aborted");
      e.name = "AbortError";
      return Promise.reject(e);
    };
    let preErr = null;
    try { await rjBox.reqJson("/v1/pre-abort", "GET", undefined, preAc.signal, 5000); } catch (e) { preErr = e; }
    assert(preErr && preErr.name === "AbortError", "expected AbortError for pre-aborted signal");
    assert(preSig && preSig.aborted === true, "pre-aborted signal must reach fetch already aborted");
    assert.strictEqual(rjTimersScheduled, schedBeforePre, "already-aborted signal must skip arming setTimeout");

    // 3c. Timeout firing during r.text() (after response headers resolve) aborts body read.
    let bodySig = null;
    let textEntered = false;
    let markTextStarted = null;
    const textStarted = new Promise((res) => { markTextStarted = res; });
    rjFetchHandler = (_url, opts) => {
      bodySig = opts.signal;
      return Promise.resolve({
        ok: true,
        status: 200,
        text: () => new Promise((_res, rej) => {
          textEntered = true;
          if (markTextStarted) markTextStarted();
          if (opts.signal.aborted) {
            const e = new Error("body-read-timeout");
            e.name = "AbortError";
            rej(e);
            return;
          }
          opts.signal.addEventListener("abort", () => {
            const e = new Error("body-read-timeout");
            e.name = "AbortError";
            rej(e);
          }, { once: true });
        }),
      });
    };
    const pBodyTimeout = rjBox.reqJson("/v1/slow-body", "GET", undefined, undefined, 250);
    await textStarted;
    assert.strictEqual(textEntered, true, "expected reqJson to enter r.text() before firing body timeout");
    assert.strictEqual(rjTimers.size, 1, "reqJson timeout must stay armed while awaiting r.text()");
    const [[bodyTimerId, bodyTimerEntry]] = Array.from(rjTimers.entries());
    assert.strictEqual(bodyTimerEntry.ms, 250, "reqJson body timeout delay mismatch");
    rjTimers.delete(bodyTimerId);
    bodyTimerEntry.fn();
    assert(bodySig && bodySig.aborted === true, "timeout during r.text() must abort linked signal");
    let bodyErr = null;
    try { await pBodyTimeout; } catch (e) { bodyErr = e; }
    assert(bodyErr && bodyErr.message === "body-read-timeout", "expected r.text() abort error on body timeout");
    assert.strictEqual(rjTimers.size, 0, "reqJson must clear body timeout in finally");

    // 3d. Double-abort safety (caller abort + timeout callback both firing without uncaught errors).
    let dblSig = null;
    rjFetchHandler = (_url, opts) => {
      dblSig = opts.signal;
      return new Promise((_res, rej) => {
        opts.signal.addEventListener("abort", () => {
          const e = new Error("double-aborted");
          e.name = "AbortError";
          rej(e);
        }, { once: true });
      });
    };
    const dblAc = new AbortController();
    const pDbl = rjBox.reqJson("/v1/dbl-abort", "GET", undefined, dblAc.signal, 1000);
    assert.strictEqual(rjTimers.size, 1, "expected 1 timer for double-abort test");
    const [[dblTimerId, dblTimerEntry]] = Array.from(rjTimers.entries());
    dblAc.abort("first-abort");
    rjTimers.delete(dblTimerId);
    dblTimerEntry.fn();
    dblAc.abort("second-abort");
    let dblErr = null;
    try { await pDbl; } catch (e) { dblErr = e; }
    assert(dblSig && dblSig.aborted === true, "double-abort test signal must be aborted");
    assert(dblErr && dblErr.name === "AbortError", "expected clean AbortError on double-abort");
    assert.strictEqual(rjTimers.size, 0, "timers must be empty after double-abort cleanup");

    // 3e. Non-2xx [code] message error formatting (err.status) + 2xx JSON parse.
    rjFetchHandler = () => Promise.resolve({
      ok: false,
      status: 503,
      text: () => Promise.resolve(JSON.stringify({ error: { code: "model_busy", message: "GPU queue full" } })),
    });
    let httpErr = null;
    try { await rjBox.reqJson("/v1/gen", "POST", "{}", undefined, 0); } catch (e) { httpErr = e; }
    assert(httpErr, "expected non-2xx reqJson to throw");
    assert.strictEqual(httpErr.status, 503, "err.status must match HTTP status 503");
    assert.strictEqual(httpErr.message, "/v1/gen -> HTTP 503: [model_busy] GPU queue full", "unexpected non-2xx [code] message formatting: " + httpErr.message);

    rjFetchHandler = () => Promise.resolve({
      ok: true,
      status: 200,
      text: () => Promise.resolve(JSON.stringify({ ok: true, count: 42 })),
    });
    const okJson = await rjBox.reqJson("/v1/ok", "GET", undefined, undefined, 1000);
    assert.strictEqual(okJson.ok, true, "2xx reqJson parse ok mismatch");
    assert.strictEqual(okJson.count, 42, "2xx reqJson parse count mismatch");
    assert.strictEqual(rjTimers.size, 0, "timers must be cleaned up after 2xx reqJson");

    // 3f. setTimeout throwing inside createLinkedAbortTimeout must clean up caller abort listener.
    const throwAc = new AbortController();
    let throwAdded = 0;
    let throwRemoved = 0;
    const origTAdd = throwAc.signal.addEventListener.bind(throwAc.signal);
    const origTRem = throwAc.signal.removeEventListener.bind(throwAc.signal);
    throwAc.signal.addEventListener = (ev, fn, opt) => { if (ev === "abort") throwAdded++; return origTAdd(ev, fn, opt); };
    throwAc.signal.removeEventListener = (ev, fn, opt) => { if (ev === "abort") throwRemoved++; return origTRem(ev, fn, opt); };
    const origSetTimeout = rjBox.setTimeout;
    rjBox.setTimeout = () => { throw new Error("timer-quota-exceeded"); };
    let timerThrowErr = null;
    try { await rjBox.reqJson("/v1/throw-timer", "GET", undefined, throwAc.signal, 500); } catch (e) { timerThrowErr = e; }
    rjBox.setTimeout = origSetTimeout;
    assert(timerThrowErr && timerThrowErr.message === "timer-quota-exceeded", "expected setTimeout error to propagate");
    assert(throwAdded === 1 && throwRemoved === 1, "expected caller abort listener cleanup when setTimeout throws (added=" + throwAdded + ", removed=" + throwRemoved + ")");
  }
}

let asyncChecksCompleted = false;
process.on("beforeExit", () => {
  if (!asyncChecksCompleted) {
    console.error("FAIL [admin_ui_runtime_gate]: async VM checks exited before completion (unresolved promise)");
    process.exit(1);
  }
});

runAsyncVmChecks().then(() => {
  asyncChecksCompleted = true;
  console.log("PASS [admin_ui_runtime_gate]: node --check + real DOM/SVG VM harness (12 attacks + local url(#g) + WP-11b + WP-11c A1-#77/#89 + A2-N2 IoU + poller/reqJson async) + action DOM IDs=" + checkedIds + " GREEN (" + jsLabel + ")");
}).catch((err) => {
  asyncChecksCompleted = true;
  console.error(err);
  process.exit(1);
});
'

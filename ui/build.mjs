import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const __dirname = dirname(fileURLToPath(import.meta.url));
const entry = resolve(__dirname, "src/app.ts");
const outFile = resolve(__dirname, "dist/app.html");

const bundled = await esbuild.build({
  entryPoints: [entry],
  bundle: true,
  minify: true,
  format: "iife",
  target: ["es2022"],
  write: false,
  platform: "browser",
});

const jsCode = bundled.outputFiles[0].text.replace(/<\/script>/gi, "<\\/script>");

const css = `
:root {
  color-scheme: light dark;
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--color-background-primary, #ffffff);
  color: var(--color-text-primary, #18181b);
  font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
  font-size: 13px;
  line-height: 1.45;
}
.shell {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 14px;
  max-width: 960px;
  margin: 0 auto;
}
.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px 12px;
  background: var(--color-background-secondary, #f4f4f5);
  border: 1px solid var(--color-border-primary, #e4e4e7);
  border-radius: 10px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
.brand-title {
  font-weight: 700;
  font-size: 14px;
  white-space: nowrap;
}
.brand-account {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.brand-dot {
  width: 9px;
  height: 9px;
  border-radius: 999px;
  flex: none;
}
.dot-ok { background: #16a34a; box-shadow: 0 0 0 3px rgba(22, 163, 74, 0.2); }
.dot-off { background: #a1a1aa; }
.topbar-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex: none;
}
.content {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.card {
  background: var(--color-background-secondary, #fafafa);
  border: 1px solid var(--color-border-primary, #e4e4e7);
  border-radius: 12px;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.section-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
h2, h3 {
  margin: 0;
  font-size: 14px;
  font-weight: 650;
}
.muted { color: var(--color-text-secondary, #71717a); }
.small { font-size: 12px; }
.tiny { font-size: 11px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
.banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 9px 12px;
  border-radius: 9px;
  font-size: 12.5px;
  border: 1px solid transparent;
}
.banner-info {
  background: var(--color-background-info, rgba(59, 130, 246, 0.12));
  color: var(--color-text-info, #2563eb);
  border-color: var(--color-border-info, rgba(59, 130, 246, 0.25));
}
.banner-success {
  background: var(--color-background-success, rgba(22, 163, 74, 0.12));
  color: var(--color-text-success, #15803d);
  border-color: var(--color-border-success, rgba(22, 163, 74, 0.25));
}
.banner-warning {
  background: var(--color-background-warning, rgba(245, 158, 11, 0.14));
  color: var(--color-text-warning, #b45309);
  border-color: var(--color-border-warning, rgba(245, 158, 11, 0.3));
}
.banner-danger {
  background: var(--color-background-danger, rgba(239, 68, 68, 0.12));
  color: var(--color-text-danger, #dc2626);
  border-color: var(--color-border-danger, rgba(239, 68, 68, 0.28));
}
.banner-close {
  background: none;
  border: none;
  color: inherit;
  cursor: pointer;
  font-size: 16px;
  line-height: 1;
  padding: 0 2px;
}
.auth-card { padding: 18px; }
.auth-hero {
  display: flex;
  align-items: flex-start;
  gap: 12px;
}
.auth-icon {
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: rgba(249, 115, 22, 0.14);
  color: #f97316;
  display: grid;
  place-items: center;
  font-size: 18px;
  flex: none;
}
.auth-hero p { margin: 6px 0 0; }
.auth-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.pending-box {
  background: var(--color-background-tertiary, rgba(127,127,127,0.08));
  border: 1px dashed var(--color-border-primary, #d4d4d8);
  border-radius: 10px;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.pending-head {
  display: flex;
  align-items: center;
  gap: 8px;
}
.pulse-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  background: #f59e0b;
  animation: pulse 1.4s infinite;
}
@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.85); }
}
.url-row, .row-gap {
  display: flex;
  align-items: center;
  gap: 8px;
}
.remote-box {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 10px;
}
.divider {
  height: 1px;
  background: var(--color-border-secondary, #e4e4e7);
}
.metrics-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
}
.metric-card {
  background: var(--color-background-secondary, #fafafa);
  border: 1px solid var(--color-border-primary, #e4e4e7);
  border-radius: 10px;
  padding: 11px 12px;
}
.metric-warn {
  border-color: var(--color-border-warning, rgba(245, 158, 11, 0.55));
  background: var(--color-background-warning, rgba(245, 158, 11, 0.08));
}
.metric-label { font-size: 11.5px; color: var(--color-text-secondary, #71717a); }
.metric-value { font-size: 20px; font-weight: 700; margin: 2px 0; }
.metric-sub { font-size: 11px; color: var(--color-text-tertiary, #a1a1aa); }
.hw-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(135px, 1fr));
  gap: 8px;
}
.hw-chip {
  text-align: left;
  padding: 9px 10px;
  border-radius: 9px;
  background: var(--color-background-primary, #ffffff);
  color: var(--color-text-primary, #18181b);
  border: 1px solid var(--color-border-primary, #d4d4d8);
  cursor: pointer;
  transition: border-color 0.12s, transform 0.08s;
}
.hw-chip:hover { border-color: #f97316; }
.hw-chip-active {
  border-color: #f97316;
  box-shadow: 0 0 0 2px rgba(249, 115, 22, 0.22);
  background: rgba(249, 115, 22, 0.07);
}
.hw-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
}
.hw-id { font-weight: 700; font-size: 13px; }
.hw-rate { font-size: 10.5px; color: var(--color-text-secondary, #71717a); }
.hw-vram { font-size: 11px; color: var(--color-text-secondary, #71717a); margin-top: 3px; }
.launch-bar {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.input {
  flex: 1;
  min-width: 140px;
  padding: 7px 10px;
  border-radius: 8px;
  border: 1px solid var(--color-border-primary, #d4d4d8);
  background: var(--color-background-primary, #ffffff);
  color: var(--color-text-primary, #18181b);
  font-size: 12.5px;
}
.checkbox-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  cursor: pointer;
  user-select: none;
}
.disabled-text { opacity: 0.45; cursor: not-allowed; }
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 7px 13px;
  border-radius: 8px;
  border: 1px solid transparent;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
}
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-lg { padding: 9px 16px; font-size: 13px; }
.btn-sm { padding: 4px 9px; font-size: 11.5px; }
.btn-primary {
  background: #f97316;
  color: #ffffff;
}
.btn-primary:hover:not(:disabled) { background: #ea580c; }
.btn-secondary {
  background: var(--color-background-primary, #ffffff);
  color: var(--color-text-primary, #18181b);
  border-color: var(--color-border-primary, #d4d4d8);
}
.btn-ghost {
  background: transparent;
  color: var(--color-text-secondary, #52525b);
  border-color: var(--color-border-secondary, transparent);
}
.btn-ghost:hover:not(:disabled) {
  background: var(--color-background-tertiary, rgba(127, 127, 127, 0.12));
  color: var(--color-text-primary, #18181b);
}
.btn-danger {
  background: rgba(239, 68, 68, 0.12);
  color: var(--color-text-danger, #dc2626);
  border-color: rgba(239, 68, 68, 0.3);
}
.btn-danger:hover:not(:disabled) {
  background: #dc2626;
  color: #ffffff;
}
.rt-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.rt-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding: 10px 12px;
  border-radius: 9px;
  background: var(--color-background-primary, #ffffff);
  border: 1px solid var(--color-border-primary, #e4e4e7);
}
.rt-row-selected {
  border-color: #f97316;
}
.rt-title {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.rt-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.badge {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
}
.badge-hw { background: rgba(249, 115, 22, 0.14); color: #ea580c; }
.badge-subtle { background: var(--color-background-tertiary, rgba(127,127,127,0.14)); color: var(--color-text-secondary, #52525b); }
.badge-ok { background: rgba(22, 163, 74, 0.14); color: #16a34a; }
.badge-warn { background: rgba(245, 158, 11, 0.16); color: #d97706; }
.badge-danger { background: rgba(239, 68, 68, 0.14); color: #dc2626; }
.selected-tag { font-size: 11px; font-weight: 600; color: #f97316; padding: 0 4px; }
.empty-state { padding: 14px 8px; text-align: center; }
.preset-group { display: flex; gap: 4px; flex-wrap: wrap; }
.code-editor {
  width: 100%;
  padding: 10px;
  border-radius: 8px;
  border: 1px solid var(--color-border-primary, #d4d4d8);
  background: var(--color-background-primary, #ffffff);
  color: var(--color-text-primary, #18181b);
  font-size: 12px;
  resize: vertical;
}
.console-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.exec-result {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding-top: 8px;
  border-top: 1px solid var(--color-border-secondary, #e4e4e7);
}
.exec-meta {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 11.5px;
  color: var(--color-text-secondary, #71717a);
}
.code-out {
  margin: 0;
  padding: 10px;
  border-radius: 8px;
  background: var(--color-background-tertiary, rgba(127, 127, 127, 0.1));
  color: var(--color-text-primary, #18181b);
  border: 1px solid var(--color-border-primary, #d4d4d8);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11.5px;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 260px;
  overflow: auto;
}
.code-out-err {
  border-color: rgba(239, 68, 68, 0.45);
  color: var(--color-text-danger, #ef4444);
}
@media (max-width: 520px) {
  .metrics-grid { grid-template-columns: 1fr; }
}
`;

const html = `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Colab GPU</title>
  <style>${css}</style>
</head>
<body>
  <div id="root"></div>
  <script>${jsCode}</script>
</body>
</html>`;

mkdirSync(dirname(outFile), { recursive: true });
writeFileSync(outFile, html, "utf-8");
console.log(`Built ${outFile} (${(Buffer.byteLength(html, "utf-8") / 1024).toFixed(1)} KiB)`);

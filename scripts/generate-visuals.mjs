#!/usr/bin/env node
/**
 * Generates publication-grade 2x Retina dark & light PNG visuals for Colony: One
 * (Cloudflight Coding Contest 2026 Level 4) in docs/assets/ using headless Chrome.
 *
 * Usage:
 *   node scripts/generate-visuals.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const OUT_DIR = path.join(REPO_ROOT, 'docs', 'assets');
const CACHE_DIR = path.join(os.tmpdir(), 'colony-visual-icons-cache');
const TMP_HTML = path.join(os.tmpdir(), `colony-visual-render-${process.pid}.html`);

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(CACHE_DIR, { recursive: true });

function findBrowser() {
  if (process.env.CHROME_BIN && fs.existsSync(process.env.CHROME_BIN)) return process.env.CHROME_BIN;
  const candidates = process.platform === 'win32'
    ? [
        'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
        'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
        'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
      ]
    : ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium'];
  for (const p of candidates) if (fs.existsSync(p)) return p;
  throw new Error('Could not find Chrome/Chromium/Edge binary. Set CHROME_BIN.');
}

function loadFontsCss() {
  const customPath = process.env.FONTS_CSS_PATH;
  if (customPath && fs.existsSync(customPath)) {
    return fs.readFileSync(customPath, 'utf8').replace(/url\(([^)]+)\)/g, (_m, rel) => {
      const clean = rel.replace(/^['"]|['"]$/g, '');
      const abs = path.resolve(path.dirname(customPath), clean);
      if (!fs.existsSync(abs)) return _m;
      return `url(data:font/woff2;base64,${fs.readFileSync(abs).toString('base64')})`;
    });
  }
  return `@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@400;500;600&family=Hanken+Grotesk:wght@500;600;700;800&display=swap');`;
}

const CHROME = findBrowser();
const FONTS_CSS = loadFontsCss();

// Cloudflight Coding Contest Minimalistic Matte Palette
const PALETTES = {
  light: {
    paper: '#F8F9FC',
    sheet: '#FFFFFF',
    subtle: '#EFF3FA',
    ink: '#0C2141',
    ink2: '#3B4D6B',
    muted: '#64748B',
    rule: '#DFE5F0',
    ruleStrong: '#CBD5E1',
    accent: '#0053FF',
    accentSoft: '#EBF2FF',
    accentBorder: '#93C5FD',
    yellow: '#D99B00',
    yellowBg: '#FEF9C3',
    indigo: '#4F46E5',
    green: '#059669',
    red: '#DC2626',
  },
  dark: {
    paper: '#111214',
    sheet: '#17191D',
    subtle: '#1D2026',
    ink: '#F4F4F0',
    ink2: '#B5B8C1',
    muted: '#828692',
    rule: '#262930',
    ruleStrong: '#383D47',
    accent: '#3B82F6',
    accentSoft: '#142038',
    accentBorder: '#284B8C',
    yellow: '#FDDD00',
    yellowBg: '#2B260A',
    indigo: '#818CF8',
    green: '#34D399',
    red: '#F87171',
  },
};

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// Official CCC emblem (vector paths from codingcontest.org/icons/favicon.svg)
function cccBadgeSvg(size = 52) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="${size}" height="${size}" style="display:inline-block;vertical-align:middle;flex-shrink:0;" role="img" aria-label="CCC">
  <rect width="256" height="256" rx="50" fill="#0C2141"/>
  <rect x="4" y="4" width="248" height="248" rx="46" fill="none" stroke="#0053FF" stroke-width="5" opacity="0.65"/>
  <g transform="translate(128 128) scale(1.4) translate(-128.8 -80.8)">
    <path fill="#FFFFFF" d="m47.68,80.88v-.15c0-14.82,11.1-26.97,26.82-26.97,9.68,0,15.49,3.35,20.49,8.12l-5.88,6.78c-4.25-3.87-8.64-6.41-14.67-6.41-9.83,0-17.13,8.12-17.13,18.33v.15c0,10.21,7.23,18.47,17.21,18.47,6.41,0,10.5-2.53,14.97-6.7l5.89,5.96c-5.44,5.66-11.4,9.24-21.16,9.24-15.27,0-26.52-11.84-26.52-26.82Z"/>
    <path fill="#FDDD00" d="m127.57,109.27c-16.02,0-28.1-12.21-28.1-28.39v-.15c0-16.27,12.21-28.54,28.39-28.54,11.11,0,17.13,4.32,21.56,8.55l-2.42,2.53c-4.12-3.94-9.29-7.58-19.14-7.58-14.19,0-24.89,10.76-24.89,25.04v.15c0,14.19,10.57,24.89,24.6,24.89,8.14,0,13.86-2.5,19.76-8.64l2.52,2.42c-6.54,6.81-13.2,9.71-22.28,9.71Zm.3-8.44c-10.57,0-18.84-8.83-18.84-20.1v-.15c0-11.19,8.25-19.96,18.77-19.96,7.34,0,12.28,3.65,15.76,6.82l-2.36,2.58c-4.54-4.14-8.54-5.91-13.4-5.91-8.71,0-15.27,7.07-15.27,16.46v.15c0,9.47,6.6,16.6,15.34,16.6,5.87,0,9.59-2.37,13.68-6.19l2.39,2.56c-4.58,4.28-9.07,7.13-16.07,7.13Z"/>
    <path fill="#FFFFFF" d="m154.73,80.88v-.15c0-14.82,11.1-26.97,26.82-26.97,9.68,0,15.49,3.35,20.49,8.12l-5.88,6.78c-4.25-3.87-8.64-6.41-14.67-6.41-9.83,0-17.13,8.12-17.13,18.33v.15c0,10.21,7.23,18.47,17.21,18.47,6.41,0,10.5-2.53,14.97-6.7l5.89,5.96c-5.44,5.66-11.4,9.24-21.16,9.24-15.27,0-26.52-11.84-26.52-26.82Z"/>
  </g>
</svg>`;
}

const BRAND_ICON_URLS = {
  pytorch: ['https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/pytorch/pytorch-original.svg'],
  python: ['https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/python/python-original.svg'],
  numpy: ['https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/numpy/numpy-original.svg'],
  linux: ['https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/linux/linux-original.svg'],
  onnx: ['https://raw.githubusercontent.com/simple-icons/simple-icons/develop/icons/onnx.svg'],
  nvidia: ['https://raw.githubusercontent.com/simple-icons/simple-icons/develop/icons/nvidia.svg'],
};

const BRAND_SVG_RAW = {};

async function ensureIcons() {
  for (const [key, urls] of Object.entries(BRAND_ICON_URLS)) {
    const fp = path.join(CACHE_DIR, `${key}.svg`);
    if (!fs.existsSync(fp)) {
      for (const u of urls) {
        try {
          const r = await fetch(u, { headers: { 'User-Agent': 'Mozilla/5.0' } });
          if (!r.ok) continue;
          const txt = await r.text();
          if (txt.includes('<svg')) { fs.writeFileSync(fp, txt, 'utf8'); break; }
        } catch {}
      }
    }
    if (fs.existsSync(fp)) BRAND_SVG_RAW[key] = fs.readFileSync(fp, 'utf8');
  }
}

function brandLogo(key, theme, size = 22) {
  if (key === 'ccc') return cccBadgeSvg(size);
  const raw = BRAND_SVG_RAW[key];
  if (!raw) return '';
  let svg = raw;
  if (key === 'onnx') svg = svg.replace(/<path\b/g, `<path fill="${theme === 'dark' ? '#60A5FA' : '#005CED'}"`);
  if (key === 'nvidia') svg = svg.replace(/<path\b/g, '<path fill="#76B900"');
  const uri = `data:image/svg+xml;base64,${Buffer.from(svg, 'utf8').toString('base64')}`;
  return `<img src="${uri}" width="${size}" height="${size}" style="display:inline-block;vertical-align:middle;object-fit:contain;flex-shrink:0;" alt=""/>`;
}

function pageShell(theme, width, height, bodyHtml) {
  const c = PALETTES[theme];
  return `<!doctype html><html><head><meta charset="utf-8"/><style>
${FONTS_CSS}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { width: ${width}px; height: ${height}px; overflow: hidden; background: transparent; font-family: 'Geist', 'Hanken Grotesk', -apple-system, sans-serif; color: ${c.ink}; -webkit-font-smoothing: antialiased; }
.canvas { width: ${width}px; height: ${height}px; background: ${c.paper}; border: 1px solid ${c.rule}; border-radius: 16px; padding: 38px 42px 34px; display: flex; flex-direction: column; }
.h1 { font-family: 'Hanken Grotesk', 'Geist', sans-serif; font-size: 29px; font-weight: 700; letter-spacing: -0.035em; line-height: 1.15; color: ${c.ink}; }
.sub { margin-top: 8px; font-size: 13.5px; color: ${c.muted}; line-height: 1.4; }
.rule { height: 1px; background: ${c.rule}; width: 100%; }
.mono { font-family: 'Geist Mono', monospace; font-variant-numeric: tabular-nums; }
.num { font-family: 'Hanken Grotesk', 'Geist', sans-serif; font-variant-numeric: tabular-nums; }
.accent { color: ${c.accent}; }
</style></head><body><div class="canvas">${bodyHtml}</div></body></html>`;
}

function renderPng(html, outFile, width, height) {
  fs.writeFileSync(TMP_HTML, html, 'utf8');
  execFileSync(CHROME, [
    '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
    '--force-device-scale-factor=2', `--window-size=${width},${height}`,
    `--screenshot=${outFile}`, 'file:///' + TMP_HTML.replace(/\\/g, '/'),
  ], { stdio: 'pipe' });
}

// 1. HERO BANNER (1200x610 @2x)
function buildHero(theme) {
  const c = PALETTES[theme];
  const tile = (icon, name, sub, hl = false) => `
    <div style="display:flex;align-items:center;gap:12px;padding:12px 13px;border-radius:11px;background:${hl ? c.accentSoft : c.sheet};border:1px solid ${hl ? c.accentBorder : c.ruleStrong};min-width:0;">
      ${brandLogo(icon, theme, 34)}
      <div style="min-width:0;">
        <div style="font-size:13.5px;font-weight:700;color:${hl ? c.accent : c.ink};white-space:nowrap;">${esc(name)}</div>
        <div style="font-size:10.5px;color:${c.muted};margin-top:2px;white-space:nowrap;">${esc(sub)}</div>
      </div>
    </div>`;

  const kpi = (big, title, sub, color = c.accent) => `
    <div style="background:${c.sheet};border:1px solid ${c.ruleStrong};border-radius:12px;padding:16px 17px;min-width:0;">
      <div class="num" style="font-size:30px;font-weight:700;letter-spacing:-0.04em;color:${color};line-height:1.05;white-space:nowrap;">${esc(big)}</div>
      <div style="font-size:13px;font-weight:700;color:${c.ink};margin-top:8px;white-space:nowrap;">${esc(title)}</div>
      <div class="mono" style="font-size:10.3px;color:${c.muted};margin-top:4px;white-space:nowrap;">${esc(sub)}</div>
    </div>`;

  const body = `
  <div style="display:flex;flex-direction:column;justify-content:space-between;flex:1;">
    <div style="display:flex;align-items:center;justify-content:space-between;">
      <div style="display:flex;align-items:center;gap:14px;">
        ${cccBadgeSvg(52)}
        <span style="font-family:'Hanken Grotesk','Geist',sans-serif;font-size:40px;font-weight:800;letter-spacing:-0.04em;color:${c.ink};line-height:1;">Colony<span class="accent">:</span> One</span>
        <span class="mono" style="font-size:12px;font-weight:700;color:${c.accent};background:${c.accentSoft};border:1px solid ${c.accentBorder};border-radius:6px;padding:4px 9px;">CCC 2026 · Level 4</span>
      </div>
      <div style="display:flex;align-items:center;gap:10px;font-size:13px;color:${c.muted};">
        <span style="color:${c.ink2};font-weight:700;">1st in Cluj · 7th Worldwide</span>
        <span>&middot;</span>
        <span>PyTorch → ONNX</span>
        <span>&middot;</span>
        <span>&le; 5 MiB Contract</span>
      </div>
    </div>

    <div style="margin-top:24px;">
      <div style="font-family:'Hanken Grotesk','Geist',sans-serif;font-size:54px;font-weight:700;letter-spacing:-0.045em;line-height:1.06;color:${c.ink};">
        Self-play RL &amp; exact in-graph tactics.<br/>Packed into one <span class="accent">&le; 5 MiB ONNX</span> model.
      </div>
      <div style="margin-top:14px;font-size:17px;color:${c.ink2};line-height:1.45;max-width:1080px;">
        In Cloudflight Coding Contest 2026 Level 4, every team submits one ONNX evaluator to a fixed 100-simulation PUCT referee search. We evolved a 12-generation SE-ResNet with Net2Net widening and brute-force-verified exact tactical proofs compiled directly into the graph.
      </div>
    </div>

    <div style="margin-top:22px;display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:11px;">
      ${tile('pytorch', 'PyTorch', 'SE-ResNet & RL')}
      ${tile('onnx', 'ONNX <= 5 MiB', 'Exact In-Graph Rules', true)}
      ${tile('python', 'Python 3.11+', 'Async Actor / Learner')}
      ${tile('numpy', '8x Dihedral', '0 Symmetry Errors')}
      ${tile('nvidia', 'GPU + RunPod', 'RTX 5050 & PRO 6000')}
      ${tile('linux', 'Linux Gate', '400 Paired Games')}
    </div>

    <div style="margin-top:20px;padding-top:18px;border-top:1px solid ${c.rule};display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;">
      ${kpi('1st / 7th', 'Cloudflight CCC 2026', '1st in Cluj · 7th worldwide')}
      ${kpi('97.0%', 'First neural breakthrough', 'gen01: 388 / 400 vs tactical-v2')}
      ${kpi('69.25%', 'Final gen12 upload', '400 paired games vs gen09', c.green)}
      ${kpi('0 violations', 'Brute-force verified rules', 'R1+R2 & 44,352 bare-Kernel states')}
    </div>
  </div>`;
  return pageShell(theme, 1200, 610, body);
}

// 2. PIPELINE & NETWORK ARCHITECTURE (1200x570 @2x)
function buildPipeline(theme) {
  const c = PALETTES[theme];
  const card = (title, l1, l2, hl = false, icons = []) => `
    <div style="background:${hl ? c.accentSoft : c.sheet};border:${hl ? `1.5px solid ${c.accent}` : `1px solid ${c.ruleStrong}`};border-radius:10px;padding:11px 14px;">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
        <div style="font-size:12.5px;font-weight:700;color:${hl ? c.accent : c.ink};">${esc(title)}</div>
        ${icons.length ? `<div style="display:flex;align-items:center;gap:6px;">${icons.map((ic) => brandLogo(ic, theme, 18)).join('')}</div>` : ''}
      </div>
      <div style="font-size:11px;color:${c.ink2};margin-top:3px;">${esc(l1)}</div>
      <div style="font-size:10.5px;color:${c.muted};margin-top:2px;">${esc(l2)}</div>
    </div>`;

  const body = `
  <div class="h1">Distributed self-play. Exact tactics compiled inside ONNX.</div>
  <div class="sub">Continuous actor-learner RL under the exact 100-sim referee MCTS, gated by 400-game paired matches and strict Linux contract validation</div>
  <div class="rule" style="margin:18px 0 18px;"></div>

  <div style="display:grid;grid-template-columns:266px 34px 1fr 34px 270px;align-items:center;flex:1;">
    <div style="display:flex;flex-direction:column;gap:9px;">
      <div style="font-size:10.5px;font-weight:700;letter-spacing:0.05em;color:${c.muted};margin-bottom:2px;">SELF-PLAY &amp; DATA ENGINE</div>
      ${card('Fixed Referee MCTS', '100 PUCT sims · c_puct = 1.5', 'Playout-cap randomization (250–400)', false, ['python'])}
      ${card('Hard-State Restarts', '20–35% from high |z - Q| & |q| < 0.2', '800-sim Reanalyse on live site games', false, ['numpy'])}
      ${card('Multi-Tier Compute', '32-thread PC + 16-vCPU VPS', '~160 pos/s · 6–8 min train+gate loop', false, ['nvidia', 'linux'])}
    </div>

    <svg width="34" height="270" viewBox="0 0 34 270">
      <line x1="2" y1="45" x2="27" y2="112" stroke="${c.ink2}" stroke-width="1.4"/>
      <line x1="2" y1="135" x2="27" y2="135" stroke="${c.ink2}" stroke-width="1.4"/>
      <line x1="2" y1="225" x2="27" y2="158" stroke="${c.ink2}" stroke-width="1.4"/>
      <polygon points="24,131 32,135 24,139" fill="${c.ink2}"/>
    </svg>

    <div style="display:flex;flex-direction:column;">
      <div style="font-size:10.5px;font-weight:700;letter-spacing:0.05em;color:${c.accent};margin-bottom:8px;">SE-RESNET EVALUATOR &middot; PYTORCH &rarr; ONNX &le; 5 MiB</div>
      <div style="background:${c.sheet};border:1.6px solid ${c.accent};border-radius:12px;padding:16px 18px;">
        <div style="display:flex;align-items:center;justify-content:space-between;">
          <div style="display:flex;align-items:center;gap:9px;">
            ${cccBadgeSvg(24)}
            <span style="font-family:'Hanken Grotesk','Geist',sans-serif;font-size:15.5px;font-weight:700;color:${c.ink};">net.py + In-Graph Tactical Proofs</span>
          </div>
          <div style="display:flex;align-items:center;gap:7px;">
            ${brandLogo('pytorch', theme, 20)}
            ${brandLogo('onnx', theme, 20)}
          </div>
        </div>
        <div style="font-size:11px;color:${c.muted};margin-top:3px;">Input (B, 16, 8, 8) &rarr; 4,096 move logits + side-to-move value in [-1, 1]</div>
        <div class="rule" style="margin:12px 0;"></div>

        <div style="display:flex;flex-direction:column;gap:11px;">
          <div>
            <div style="font-size:12px;font-weight:700;color:${c.accent};"><span class="mono" style="margin-right:8px;">01</span>33 Exact In-Graph Feature Planes</div>
            <div style="font-size:10.8px;color:${c.muted};margin-top:2px;padding-left:24px;">16 raw board channels + 17 fixed shift-matrix planes for exact rays &amp; piece attacks</div>
          </div>
          <div>
            <div style="font-size:12px;font-weight:700;color:${c.accent};"><span class="mono" style="margin-right:8px;">02</span>Net2Net Widened SE-ResNet (48&times;5 &rarr; 80&times;6)</div>
            <div style="font-size:10.8px;color:${c.muted};margin-top:2px;padding-left:24px;">Function-preserving widening (6e-6 max diff) · Soft-Z targets (0.8&middot;z + 0.2&middot;root-Q)</div>
          </div>
          <div>
            <div style="font-size:12px;font-weight:700;color:${c.accent};"><span class="mono" style="margin-right:8px;">03</span>Bilinear Policy Head + Stripped Aux Heads</div>
            <div style="font-size:10.8px;color:${c.muted};margin-top:2px;padding-left:24px;">from &times; to 4,096 logits · root-Q &amp; game-length heads stripped at ONNX export</div>
          </div>
          <div>
            <div style="font-size:12px;font-weight:700;color:${c.accent};"><span class="mono" style="margin-right:8px;">04</span>Brute-Force-Verified Tactical Overrides</div>
            <div style="font-size:10.8px;color:${c.muted};margin-top:2px;padding-left:24px;">R1+R2 forced wins (2,041/2,044 in ONNX) + exhaustive 44,352-state bare-Kernel solver</div>
          </div>
        </div>
      </div>
    </div>

    <svg width="34" height="270" viewBox="0 0 34 270">
      <line x1="2" y1="112" x2="27" y2="48" stroke="${c.accent}" stroke-width="1.5"/>
      <line x1="2" y1="135" x2="27" y2="135" stroke="${c.accent}" stroke-width="1.5"/>
      <line x1="2" y1="158" x2="27" y2="222" stroke="${c.accent}" stroke-width="1.5"/>
      <polygon points="24,131 32,135 24,139" fill="${c.accent}"/>
    </svg>

    <div style="display:flex;flex-direction:column;gap:12px;">
      <div style="font-size:10.5px;font-weight:700;letter-spacing:0.05em;color:${c.muted};margin-bottom:2px;">GATING &amp; SUBMISSION</div>
      ${card('400-Game Paired Arena', 'Each seed played as Cyan & Magenta', 'Strict >= 52% promotion gate', false, ['python'])}
      ${card('Linux Contract Validator', '<= 5 MiB · allow-listed ONNX ops', '<= 2 s check · <= 15 s CPU / match', false, ['linux'])}
      ${card('Final Upload: gen12', '69.25% vs gen09 · 62.75% vs gen10', 'SHA-256 pinned in release/gen12/', true, ['ccc', 'onnx'])}
    </div>
  </div>`;
  return pageShell(theme, 1200, 570, body);
}

// 3. LINEAGE & LIVE DIAGNOSTICS CHARTS (1200x520 @2x — Clean Linear Scales)
function buildCharts(theme) {
  const c = PALETTES[theme];
  const gens = [
    { label: 'g01', pct: 97.0, kind: '48' },
    { label: 'g02', pct: 77.5, kind: '48' },
    { label: 'g03', pct: 74.0, kind: '48' },
    { label: 'g04', pct: 59.75, kind: '48' },
    { label: 'g05', pct: 70.0, kind: '48' },
    { label: 'g06', pct: 74.25, kind: '48' },
    { label: 'g07', pct: 60.25, kind: '48' },
    { label: '80×6', pct: 56.0, kind: '80' },
    { label: 'g09', pct: 75.25, kind: '80' },
    { label: 'g10', pct: 52.25, kind: '80' },
    { label: 'g11', pct: 51.5, kind: 'rej' },
    { label: 'g12*', pct: 62.75, kind: 'fin' },
  ];

  // Linear y from 40% to 100% mapped to height 210px (y=24..234)
  const yPct = (p) => Math.round(234 - ((p - 40) / 60) * 210);
  const leftBars = gens.map((g, i) => {
    const x = 48 + i * 41;
    const y = yPct(g.pct);
    const h = 234 - y;
    const fill = g.kind === '48' ? c.accent : g.kind === '80' ? c.indigo : g.kind === 'fin' ? c.green : 'transparent';
    const stroke = g.kind === 'rej' ? `stroke="${c.red}" stroke-width="1.5" stroke-dasharray="3 2"` : '';
    const txtColor = g.kind === 'fin' ? c.green : g.kind === 'rej' ? c.red : c.muted;
    return `
      <rect x="${x}" y="${y}" width="26" height="${h}" rx="4" fill="${fill}" ${stroke} opacity="${g.kind === '48' ? '0.92' : '1'}"/>
      <text x="${x + 13}" y="${y - 6}" text-anchor="middle" fill="${txtColor}" font-family="Geist Mono, monospace" font-size="9.5" font-weight="${g.kind === 'fin' || g.kind === 'rej' ? '700' : '500'}">${g.pct === 51.5 ? '51.5' : Math.round(g.pct)}</text>
      <text x="${x + 13}" y="251" text-anchor="middle" fill="${g.kind === 'fin' ? c.green : g.kind === 'rej' ? c.red : c.ink2}" font-family="Geist Mono, monospace" font-size="9.5" font-weight="${g.kind === 'fin' ? '700' : '500'}">${g.label}</text>`;
  }).join('');

  const mseModels = [
    { name: 'gen07', r1: 0.82, r2: 0.35, r3: 0.78 },
    { name: 'gen09', r1: 0.76, r2: 0.40, r3: 0.95 },
    { name: 'gen10', r1: 0.77, r2: 0.38, r3: 1.33 },
    { name: 'gen12', r1: 0.74, r2: 0.33, r3: 1.40, hl: true },
    { name: 'E5', r1: 0.76, r2: 0.34, r3: 0.71, bestLate: true },
  ];
  const yMse = (v) => Math.round(234 - (v / 1.6) * 210);
  const rightBars = mseModels.map((m, i) => {
    const gx = 56 + i * 94;
    const h1 = 234 - yMse(m.r1);
    const h2 = 234 - yMse(m.r2);
    const h3 = 234 - yMse(m.r3);
    return `
      <rect x="${gx}" y="${yMse(m.r1)}" width="18" height="${h1}" rx="3" fill="${c.accent}" opacity="0.88"/>
      <rect x="${gx + 21}" y="${yMse(m.r2)}" width="18" height="${h2}" rx="3" fill="${c.green}" opacity="0.9"/>
      <rect x="${gx + 42}" y="${yMse(m.r3)}" width="18" height="${h3}" rx="3" fill="${c.red}" opacity="0.9"/>
      ${m.hl ? `<text x="${gx + 51}" y="${yMse(m.r3) - 6}" text-anchor="middle" fill="${c.red}" font-family="Geist Mono, monospace" font-size="10" font-weight="700">1.40</text>` : ''}
      ${m.bestLate ? `<text x="${gx + 51}" y="${yMse(m.r3) - 6}" text-anchor="middle" fill="${c.green}" font-family="Geist Mono, monospace" font-size="10" font-weight="700">0.71</text>` : ''}
      <text x="${gx + 30}" y="251" text-anchor="middle" fill="${m.hl ? c.ink : c.ink2}" font-family="Geist Mono, monospace" font-size="10.5" font-weight="${m.hl ? '700' : '500'}">${m.name}</text>`;
  }).join('');

  const body = `
  <div class="h1">12-generation arena progression &amp; live tournament calibration.</div>
  <div class="sub">Every promotion gated by 400 paired games under the exact 100-sim referee MCTS · honest Round 17+ value drift measured on 28 real ladder games</div>
  <div class="rule" style="margin:18px 0 18px;"></div>

  <div style="display:grid;grid-template-columns:1fr 1px 1fr;gap:24px;flex:1;align-items:stretch;">
    <!-- Left Chart -->
    <div style="display:flex;flex-direction:column;justify-content:space-between;">
      <div>
        <div style="font-size:14px;font-weight:700;color:${c.ink};">Paired Arena Gate Win Rate (vs Predecessor)</div>
        <div class="mono" style="font-size:11px;color:${c.muted};margin-top:3px;">Linear 40&ndash;100% scale &middot; promote &ge; 52% &middot; gen11 rejected at 51.5%</div>
      </div>
      <svg width="540" height="266" viewBox="0 0 540 266" style="display:block;margin-top:8px;">
        ${[100, 80, 60, 40].map((v) => `
          <line x1="40" y1="${yPct(v)}" x2="536" y2="${yPct(v)}" stroke="${v === 40 ? c.ruleStrong : c.rule}" stroke-width="1"/>
          <text x="34" y="${yPct(v) + 3.5}" text-anchor="end" fill="${c.muted}" font-family="Geist Mono, monospace" font-size="9.5">${v}%</text>
        `).join('')}
        <line x1="40" y1="${yPct(52)}" x2="536" y2="${yPct(52)}" stroke="${c.yellow}" stroke-width="1.4" stroke-dasharray="4 3"/>
        <text x="34" y="${yPct(52) + 3.5}" text-anchor="end" fill="${c.yellow}" font-family="Geist Mono, monospace" font-size="9.5" font-weight="700">52%</text>
        ${leftBars}
      </svg>
      <div style="display:flex;align-items:center;gap:16px;font-size:11px;color:${c.muted};margin-top:4px;">
        <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:2px;background:${c.accent};"></span>48ch&times;5</span>
        <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:2px;background:${c.indigo};"></span>80ch&times;6 (Net2Net)</span>
        <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:2px;background:${c.green};"></span>gen12 final (69.25% vs gen09)</span>
      </div>
    </div>

    <div style="background:${c.rule};"></div>

    <!-- Right Chart -->
    <div style="display:flex;flex-direction:column;justify-content:space-between;">
      <div>
        <div style="font-size:14px;font-weight:700;color:${c.ink};">Live Tournament Value Error by Phase (MSE &darr;)</div>
        <div class="mono" style="font-size:11px;color:${c.muted};margin-top:3px;">28 complete live games &middot; lower is better &middot; Round 17+ endgame drift</div>
      </div>
      <svg width="530" height="266" viewBox="0 0 530 266" style="display:block;margin-top:8px;">
        ${[1.6, 1.2, 0.8, 0.4, 0.0].map((v) => `
          <line x1="42" y1="${yMse(v)}" x2="520" y2="${yMse(v)}" stroke="${v === 0 ? c.ruleStrong : c.rule}" stroke-width="1"/>
          <text x="34" y="${yMse(v) + 3.5}" text-anchor="end" fill="${c.muted}" font-family="Geist Mono, monospace" font-size="9.5">${v.toFixed(1)}</text>
        `).join('')}
        ${rightBars}
      </svg>
      <div style="display:flex;align-items:center;gap:16px;font-size:11px;color:${c.muted};margin-top:4px;">
        <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:2px;background:${c.accent};"></span>Rounds 1&ndash;8</span>
        <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:2px;background:${c.green};"></span>Rounds 9&ndash;16</span>
        <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:2px;background:${c.red};"></span>Rounds 17+ (late game)</span>
      </div>
    </div>
  </div>`;
  return pageShell(theme, 1200, 520, body);
}

await ensureIcons();
for (const theme of ['dark', 'light']) {
  renderPng(buildHero(theme), path.join(OUT_DIR, `hero-banner-${theme}.png`), 1200, 610);
  renderPng(buildPipeline(theme), path.join(OUT_DIR, `pipeline-${theme}.png`), 1200, 570);
  renderPng(buildCharts(theme), path.join(OUT_DIR, `lineage-and-diagnostics-${theme}.png`), 1200, 520);
  console.log(`Generated Colony: One ${theme} visuals`);
}
if (fs.existsSync(TMP_HTML)) fs.unlinkSync(TMP_HTML);

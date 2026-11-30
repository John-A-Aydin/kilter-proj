// The attention widget on experiments.html: how the website's model reads a climb.
// experiments-page.mjs embeds results/attention_climb/<climb>.json (experiments/attention_climb.py) for
// each climb as a chart of kind "attention"; experiments.mjs calls renderAttention for
// <figure data-chart="attention-climb">. With more than one climb, a control switches between them.
//
// The heatmap is one layer and head (or their mean): row i is the token just read, and its cells are
// how much it attends to each earlier token. The board shows the same row on the climb: the hold just
// read is ringed, and every hold it attends to gets a line and a halo sized by the weight. The grid
// below is every layer and head at once, for picking one. Click or use the arrow keys to move.
import { caption, hideTip, html, responsive, segmented, showTip, svg, tipRow } from './probes.mjs';

// The climb tool's role colors (board-config.mjs), for the dark board and the token chips.
const ROLE_COLORS = { hand: '#4DF5FD', foot: '#FFAA00', start: '#00FF00', finish: '#FF00FF' };
const ROLE_SHORT = { hand: 'H', foot: 'F', start: 'S', finish: 'T' };
const MODES = [['scratch', 'From nothing'], ['starts', 'Starts given'], ['starts_feet', 'Starts + feet given']];
const MEAN = 'mean';
// Darker means more attention. The square root keeps small weights visible next to large ones.
const shade = weight => `color-mix(in oklab, var(--probe-learned) ${Math.round(Math.sqrt(weight) * 100)}%, var(--probe-cell))`;

// A probability as a percentage: one decimal, or one significant digit below 0.1%, so 0.0002 reads 0.02%, not 0.0%.
export const percent = p => `${p >= 0.001 || p === 0 ? (p * 100).toFixed(1) : (p * 100).toPrecision(1)}%`;
const tokenName = token => token.kind === 'hold' ? `${token.role} ${token.hold}` : token.kind;
const tokenShort = token => token.kind === 'hold' ? `${ROLE_SHORT[token.role]} ${token.hold}` : token.kind;
const roleColor = token => token.kind === 'hold' ? ROLE_COLORS[token.role] : 'var(--probe-control)';

// Weights of one layer and head as a full square matrix; MEAN averages over layers, heads or both.
function matrix(mode, layer, head) {
  const layers = layer === MEAN ? mode.attention.map((_, i) => i) : [layer];
  const n = mode.tokens.length, out = Array.from({ length: n }, () => new Array(n).fill(0));
  let count = 0;
  for (const l of layers) {
    const heads = head === MEAN ? mode.attention[l].map((_, i) => i) : [head];
    for (const h of heads) {
      count++;
      mode.attention[l][h].forEach((row, q) => row.forEach((w, k) => { out[q][k] += w; }));
    }
  }
  return out.map(row => row.map(w => w / count));
}

// Why the model has not trained on this climb, or that it has.
function provenance(climb) {
  if (climb.split === 'new') {
    const day = new Date(climb.created).toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' });
    return `This climb was set on ${day}, after the catalogue the model was trained on, so the model has never seen it.`;
  }
  if (climb.split === 'train') return 'This climb is in the training split, so the model trained on it.';
  return `This climb is in the ${climb.split} split, so the model never trained on it.`;
}

export function renderAttention(figure, spec) {
  const { model } = spec;
  const state = { climb: 0, mode: 'scratch', layer: 0, head: 1, query: null };
  const current = () => spec.climbs[state.climb];
  figure.classList.add('probe-figure', 'attention-figure');
  figure.replaceChildren();
  caption(figure, '', '');
  const [captionTitle, captionText] = figure.querySelector('figcaption').children;
  const mode = () => current().modes[state.mode];
  const layerOptions = [...Array(model.layers).keys()].map(l => [l, `${l + 1}`]).concat([[MEAN, 'All']]);
  const headOptions = [...Array(model.heads).keys()].map(h => [h, `${h + 1}`]).concat([[MEAN, 'Mean']]);
  const controls = html('div', { class: 'probe-controls' });
  const climbControl = segmented('Climb', spec.climbs.map(({ climb }, i) => [i, climb.name]), state.climb, value => {
    state.climb = Number(value);
    state.query = null;
    drawClimb();
    draw();
  });
  if (spec.climbs.length > 1) controls.append(climbControl);
  const modeControl = segmented('Climb given', MODES, state.mode, value => { state.mode = value; state.query = null; draw(); });
  const layerControl = segmented('Layer', layerOptions, state.layer, value => { state.layer = value; draw(); });
  const headControl = segmented('Head', headOptions, state.head, value => { state.head = value; draw(); });
  controls.append(modeControl, layerControl, headControl);
  const layout = html('div', { class: 'attention-layout' });
  const heatCard = html('div', { class: 'attention-heat' });
  const heatPlot = html('div', { class: 'probe-plot' });
  heatCard.append(heatPlot);
  const boardCard = html('div', { class: 'probe-board attention-board' });
  const boardHead = html('div', { class: 'probe-board-head' });
  const boardTitle = html('strong'), boardNote = html('span');
  boardHead.append(boardTitle, boardNote);
  const board = svg('svg', { viewBox: '0 0 1080 1170', role: 'img' });
  svg('rect', { width: 1080, height: 1170, fill: 'var(--probe-board)' }, board);
  // Halos sit under the holds so they never hide a hold's color; lines and the ring of the hold just read go on top.
  const haloLayer = svg('g', {}, board), holdLayer = svg('g', {}, board), ringLayer = svg('g', {}, board);
  const lineLayer = svg('g', {}, board), markLayer = svg('g', {}, board);
  const byId = new Map(spec.board.map(hold => [hold.id, hold]));
  const paths = spec.board.map(hold => {
    const path = svg('path', { d: hold.d, class: 'probe-hold' }, holdLayer);
    path.addEventListener('click', () => {
      const index = mode().tokens.findIndex(t => t.hold === hold.id);
      if (index >= 0) select(index);
    });
    return path;
  });
  // The parts that belong to the climb shown: caption, hold colors and rings.
  function drawClimb() {
    const { climb } = current();
    captionTitle.textContent = `How the model reads ${climb.name}, ${climb.angle}°, ${climb.grade}`;
    captionText.textContent = `Attention in ${model.name} (seed ${model.seed}), the model this website runs: ${model.layers} layers of ${model.heads} heads. `
      + `${provenance(climb)} Each row is the token just read; `
      + 'its cells are how much it looks at each earlier token before predicting the next one. Click a row, a hold or a head, or use the arrow keys.';
    board.setAttribute('aria-label', `${climb.name} on the board, with the selected token's attention`);
    const climbHolds = new Map(climb.holds.map(h => [h.hold, h.role]));
    ringLayer.replaceChildren();
    spec.board.forEach((hold, i) => {
      const role = climbHolds.get(hold.id);
      paths[i].style.fill = role ? ROLE_COLORS[role] : 'var(--probe-idle)';
      paths[i].classList.toggle('attention-climb-hold', Boolean(role));
      // A ring in the role's color, as the climb tool and the Kilter app mark a climb's holds.
      if (role) svg('circle', { cx: hold.cx, cy: hold.cy, r: 30, class: 'attention-role-ring', stroke: ROLE_COLORS[role] }, ringLayer);
    });
  }
  const specials = html('div', { class: 'attention-specials' });
  const prediction = html('div', { class: 'attention-prediction' });
  boardCard.append(boardHead, board, specials);
  layout.append(heatCard, boardCard);
  const overviewTitle = html('div', { class: 'attention-overview-title' });
  const overview = html('div', { class: 'attention-overview', role: 'group', 'aria-label': 'Every layer and head; click one to show it' });
  const legend = html('div', { class: 'probe-legend' });
  for (const role of ['start', 'hand', 'finish', 'foot']) {
    const key = html('span', { class: 'probe-key' });
    const swatch = html('i');
    swatch.style.background = ROLE_COLORS[role];
    key.append(swatch, document.createTextNode(`${role[0].toUpperCase()}${role.slice(1)}${role === 'finish' ? ' (T)' : ''}`));
    legend.append(key);
  }
  legend.append(html('span', { class: 'probe-note' }, 'Underlined tokens are given; the model only predicts after SEP.'));
  figure.append(controls, legend, layout, prediction, overviewTitle, overview);

  // Default row: the last hand hold, whose next token is the finish.
  const defaultQuery = () => {
    const tokens = mode().tokens;
    const hands = tokens.map((t, i) => [t, i]).filter(([t]) => t.role === 'hand' && !t.given);
    return hands.length ? hands.at(-1)[1] : tokens.length - 1;
  };
  function select(index) {
    state.query = Math.max(0, Math.min(mode().tokens.length - 1, index));
    draw();
  }
  function syncSegment(control, value) {
    for (const button of control.querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.dataset.value === String(value)));
  }

  let width = 0;
  function drawHeat(weights) {
    if (!width) return;
    heatPlot.replaceChildren();
    const tokens = mode().tokens, n = tokens.length;
    const label = Math.min(92, Math.max(64, width * 0.2)), top = 56;
    const cell = Math.min(34, (width - label - 4) / n);
    const size = cell * n, height = top + size + 4;
    const root = svg('svg', { viewBox: `0 0 ${label + size + 4} ${height}`, width: label + size + 4, height, tabindex: 0, role: 'img',
      class: 'attention-heatmap', 'aria-label': 'Attention matrix: rows are the token just read, columns the tokens it attends to. Arrow keys move the selected row.' }, heatPlot);
    const sep = tokens.findIndex(t => t.kind === 'SEP');
    tokens.forEach((token, i) => {
      const y = top + i * cell, x = label + i * cell;
      // Row and column labels, with a role chip; given tokens are underlined.
      const rowLabel = svg('g', { class: `attention-label${i === state.query ? ' selected' : ''}` }, root);
      svg('rect', { x: 2, y: y + cell / 2 - 4, width: 8, height: 8, rx: 2, fill: roleColor(token), stroke: 'var(--probe-ink-2)', 'stroke-width': 0.6 }, rowLabel);
      svg('text', { x: 14, y: y + cell / 2 + 4, class: `probe-row-label${token.given ? ' given' : ''}` }, rowLabel).textContent = tokenShort(token);
      rowLabel.addEventListener('click', () => select(i));
      const column = svg('text', { x: 0, y: 0, class: `probe-tick${token.given ? ' given' : ''}`,
        transform: `translate(${x + cell / 2 + 3},${top - 6}) rotate(-60)` }, root);
      column.textContent = tokenShort(token);
      for (let k = 0; k <= i; k++) {
        const weight = weights[i][k];
        const rect = svg('rect', { x: label + k * cell + 0.5, y: y + 0.5, width: cell - 1, height: cell - 1, rx: 2, fill: shade(weight),
          class: 'attention-cell' }, root);
        rect.addEventListener('pointermove', event => showTip(event, `<strong>${tokenName(token)} → ${tokenName(tokens[k])}</strong>`
          + tipRow('Attention weight', weight.toFixed(3)) + `<em>Row: the token just read. Column: an earlier token. Click to show this row on the board.</em>`));
        rect.addEventListener('pointerleave', hideTip);
        rect.addEventListener('click', () => select(i));
      }
    });
    if (sep > 0) svg('line', { class: 'attention-sep', x1: label, x2: label + size, y1: top + (sep + 0.5) * cell, y2: top + (sep + 0.5) * cell }, root);
    svg('rect', { class: 'attention-row', x: label - 1, y: top + state.query * cell, width: (state.query + 1) * cell + 2, height: cell }, root);
    root.addEventListener('keydown', event => {
      const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
      if (!step) return;
      event.preventDefault();
      select(state.query + step);
      heatPlot.querySelector('svg')?.focus();
    });
  }

  function drawBoard(weights) {
    const tokens = mode().tokens, row = weights[state.query], query = tokens[state.query];
    lineLayer.replaceChildren();
    markLayer.replaceChildren();
    haloLayer.replaceChildren();
    const from = query.kind === 'hold' ? byId.get(query.hold) : null;
    // Strongest last, so it draws on top.
    const keys = row.map((weight, k) => [weight, k]).filter(([, k]) => tokens[k].kind === 'hold').sort((a, b) => a[0] - b[0]);
    for (const [weight, k] of keys) {
      const hold = byId.get(tokens[k].hold);
      if (from && k !== state.query && weight >= 0.02) {
        svg('line', { x1: from.cx, y1: from.cy, x2: hold.cx, y2: hold.cy, class: 'attention-line',
          'stroke-width': 3 + 22 * weight, 'stroke-opacity': 0.3 + 0.7 * Math.min(1, weight * 2) }, lineLayer);
      }
      svg('circle', { cx: hold.cx, cy: hold.cy, r: 18 + 70 * Math.sqrt(weight), class: 'attention-halo', 'fill-opacity': 0.15 + 0.6 * Math.sqrt(weight) }, haloLayer);
    }
    if (from) svg('circle', { cx: from.cx, cy: from.cy, r: 34, class: 'attention-query' }, markLayer);
    boardTitle.textContent = `Reading ${tokenName(query)}`;
    boardNote.textContent = query.given ? 'given' : (state.query < tokens.findIndex(t => t.kind === 'SEP') ? '' : 'placed by the model');
    const special = row.map((weight, k) => [weight, tokens[k]]).filter(([, t]) => t.kind !== 'hold');
    specials.replaceChildren(html('span', {}, 'Not on the board:'),
      ...special.map(([weight, token]) => html('span', { class: 'attention-special' }, `${token.kind} ${weight.toFixed(2)}`)));
  }

  function drawPrediction() {
    const predicted = mode().predictions[state.query], token = mode().tokens[state.query];
    if (!predicted) {
      prediction.innerHTML = `After <strong>${tokenName(token)}</strong> the model predicts nothing: everything up to SEP is given.`;
      return;
    }
    const top = predicted.top.map(t => `${tokenName(t)} ${percent(t.p)}`).join(', ');
    prediction.innerHTML = `After reading <strong>${tokenName(token)}</strong>, the real next token is <strong>${tokenName(predicted.next)}</strong>, `
      + `which the model gives <strong>${percent(predicted.p_next)}</strong> with the decoding rules. Its three likeliest: ${top}.`;
  }

  function drawOverview() {
    overview.replaceChildren();
    overviewTitle.innerHTML = `<strong>Every layer and head</strong><span>${MODES.find(([m]) => m === state.mode)[1].toLowerCase()}; click one</span>`;
    const tokens = mode().tokens, n = tokens.length, cell = 4;
    overview.append(html('span', { class: 'corner' }, ''));
    for (let h = 0; h < model.heads; h++) overview.append(html('span', { class: 'col' }, `Head ${h + 1}`));
    for (let l = 0; l < model.layers; l++) {
      overview.append(html('span', { class: 'row' }, `Layer ${l + 1}`));
      for (let h = 0; h < model.heads; h++) {
        const weights = matrix(mode(), l, h);
        const selected = (state.layer === l || state.layer === MEAN) && (state.head === h || state.head === MEAN);
        const button = html('button', { type: 'button', class: `attention-thumb${selected ? ' selected' : ''}`,
          'aria-pressed': String(state.layer === l && state.head === h), 'aria-label': `Layer ${l + 1}, head ${h + 1}` });
        const thumb = svg('svg', { viewBox: `0 0 ${n * cell} ${n * cell}`, 'aria-hidden': 'true' }, button);
        for (let q = 0; q < n; q++) for (let k = 0; k <= q; k++) {
          svg('rect', { x: k * cell, y: q * cell, width: cell, height: cell, fill: shade(weights[q][k]) }, thumb);
        }
        button.addEventListener('click', () => {
          state.layer = l;
          state.head = h;
          draw();
        });
        overview.append(button);
      }
    }
  }

  function draw() {
    if (state.query === null || state.query >= mode().tokens.length) state.query = defaultQuery();
    syncSegment(climbControl, state.climb);
    syncSegment(modeControl, state.mode);
    syncSegment(layerControl, state.layer);
    syncSegment(headControl, state.head);
    const weights = matrix(mode(), state.layer, state.head);
    drawHeat(weights);
    drawBoard(weights);
    drawPrediction();
    drawOverview();
  }
  drawClimb();
  responsive(heatPlot, next => { width = next; draw(); });
}

import { ROLE_NAMES, conditionSchema, validateRequest } from './decoding.mjs';
import { SUBTLE_TAGS, orderTags, tagGroups, tagLabel } from './tags.mjs';
import { createBoard } from './board.mjs';
import { BOARD_COLORS } from './board-config.mjs';
import { KilterBluetooth, climbSignature, validateLedMap } from './bluetooth.mjs';
import { PATTERNS, showFrame } from './lightshow.mjs';
import { KEYS, newGame, snakeFrame, snakeGrid, step, turn } from './snake.mjs';
import { FOOT, closestClimb, gradeNear, loadCatalogue } from './similar.mjs';
import { buildClimbExport, exportFileName, generatedSource, generatorCheckpoint, keptClimb, parseClimbFile,
  shouldAutoSend } from './climb-file.mjs';

const $ = id => document.getElementById(id);
const COLORS = BOARD_COLORS;
const selected = new Map();
// Style tags asked for, by the model's tag names (manifest.condition_schema.tags).
const selectedTags = new Set();
let generated = [];
let role = 2;
let busy = false;
let ready = false;
let manifest;
let board;
let activeRequest;
let activeId = 0;
// The shown result: holds aside, where it came from (source), its own grade and angle (null when
// unknown), whether it ended, and its picks. Exports are built from this, not from the controls.
let lastResult;
// The climb whose holds were kept as the current picks, recorded in the next generation's source.
let derivedFrom = null;
let zoom = 100;
let ble;
let bleState;
let resendToBoard = false;
let tab = 'climb';
let pattern = 'wave';
let show = null;
let snake = null;
let snakeBest = 0;
// Real climbs for the closest-climb panel: undefined while loading, an Error if unavailable.
let catalogue;
let matchBoard;
let match = null;
let matchVersion = 0;
try { snakeBest = Number(localStorage.getItem('snake-best')) || 0; } catch { /* Storage can be blocked. */ }
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });

for (let grade = 0; grade <= 16; grade++) {
  const option = new Option(`V${grade}`, grade, false, grade === 5);
  $('grade').append(option);
}

function setStatus(text, state = 'ready') {
  $('model-status-text').textContent = text;
  $('model-status').className = `model-status ${state}`;
}

function showError(message) {
  $('error').textContent = message;
  $('error').hidden = false;
}

function setBusy(value) {
  busy = value;
  document.querySelectorAll('[data-role], .hold-chip, .tag-chip, #clear, #grade, #angle, #temperature, #seed, #vary-seed, #generate, [role=tab]').forEach(element => {
    element.disabled = value;
  });
  $('clear').disabled = value || selected.size === 0;
  $('clear-tags').disabled = value || selectedTags.size === 0;
  $('generate').disabled = value || !ready || !board;
  $('import-climb').disabled = value || !board;
  $('generate-label').textContent = value ? 'Generating…' : ready && board ? 'Generate climb' : 'Loading model…';
  $('stop').hidden = !value;
  $('board-scroll').classList.toggle('busy', value);
  renderBoardLink();
}

function allHolds() {
  const holds = new Map(generated.map(hold => [hold.id, hold]));
  for (const [id, role] of selected) holds.set(id, { id, role, locked: true });
  return [...holds.values()].sort((a, b) => a.id - b.id);
}

function updateBoard() {
  board?.update(allHolds(), selected);
  renderBoardLink();
}

function renderBoardLink() {
  if (!bleState) return;
  const { phase, connected, available, apiLevel, deviceName, lastSent } = bleState;
  const holds = allHolds();
  const synced = connected && lastSent !== null && lastSent === climbSignature(holds);
  const pill = $('ble-pill');
  const playing = Boolean(show || snake?.running);
  pill.textContent = playing && connected ? (show ? 'Light show' : 'Snake')
    : { disconnected: 'Offline', connecting: 'Connecting', sending: 'Sending' }[phase] ?? (synced ? 'On the wall' : 'Connected');
  pill.className = `link-pill ${playing && connected ? 'busy' : phase === 'connected' ? (synced ? 'synced' : 'connected') : phase === 'disconnected' ? '' : 'busy'}`;
  const linux = /Linux/.test(navigator.userAgent) && !/Android/.test(navigator.userAgent);
  $('ble-message').textContent = available ? bleState.message
    : 'Web Bluetooth needs Chrome or Edge on desktop or Android, opened from localhost or HTTPS.'
      + (linux ? ' On Linux, also enable chrome://flags/#enable-experimental-web-platform-features.' : '');
  $('ble-connect').textContent = phase === 'connecting' ? 'Connecting…' : connected ? 'Disconnect' : 'Connect board';
  // During a show or game the link is busy between every frame, so disconnecting stays possible.
  $('ble-connect').disabled = !available || phase === 'connecting' || (phase === 'sending' && !playing);
  $('ble-send').textContent = synced ? 'Sent ✓' : 'Send climb';
  $('ble-send').disabled = phase !== 'connected' || busy || !holds.length;
  $('ble-clear').disabled = playing ? !connected : phase !== 'connected';
  $('ble-protocol').disabled = phase === 'connecting' || phase === 'sending' || playing;
  $('ble-protocol').options[0].textContent = connected ? `Auto (API v${apiLevel} from ${deviceName})` : 'Auto';
}

async function sendToBoard(holds = allHolds()) {
  if (ble.phase === 'sending') { resendToBoard = true; return; }
  try { await ble.send(holds); } catch { /* KilterBluetooth reports the failure in its status. */ }
  if (resendToBoard) {
    resendToBoard = false;
    if (ble.phase === 'connected' && !busy) sendToBoard();
  }
}

function updateSelections() {
  if (!selected.size) derivedFrom = null;
  $('selected-count').textContent = selected.size;
  $('clear').disabled = busy || !selected.size;
  const container = $('selected-holds');
  container.replaceChildren();
  if (!selected.size) {
    const empty = document.createElement('p');
    empty.className = 'empty-selection';
    empty.textContent = 'No holds picked. You can generate a climb from scratch.';
    container.append(empty);
  }
  for (const [id, role] of [...selected].sort((a, b) => a[0] - b[0])) {
    const chip = document.createElement('button');
    chip.className = 'hold-chip';
    chip.style.setProperty('--color', COLORS[role]);
    chip.setAttribute('aria-label', `Remove ${ROLE_NAMES[role]} hold ${id}`);
    chip.disabled = busy;
    const dot = document.createElement('i');
    const name = document.createElement('span');
    name.textContent = `${ROLE_NAMES[role]} · ${id}`;
    const cross = document.createElement('span');
    cross.textContent = '×';
    chip.append(dot, name, cross);
    chip.onclick = () => { selected.delete(id); resetResult(); updateSelections(); updateBoard(); };
    container.append(chip);
  }
}

function resetResult() {
  generated = [];
  lastResult = null;
  match = null;
  matchVersion++;
  $('match-panel').hidden = true;
  $('result-actions').hidden = true;
  $('error').hidden = true;
  $('generation-status').textContent = 'Holds you pick are always kept.';
}

function pickHold(event) {
  if (busy || !manifest || tab !== 'climb') return;
  const id = Number(event.currentTarget.id.slice(5));
  if (selected.get(id) === role) selected.delete(id);
  else {
    const next = new Map(selected).set(id, role);
    try {
      validateRequest({ grade: 0, angle: 0, temperature: 1, seed: 0,
        selected: [...next].map(([id, role]) => ({ id, role })) }, manifest);
    } catch (error) {
      showError(error.message);
      return;
    }
    selected.set(id, role);
  }
  resetResult();
  updateSelections();
  updateBoard();
}

async function draw(manifest) {
  board = await createBoard($('svg-climb'), manifest, pickHold, showError);
  updateBoard();
  setBusy(busy);
  renderShow();
  renderSnake();
}

function setTab(name) {
  if (name === tab || busy) return;
  if (tab === 'show') stopShow();
  if (tab === 'snake') stopSnake();
  tab = name;
  $('controls').dataset.tab = name;
  document.querySelectorAll('[role=tab]').forEach(button => {
    const active = button.dataset.tab === name;
    button.setAttribute('aria-selected', String(active));
    button.tabIndex = active ? 0 : -1;
    $(button.getAttribute('aria-controls')).hidden = !active;
  });
  $('board-scroll').classList.toggle('show-mode', name !== 'climb');
  $('match-panel').hidden = name !== 'climb' || !lastResult;
  if (name === 'climb') updateBoard();
  else board?.update([], new Map());
  renderShow();
  renderSnake();
}

const plural = (count, word, many = `${word}s`) => `${count.toLocaleString()} ${count === 1 ? word : many}`;

async function showMatch() {
  const version = ++matchVersion;
  const holds = allHolds();
  match = null;
  $('match-panel').hidden = !holds.length || tab !== 'climb';
  $('match-details').hidden = true;
  $('match-status').hidden = false;
  if (!holds.length) return;
  if (!catalogue) { $('match-status').textContent = 'Loading real climbs…'; return; }
  if (catalogue instanceof Error) { $('match-status').textContent = `Real climbs are unavailable: ${catalogue.message}`; return; }
  if (holds.every(hold => hold.role === FOOT)) {
    $('match-status').textContent = 'Feet are not compared. Add a start, hand, or finish hold to find the closest real climb.';
    return;
  }
  match = closestClimb(catalogue, holds);
  if (!match) { $('match-status').textContent = 'No real climb uses any of these hand holds.'; return; }
  const angle = activeRequest.angle;
  const near = gradeNear(match.angles, angle);
  const exact = match.shared === match.yours && match.shared === match.size;
  const key = hold => `${hold.id}:${hold.role}`;
  const yourKeys = new Set(holds.map(key));
  const identical = match.holds.length === holds.length && match.holds.every(hold => yourKeys.has(key(hold)));
  $('match-count').textContent = `of ${catalogue.count.toLocaleString()} climbs`;
  $('match-exact').hidden = !exact;
  $('match-exact').textContent = identical ? 'Identical to a real climb'
    : match.sameRole === match.size ? 'Same hand holds as a real climb' : 'Same hand holds, other roles';
  $('match-name').textContent = match.name || 'Untitled climb';
  $('match-grade').textContent = (near.angle === angle ? '' : `Not climbed at ${angle}°. `)
    + `V${near.grade} at ${near.angle}° · ${plural(near.ascents, 'ascent')}`;
  $('match-overlap').textContent = `${Math.round(match.overlap * 100)}%`;
  const feet = match.holds.length - match.size;
  $('match-shared').textContent = `${match.shared} of your ${plural(match.yours, 'hand hold')} ${match.shared === 1 ? 'is' : 'are'} in this climb, `
    + `${match.sameRole} in the same role. It has ${plural(match.size, 'hand hold')} and ${plural(feet, 'foot', 'feet')}. Feet are not compared.`;
  $('match-angles').replaceChildren(...match.angles.map(row => {
    const chip = document.createElement('span');
    chip.textContent = `${row.angle}° V${row.grade}`;
    chip.title = plural(row.ascents, 'ascent');
    chip.classList.toggle('current', row.angle === angle);
    return chip;
  }));
  $('match-status').hidden = true;
  $('match-details').hidden = false;
  const yours = new Set(holds.filter(hold => hold.role !== FOOT).map(hold => hold.id));
  try {
    matchBoard ??= createBoard($('svg-match'), manifest, null, showError, { interactive: false, idPrefix: 'match-hold-' });
    const board = await matchBoard;
    if (version !== matchVersion) return;
    board.update(match.holds, new Map(match.holds.filter(hold => hold.role !== FOOT && yours.has(hold.id)).map(hold => [hold.id, hold.role])));
  } catch (error) {
    matchBoard = null;
    showError(error.message);
  }
}

async function loadRealClimbs() {
  try {
    const load = async (name, read) => {
      const response = await fetch(`./model/${name}`);
      if (!response.ok) throw new Error(`model/${name} is missing. Export the checkpoint again.`);
      return read(response);
    };
    const [meta, buffer] = await Promise.all([load('climbs.json', r => r.json()), load('climbs.bin', r => r.arrayBuffer())]);
    if (meta.data_fingerprint !== manifest.data_fingerprint) throw new Error('they come from a different dataset than the model.');
    catalogue = loadCatalogue(meta, buffer);
  } catch (error) {
    catalogue = error;
  }
  if (lastResult) showMatch();
}

function renderShow() {
  const running = Boolean(show);
  $('show-start').disabled = !board;
  $('show-start-label').textContent = !board ? 'Loading board…' : running ? 'Stop light show' : 'Start light show';
  $('pattern-description').textContent = PATTERNS[pattern].description;
  $('show-speed-value').textContent = `${$('show-speed').value} fps`;
  if (!running) {
    $('show-status').textContent = ble?.connected ? `Ready to play on ${bleState.deviceName}.`
      : 'Preview only until a board is connected.';
  }
  renderBoardLink();
}

async function runShow() {
  const run = show = { frame: 0, sending: null };
  renderShow();
  while (show === run) {
    const started = performance.now();
    const holds = showFrame(pattern, manifest.holds, run.frame++);
    board.update(holds, new Map(holds.map(hold => [hold.id, hold.role])));
    if (ble?.phase === 'connected') {
      run.sending = ble.send(holds, { message: `Light show · ${PATTERNS[pattern].name}` });
      try {
        await run.sending;
      } catch {
        // A dropped board leaves the preview running; any other failure stops the show.
        // KilterBluetooth already reports why in its status.
        if (show === run && ble.phase !== 'disconnected') { stopShow({ clear: false }); break; }
      }
    }
    if (show !== run) break;
    $('show-status').textContent = `${ble?.connected ? 'Playing on your wall' : 'Previewing on screen'} · frame ${run.frame} · ${holds.length} holds`;
    const interval = 1000 / Number($('show-speed').value);
    await new Promise(resolve => setTimeout(resolve, Math.max(0, interval - (performance.now() - started))));
  }
}

async function stopShow({ clear = true } = {}) {
  const run = show;
  if (!run) return;
  show = null;
  renderShow();
  if (tab === 'show') board?.update([], new Map());
  await run.sending?.catch(() => {});
  if (clear && ble?.phase === 'connected') {
    try { await ble.send([], { message: 'Light show stopped. Board LEDs cleared.' }); } catch { /* Reported in status. */ }
  }
}

function renderSnake() {
  const running = Boolean(snake?.running);
  $('snake-start').disabled = !board;
  $('snake-start-label').textContent = !board ? 'Loading board…' : running ? 'Stop game' : snake ? 'Play again' : 'Start snake';
  $('snake-score').textContent = snake?.game.score ?? 0;
  $('snake-best').textContent = snakeBest;
  $('snake-speed-value').textContent = `${$('snake-speed').value} moves/s`;
  renderBoardLink();
}

function drawSnake(run) {
  const holds = snakeFrame(run.game);
  board.update(holds, new Map(holds.map(hold => [hold.id, hold.role])));
  return holds;
}

// Each move waits for the wall, so the board never falls behind the game.
async function sendSnake(run, holds, message) {
  if (ble?.phase !== 'connected') return true;
  run.sending = ble.send(holds, { message });
  try {
    await run.sending;
    return true;
  } catch {
    // A dropped board leaves the game running on screen; KilterBluetooth reports any failure.
    return snake !== run || ble.phase === 'disconnected';
  }
}

async function runSnake(firstTurn) {
  const values = new Uint32Array(1);
  crypto.getRandomValues(values);
  // The new run takes over at once, so further key presses steer it instead of restarting.
  const previous = snake;
  const run = snake = { game: newGame(snakeGrid(manifest.holds), values[0]), running: true, sending: null };
  if (firstTurn) turn(run.game, firstTurn);
  $('snake-status').textContent = 'Steer with W A S D or the arrow keys.';
  renderSnake();
  await previous?.sending?.catch(() => {});
  if (snake !== run) return;
  let moved = performance.now();
  if (!await sendSnake(run, drawSnake(run), 'Snake · playing')) { stopSnake({ clear: false }); return; }
  while (snake === run) {
    const interval = 1000 / Number($('snake-speed').value);
    await new Promise(resolve => setTimeout(resolve, Math.max(0, interval - (performance.now() - moved))));
    if (snake !== run) return;
    moved = performance.now();
    const { game } = run;
    step(game);
    const holds = drawSnake(run);
    if (game.score > snakeBest) {
      snakeBest = game.score;
      try { localStorage.setItem('snake-best', snakeBest); } catch { /* Storage can be blocked. */ }
    }
    if (game.over) {
      run.running = false;
      $('snake-status').textContent = `${game.won ? 'You filled the board!' : 'Game over.'} Score ${game.score}. Press a W A S D key to play again.`;
    }
    renderSnake();
    const sent = await sendSnake(run, holds, game.over ? `Snake · game over, score ${game.score}` : 'Snake · playing');
    if (snake !== run || game.over) return;
    if (!sent) { stopSnake({ clear: false }); return; }
  }
}

async function stopSnake({ clear = true } = {}) {
  const run = snake;
  if (!run) return;
  const wasRunning = run.running;
  snake = null;
  if (wasRunning) $('snake-status').textContent = `Stopped. Score ${run.game.score}.`;
  renderSnake();
  if (tab === 'snake' && clear) board?.update([], new Map());
  await run.sending?.catch(() => {});
  if (clear && ble?.phase === 'connected') {
    try { await ble.send([], { message: 'Snake stopped. Board LEDs cleared.' }); } catch { /* Reported in status. */ }
  }
}

document.querySelectorAll('[data-role]').forEach(button => button.onclick = () => {
  role = Number(button.dataset.role);
  document.querySelectorAll('[data-role]').forEach(item => {
    item.classList.toggle('active', item === button);
    item.setAttribute('aria-pressed', String(item === button));
  });
});
$('clear').onclick = () => { selected.clear(); derivedFrom = null; resetResult(); updateSelections(); updateBoard(); };
$('angle').oninput = () => {
  $('angle-value').textContent = `${$('angle').value}°`;
  $('angle-note').hidden = Number($('angle').value) <= 70;
  resetResult(); updateBoard();
};
$('grade').onchange = () => { resetResult(); updateBoard(); };

const styleText = tags => tags.map(tagLabel).join(', ');

function updateTags() {
  for (const chip of document.querySelectorAll('.tag-chip')) chip.setAttribute('aria-pressed', String(selectedTags.has(chip.dataset.tag)));
  const tags = orderTags([...selectedTags], conditionSchema(manifest).tags);
  $('tag-summary').textContent = tags.length ? `Style: ${styleText(tags)}` : 'No style chosen';
  $('clear-tags').disabled = busy || !tags.length;
}

// One chip per tag the model takes, in groups; the card stays hidden for a model without tags.
function renderTags() {
  const { tags, tag_training_rows: rows = {} } = conditionSchema(manifest);
  $('tag-card').hidden = !tags.length;
  const groups = tagGroups(tags).map(([name, members]) => {
    const group = document.createElement('div');
    group.className = 'tag-group';
    group.setAttribute('role', 'group');
    group.setAttribute('aria-label', `${name} styles`);
    const label = document.createElement('span');
    label.className = 'tag-group-name';
    label.textContent = name;
    const chips = document.createElement('div');
    chips.className = 'tag-chips';
    for (const tag of members) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = `tag-chip${SUBTLE_TAGS.has(tag) ? ' subtle' : ''}`;
      chip.dataset.tag = tag;
      chip.textContent = tagLabel(tag);
      chip.title = `${rows[tag] ? `Learned from ${rows[tag].toLocaleString()} tagged climb–angle rows.` : ''}`
        + (SUBTLE_TAGS.has(tag) ? ' Hard to see in the holds alone, so its effect is hard to check.' : '');
      chip.onclick = () => {
        if (selectedTags.has(tag)) selectedTags.delete(tag); else selectedTags.add(tag);
        resetResult(); updateTags(); updateBoard();
      };
      chips.append(chip);
    }
    group.append(label, chips);
    return group;
  });
  if (tags.some(tag => SUBTLE_TAGS.has(tag))) {
    const note = document.createElement('p');
    note.className = 'tag-note';
    note.textContent = '* Hard to see in the holds alone, so its effect is hard to check.';
    groups.push(note);
  }
  $('tag-groups').replaceChildren(...groups);
  updateTags();
}
$('clear-tags').onclick = () => { selectedTags.clear(); resetResult(); updateTags(); updateBoard(); };
$('temperature').oninput = () => { $('temperature-value').textContent = Number($('temperature').value).toFixed(2); };
function changeZoom(change) {
  zoom = Math.max(100, Math.min(250, zoom + change));
  $('zoom-value').textContent = `${zoom}%`;
  $('svg-climb').style.width = `${zoom}%`;
  $('board-scroll').classList.toggle('zoomed', zoom !== 100);
}
$('zoom-in').onclick = () => changeZoom(25);
$('zoom-out').onclick = () => changeZoom(-25);

$('ble-connect').onclick = () => {
  // connect() must start synchronously in this click so the browser shows its device picker.
  if (ble.phase === 'disconnected') ble.connect().catch(() => {});
  else ble.disconnect();
};
$('ble-send').onclick = () => sendToBoard();
$('ble-clear').onclick = () => (show ? stopShow() : snake ? stopSnake() : sendToBoard([]));
$('ble-protocol').onchange = () => {
  try { ble.setProtocol($('ble-protocol').value ? Number($('ble-protocol').value) : null); }
  catch (error) { showError(error.message); }
};

const tabs = [...document.querySelectorAll('[role=tab]')];
tabs.forEach((button, index) => {
  button.onclick = () => setTab(button.dataset.tab);
  button.onkeydown = event => {
    // While snake is running, the arrow keys steer instead.
    if ((event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') || snake?.running) return;
    const next = tabs[(index + (event.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
    next.focus();
    setTab(next.dataset.tab);
  };
});
document.querySelectorAll('[data-pattern]').forEach(button => button.onclick = () => {
  pattern = button.dataset.pattern;
  document.querySelectorAll('[data-pattern]').forEach(item => {
    item.classList.toggle('active', item === button);
    item.setAttribute('aria-pressed', String(item === button));
  });
  renderShow();
});
$('show-speed').oninput = () => renderShow();
$('show-start').onclick = () => (show ? stopShow() : runShow());
$('snake-speed').oninput = () => renderSnake();
$('snake-start').onclick = () => (snake?.running ? stopSnake() : runSnake());
document.addEventListener('keydown', event => {
  if (tab !== 'snake' || !board || event.ctrlKey || event.metaKey || event.altKey) return;
  const direction = KEYS[event.key.length === 1 ? event.key.toLowerCase() : event.key];
  if (!direction) return;
  if (snake?.running) {
    event.preventDefault();
    turn(snake.game, direction);
  } else if (event.key.length === 1 && !event.target.closest?.('select, input[type=number]')) {
    // Any W A S D key starts a game, already heading that way.
    event.preventDefault();
    runSnake(direction);
  }
});

$('generate').onclick = () => {
  resetResult();
  if ($('vary-seed').checked) {
    const values = new Uint32Array(1);
    crypto.getRandomValues(values);
    $('seed').value = values[0];
  }
  activeRequest = { grade: Number($('grade').value), angle: Number($('angle').value),
    temperature: Number($('temperature').value), seed: Number($('seed').value),
    selected: [...selected].map(([id, role]) => ({ id, role })), derivedFrom,
    tags: orderTags([...selectedTags], conditionSchema(manifest).tags) };
  setBusy(true);
  updateBoard();
  setStatus('Generating', 'running');
  $('generation-status').textContent = selected.size ? 'Adding holds around your picks…' : 'Generating a climb from scratch…';
  worker.postMessage({ type: 'generate', id: ++activeId, request: activeRequest });
};
$('stop').onclick = () => { worker.postMessage({ type: 'cancel' }); $('stop').textContent = 'Stopping…'; };
$('keep-generated').onclick = () => {
  derivedFrom = keptClimb(lastResult, allHolds());
  for (const hold of allHolds()) selected.set(hold.id, hold.role);
  resetResult(); updateSelections(); updateBoard();
};
$('export').onclick = () => {
  if (!lastResult) return;
  const geometry = new Map(manifest.holds.map(hold => [hold.id, hold]));
  const output = buildClimbExport({ holds: allHolds(), geometry, result: lastResult, manifest, match });
  const blob = new Blob([JSON.stringify(output, null, 2) + '\n'], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url; anchor.download = exportFileName(output);
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

// Shows a downloaded climb as if it had just been generated: its picks stay locked, the
// controls take its grade and angle, and the closest real climb is looked up.
async function importClimb(file) {
  let climb;
  try {
    climb = parseClimbFile(JSON.parse(await file.text()), manifest);
  } catch (error) {
    showError(`Could not import ${file.name}: ${error instanceof SyntaxError ? 'it is not valid JSON.' : error.message}`);
    return;
  }
  resetResult();
  selected.clear();
  derivedFrom = null;
  for (const { id, role } of climb.selected) selected.set(id, role);
  generated = climb.holds;
  if (climb.grade !== null) $('grade').value = climb.grade;
  if (climb.angle !== null) {
    $('angle').value = climb.angle;
    $('angle-value').textContent = `${climb.angle}°`;
    $('angle-note').hidden = climb.angle <= 70;
  }
  if (climb.seed !== null) $('seed').value = climb.seed;
  // A climb generated with style tags brings them back, as far as this model knows them.
  selectedTags.clear();
  for (const tag of orderTags(climb.tags, conditionSchema(manifest).tags)) selectedTags.add(tag);
  updateTags();
  if (climb.temperature !== null) {
    $('temperature').value = climb.temperature;
    $('temperature-value').textContent = climb.temperature.toFixed(2);
  }
  activeRequest = { grade: Number($('grade').value), angle: Number($('angle').value),
    temperature: Number($('temperature').value), seed: Number($('seed').value), selected: climb.selected,
    tags: [...selectedTags] };
  // The controls show the climb's grade and angle when it has them; the result keeps them as recorded.
  lastResult = { endedWithEos: climb.endedWithEos, cancelled: false, imported: file.name, source: climb.source,
    grade: climb.grade, gradeBasis: climb.gradeBasis, angle: climb.angle, selected: climb.selected };
  updateSelections();
  updateBoard();
  $('result-actions').hidden = false;
  const generator = generatorCheckpoint(climb.source);
  const otherModel = generator && generator !== manifest.checkpoint_sha256 ? ' · made by a different model' : '';
  $('generation-status').textContent = `Imported ${climb.name ? `“${climb.name}”` : file.name} · ${plural(climb.holds.length, 'hold')}`
    + ` · ${climb.grade === null ? 'grade unknown' : `V${climb.grade}`} / ${climb.angle === null ? 'angle unknown' : `${climb.angle}°`}${otherModel}`;
  if ($('ble-auto').checked && ble?.connected && shouldAutoSend(lastResult)) sendToBoard();
  showMatch();
}
$('import-climb').onclick = () => $('import-climb-file').click();
$('import-climb-file').onchange = event => {
  const [file] = event.target.files;
  event.target.value = '';
  if (file && !busy && manifest && tab === 'climb') importClimb(file);
};

worker.onmessage = ({ data }) => {
  if (data.type === 'ready') {
    ready = true;
    setStatus('Model ready');
    setBusy(false);
  } else if (data.type === 'step' && data.id === activeId) {
    generated = data.holds;
    updateBoard();
    const added = generated.filter(hold => !selected.has(hold.id)).length;
    $('generation-status').textContent = `${added} ${added === 1 ? 'hold' : 'holds'} added`;
  } else if (data.type === 'done' && data.id === activeId) {
    generated = data.holds;
    lastResult = { ...data, grade: activeRequest.grade, gradeBasis: 'requested', angle: activeRequest.angle,
      selected: activeRequest.selected,
      source: generatedSource({ manifest, request: activeRequest, endedWithEos: data.endedWithEos,
        cancelled: data.cancelled, derivedFrom: activeRequest.derivedFrom }) };
    setBusy(false);
    $('stop').textContent = 'Stop generation';
    setStatus('Model ready');
    updateBoard();
    $('result-actions').hidden = !allHolds().length;
    const added = generated.filter(hold => !selected.has(hold.id)).length;
    // Auto-send is for finished climbs; a stopped one can still be sent with Send climb.
    if ($('ble-auto').checked && ble?.connected && allHolds().length && shouldAutoSend(data)) sendToBoard();
    $('generation-status').textContent = `${data.cancelled ? 'Stopped' : 'Complete'} · ${added} added · ${selected.size} picked · V${activeRequest.grade} / ${activeRequest.angle}°`
      + (activeRequest.tags.length ? ` · ${styleText(activeRequest.tags)}` : '');
    showMatch();
  } else if (data.type === 'error') {
    if (data.id && data.id !== activeId) return;
    showError(data.message);
    setBusy(false);
    setStatus(ready ? 'Model ready' : 'Model unavailable', ready ? 'ready' : '');
  }
};
worker.onerror = event => { showError(`Inference could not start: ${event.message}`); setBusy(false); };

async function setUpBluetooth(manifest) {
  const response = await fetch('./vendor/boardsesh/kilter-original-12x12-leds.json');
  if (!response.ok) throw new Error('The Kilter LED map could not be loaded.');
  const mapping = await response.json();
  validateLedMap(mapping, manifest.holds);
  ble = new KilterBluetooth(mapping, { onChange: state => {
    bleState = state;
    if (show || snake?.running) renderBoardLink(); else { renderShow(); renderSnake(); }
  } });
  ble.notify();
}

fetch('./model/manifest.json').then(response => {
  if (!response.ok) throw new Error('Model metadata could not be loaded.');
  return response.json();
}).then(async value => {
  manifest = value;
  const styled = conditionSchema(manifest).tags.length ? ', wall angle, and any style tags' : ' and wall angle';
  const trained = manifest.trained_on ? 'Trained on Kilter, Tension and MoonBoard climbs, and run here on the Kilter Original 12 × 12,' : 'Trained on Kilter Original 12 × 12 climbs';
  $('model-info').textContent = `${manifest.name} · ${manifest.parameters.toLocaleString()} parameters. ${trained} to complete a climb from any picked holds, given a V grade${styled}. It runs entirely on your device.`;
  renderTags();
  loadRealClimbs();
  await Promise.all([draw(manifest), setUpBluetooth(manifest)]);
}).catch(error => { showError(error.message); });

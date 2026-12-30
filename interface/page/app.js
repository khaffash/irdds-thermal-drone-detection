/* IRDDS Monitor. This page only shows what the program on the laptop found and sends back what the operator
   clicks. Each message brings one picture and everything that belongs to it (see publish() in engine.py). */
{
const $ = id => document.getElementById(id);
const css = getComputedStyle(document.documentElement), colour = name => css.getPropertyValue(name).trim();
const TEAL = colour('--color-data-visualization-1'), VIOLET = colour('--color-data-visualization-2'), RED = colour('--critical-fill');
const ink = name => name === 'drone' ? TEAL : VIOLET;
const canvas = $('picture'), g = canvas.getContext('2d');
const show = {trails: true, sound: false};
let socket, about = {videos: []};
let now = null, image = null;              // the newest message: its text, and its picture
let next = null, busy = false;             // a message that waits while the last one is drawn
let speed = {fps: 0, ms: [0, 0, 0, 0]};    // the newest measured speed; it stays on the page during a pause or a new start
let lines = 0, cardsKey = '', textAt = 0;  // log lines on the page, objects on the page, time of the last text update

const word = s => s[0].toUpperCase() + s.slice(1);
const seconds = s => s.toFixed(1) + ' s';
const text = (el, s) => { if (el.textContent !== s) el.textContent = s; };
const send = order => { if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(order)); };

/* ---- the connection to the program ---- */
function connect() {
  socket = new WebSocket(`ws://${location.host}/live`);
  socket.binaryType = 'arraybuffer';
  socket.onmessage = e => { next = e.data; if (!busy) work(); };
  socket.onclose = () => {
    if (now) message('The detector has stopped', 'Close this window and start it again with start_interface.bat.');
    setTimeout(connect, 1000);
  };
}
async function work() {                    // draws the newest message; what came in between is left out
  busy = true;
  try {
    while (next) {
      const data = next, size = new DataView(data).getUint32(0, true); next = null;
      const state = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, size)));
      const picture = data.byteLength > 4 + size ? await createImageBitmap(new Blob([new Uint8Array(data, 4 + size)])) : null;
      if (state.videos !== about.videos.length) await list();
      image?.close(); image = picture; now = state;
      if (picture) { draw(); panels(); } else if (state.problem) message('Nothing is playing', state.problem);
      log();
    }
  } finally { busy = false; }              // whatever goes wrong with one message, the next one is drawn
}
async function list() {                    // the names of the videos, and what stays the same all the time
  about = await (await fetch('/about')).json();
  $('source').replaceChildren(...about.videos.map((name, i) => new Option(name, i)));
}

/* ---- the picture ---- */
function draw() {
  const d = devicePixelRatio || 1, w = Math.round(canvas.clientWidth * d), z = w / now.size[0], h = Math.round(now.size[1] * z);
  if (!w || !image) return;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; $('screen').style.aspectRatio = `${now.size[0]} / ${now.size[1]}`; }
  g.imageSmoothingQuality = 'high'; g.drawImage(image, 0, 0, w, h);
  g.font = `500 ${14 * d}px Roboto, sans-serif`; g.textBaseline = 'middle';
  for (const o of now.objects) {
    const alarm = o.alarm && o.alarm !== 'false', text = `${word(o.name)} ${o.confidence.toFixed(2)}  #${o.number}`;
    g.strokeStyle = g.fillStyle = ink(o.name); g.lineWidth = 2 * d;
    if (show.trails && o.gone <= 1) {      // the way it came, fading out
      o.trail.forEach(([x, y], i) => {
        if (!i) return;
        g.globalAlpha = i / o.trail.length; g.beginPath(); g.moveTo(o.trail[i - 1][0] * z, o.trail[i - 1][1] * z); g.lineTo(x * z, y * z); g.stroke();
      });
      g.globalAlpha = 1;
    }
    if (!o.here) continue;
    const [x1, y1, x2, y2] = o.box.map(v => v * z), high = 22 * d, mark = alarm ? high : 0, wide = g.measureText(text).width + 12 * d + mark;
    const x = Math.max(0, Math.min(x1 - d, w - wide)), y = y1 - high - 4 * d >= 0 ? y1 - high - 4 * d : y2 + 4 * d;
    g.strokeRect(x1, y1, x2 - x1, y2 - y1); g.fillRect(x + mark, y, wide - mark, high);
    g.fillStyle = '#000'; g.fillText(text, x + mark + 6 * d, y + high / 2 + d);
    if (alarm) {                           // a red triangle in front of the label
      g.fillRect(x, y, mark, high); g.fillStyle = RED; g.beginPath();
      g.moveTo(x + 4 * d, y + 6 * d); g.lineTo(x + 18 * d, y + 6 * d); g.lineTo(x + 11 * d, y + 18 * d); g.fill();
    }
  }
}
function closeUp(small, o) {               // the object and what is around it, enlarged
  const [W, H] = now.size, z = image.width / W, [x1, y1, x2, y2] = o.box;
  const w = Math.min(W, 1.25 * H, Math.max(W / 7, 2.2 * (x2 - x1), 2.75 * (y2 - y1))), h = w * .8, k = small.getContext('2d');
  const x = Math.max(0, Math.min(W - w, (x1 + x2 - w) / 2)), y = Math.max(0, Math.min(H - h, (y1 + y2 - h) / 2));
  k.imageSmoothingQuality = 'high'; k.drawImage(image, x * z, y * z, w * z, h * z, 0, 0, small.width, small.height);
}

/* ---- the panels ---- */
function alarm(state, title, detail) {
  if ($('alarm').dataset.state !== state || !$('alarm-status').firstChild) {
    $('alarm').dataset.state = state;
    $('alarm-status').innerHTML = MC.Status({status: {open: 'critical', confirmed: 'critical', none: 'normal', off: 'off'}[state]});
  }
  text($('alarm-title'), title); text($('alarm-detail'), detail);
}
function message(title, detail) {          // there is no picture to look at
  alarm('off', title, detail);
  for (const id of ['yes', 'no', 'undo']) $(id).hidden = true;
  $('screen').classList.remove('open'); $('detector-status').innerHTML = MC.Status({status: 'off'}); text($('detector-text'), 'Detector off');
}
function panels() {
  const list = now.objects.filter(o => o.sure).sort((a, b) => !!b.alarm - !!a.alarm || a.number - b.number), here = list.filter(o => o.here);
  const key = JSON.stringify([now.run, now.playing, now.start, list.map(o => [o.number, o.alarm, o.here])]), changed = key !== cardsKey;
  if (changed) {
    const old = JSON.parse(cardsKey || '[0]')[0] === now.run ? new Map([...$('cards').children].map(li => [li.id, li])) : new Map();
    $('cards').replaceChildren(...list.map(o => old.get('o' + o.number) || card(o)));
    cardsKey = key;
  }
  for (const o of here) closeUp($('o' + o.number).firstChild, o);
  if (!changed && performance.now() - textAt < 200) return;    // numbers that change 20 times a second cannot be read
  textAt = performance.now();
  for (const o of list) fill($('o' + o.number), o);
  text($('count'), String(here.length));

  const open = list.filter(o => o.alarm === 'open'), o = open[0], sure = here.find(o => o.alarm === 'drone'), denied = here.find(o => o.alarm === 'false');
  const words = o => `Object ${o.number}, confidence ${o.confidence.toFixed(2)}, ` + (o.here ? `in view for ${seconds(o.seen)}` : `left the picture ${seconds(o.gone)} ago`);
  const names = [...new Set(here.map(o => o.name))].map(n => [n, here.filter(o => o.name === n).length]).map(([n, c]) => `${c} ${n}${c > 1 ? 's' : ''}`);
  if (o) alarm('open', open.length > 1 ? `Drone alarm, ${open.length} open` : 'Drone alarm', words(o));
  else if (sure) alarm('confirmed', 'Drone in view, confirmed', words(sure));
  else alarm('none', 'No drone in view', denied ? `Object ${denied.number} was marked as a false alarm` : names.length ? 'In view: ' + names.join(', ') : 'Nothing in view');
  $('yes').hidden = $('no').hidden = !o; $('undo').hidden = !!o || !(sure || denied);
  $('yes').value = $('no').value = o?.number; $('undo').value = (sure || denied)?.number;
  $('screen').classList.toggle('open', !!o);

  $('source').value = now.number;
  $('play-icon').setAttribute('d', now.playing ? 'M6 5h4v14H6zM14 5h4v14h-4z' : 'M7 5l12 7-12 7z');
  if (now.fps) speed = now;
  $('detector-status').innerHTML = MC.Status({status: !now.playing ? 'standby' : speed.fps && speed.fps < 10 ? 'caution' : 'normal'});
  text($('detector-text'), !now.playing ? 'Detector paused' : speed.fps ? `Detector ${speed.fps.toFixed(0)} FPS` : 'Detector starts');
  if ($('d-detector').open) facts();
  timeline();
}
function card(o) {
  const li = document.createElement('li'); li.id = 'o' + o.number;
  li.innerHTML = `<canvas width="250" height="200" role="img" aria-label="Close-up of object ${o.number}"></canvas><h3></h3><p></p><div class="votes"></div><p></p>`;
  return li;
}
function fill(li, o) {
  const [, head, where, votes, note] = li.children, alarm = o.alarm && o.alarm !== 'false';
  li.className = (o.name === 'drone' ? 'drone' : '') + (o.here ? '' : ' gone');
  head.innerHTML = `${alarm ? MC.Status({status: 'critical'}) : ''}<span>${word(o.name)}</span><span class="num">#${o.number}</span><span class="grow"></span><span class="num">${o.confidence.toFixed(2)}</span>`;
  text(where, o.here ? `In view for ${seconds(o.seen)}, ${Math.round(o.box[2] - o.box[0])} pixels wide` : `Left the picture ${seconds(o.gone)} ago`);
  votes.innerHTML = o.votes.map(v => `<i class="${v === 'drone' ? 'd' : v ? '' : 'x'}"></i>`).join('');
  text(note, `Called a drone in ${o.drone} of its last ${o.votes.length} frames` + ({drone: '. Confirmed.', false: '. False alarm.'}[o.alarm] || ''));
}
function timeline() {
  $('timeline').hidden = !now.length;
  text($('time'), now.length ? `${now.second.toFixed(1)} / ${seconds(now.length)}` : seconds(now.second));
  if (!now.length) return;
  const at = s => (100 * s / now.length).toFixed(2) + '%';
  $('lanes').innerHTML = `<i class="done" style="width:${at(now.second)}"></i>` +
    now.lanes.map(([name, bars], i) => bars.map(([a, b]) => `<i style="left:${at(a)};width:${at(b - a + .04)};top:${16 + i % 2 * 9}px;background:${ink(name)}"></i>`).join('')).join('') +
    now.marks.map(s => `<span class="mark" style="left:${at(s)}">${MC.Status({status: 'critical'})}</span>`).join('') + `<i class="head" style="left:${at(now.second)}"></i>`;
  $('seek').max = now.length;
  if (!$('seek').matches(':active')) $('seek').value = now.second;
  $('seek').setAttribute('aria-valuetext', seconds(now.second));
}
function facts() {
  const rows = [['Speed', `${speed.fps.toFixed(1)} FPS (target: at least 10)`], ...['Preprocess', 'Inference', 'Postprocess', 'Everything'].map((n, i) => [n, speed.ms[i].toFixed(1) + ' ms per frame']),
    ['Frames', `${now.shown} shown, ${now.skipped} skipped to stay in real time`], ['Model', about.model], ['Tracker', 'ByteTrack'],
    ['Alarm rule', `called a drone in ${about.need} of its last ${about.last} frames`], ['Processor', about.processor]];
  $('facts').replaceChildren(...rows.map(([name, value]) => {
    const tr = document.createElement('tr'), th = document.createElement('th'), td = document.createElement('td');
    th.scope = 'row'; th.textContent = name; td.textContent = value; tr.append(th, td); return tr;
  }));
}

/* ---- the event log ---- */
async function log() {
  if (log.busy || now.log <= lines) return;
  log.busy = true;
  const news = await fetch('/log?start=' + lines).then(answer => answer.json()).catch(() => []).finally(() => { log.busy = false; });
  lines += news.length;
  for (const line of news) {
    const li = document.createElement('li'), status = {alarm: 'critical', 'not answered': 'serious', problem: 'caution'}[line.event];
    li.innerHTML = `<time></time>${status ? MC.Status({status}) : '<span></span>'}<span></span>`;
    li.firstChild.textContent = line.time; li.lastChild.textContent = line.text;
    if (line.pictures.length) {
      const button = document.createElement('button'), small = new Image();
      button.type = 'button'; button.className = 'thumb'; small.src = '/pictures/' + line.pictures.at(-1); small.alt = 'Open the picture of this moment';
      button.onclick = () => { $('whole').src = '/pictures/' + line.pictures[0]; $('t-picture').textContent = `${line.time}  ${line.text}`; $('d-picture').showModal(); };
      button.append(small); li.append(button);
    }
    $('log').prepend(li);
  }
  while ($('log').children.length > 300) $('log').lastChild.remove();
  if (news.some(line => line.event === 'alarm')) beep();
}
function beep() {
  if (!show.sound) return;
  const audio = beep.audio ??= new AudioContext();
  for (const wait of [0, .25]) {
    const tone = audio.createOscillator(), volume = audio.createGain(), start = audio.currentTime + wait;
    tone.frequency.value = 880; volume.gain.setValueAtTime(.2, start); volume.gain.exponentialRampToValueAtTime(.001, start + .2);
    tone.connect(volume).connect(audio.destination); tone.start(start); tone.stop(start + .2);
  }
}

/* ---- buttons and keys ---- */
const answer = (button, value) => { if (!button.hidden) send({do: 'answer', object: +button.value, value}); };
const act = {
  yes: () => answer($('yes'), 'drone'), no: () => answer($('no'), 'false'), undo: () => answer($('undo'), 'open'),
  play: () => send({do: now?.playing ? 'pause' : 'play'}), next: () => { if (now?.video) send({do: 'open', number: now.number + 1}); },
  snapshot: () => send({do: 'snapshot'}), folder: () => send({do: 'folder'}), open: () => $('file').click(),
  settings: () => { slider.value = now?.start ?? .5; read(); $('d-settings').showModal(); }, detector: () => { if (now?.video) { facts(); $('d-detector').showModal(); } }};
for (const id in act) $(id).onclick = act[id];
$('source').onchange = e => { send({do: 'open', number: +e.target.value}); e.target.blur(); };
$('seek').oninput = e => text($('time'), `${(+e.target.value).toFixed(1)} / ${seconds(now.length)}`);
$('seek').onchange = e => { send({do: 'jump', second: +e.target.value}); e.target.blur(); };
$('file').onchange = async e => {
  const [file] = e.target.files; if (!file) return;
  $('open').disabled = true;
  await fetch('/video?name=' + encodeURIComponent(file.name), {method: 'PUT', body: file}).finally(() => { $('open').disabled = false; e.target.value = ''; });
};
document.addEventListener('click', e => { if (e.detail) e.target.closest('button')?.blur(); }, true);   // after a mouse click, Space means pause again
document.addEventListener('keydown', e => {
  if (e.target.closest(e.key === ' ' ? 'input, select, dialog, button' : 'input, select, dialog') || e.ctrlKey || e.metaKey || e.altKey) return;
  const key = {' ': 'play', n: 'next', c: 'yes', x: 'no', s: 'snapshot'}[e.key.toLowerCase()];
  if (key && now) { e.preventDefault(); act[key](); }
});
new ResizeObserver(() => { if (now?.video) draw(); }).observe(canvas);

/* ---- start ---- */
$('start').innerHTML = MC.Slider({label: 'Start an object from confidence', min: .5, max: .8, step: .05, value: .5});
const slider = $('start').querySelector('input');
const read = () => { text($('start').querySelector('output'), (+slider.value).toFixed(2)); slider.style.setProperty('--pct', (slider.value - .5) / .3 * 100 + '%'); };
slider.oninput = () => { read(); send({do: 'start', value: +slider.value}); };
$('switches').innerHTML = MC.Switch({label: 'Trails behind objects', checked: true}) + MC.Switch({label: 'Alarm sound'});
{ const [trails, sound] = $('switches').querySelectorAll('input');
  trails.onchange = () => { show.trails = trails.checked; if (now?.video) draw(); };
  sound.onchange = () => { show.sound = sound.checked; beep(); }; }
const awake = () => { if (!document.hidden) navigator.wakeLock?.request('screen').catch(() => {}); };   // the screen does not go dark while the page is visible
document.addEventListener('visibilitychange', awake); awake();
const clock = () => { const d = new Date(); text($('clock'), d.toLocaleTimeString('en-GB')); text($('date'), d.toLocaleDateString('en-GB', {day: 'numeric', month: 'short'})); };
clock(); setInterval(clock, 1000);
message('Starting the detector', 'This takes a few seconds.');
connect();
}

'use strict';
const $ = (id) => document.getElementById(id);
const rows = [],
  historyQ = [],
  rad = 180 / Math.PI;
const names = [
  '베이스',
  '어깨',
  '팔꿈치',
  '전완',
  '손목',
  '공구',
  '앞 왼쪽',
  '앞 오른쪽',
  '뒤 왼쪽',
  '뒤 오른쪽',
];
const modes = { manual: '직접 조작', ik: '손끝 제어', demo: '자동 시연', pause: '일시정지' };
let ws,
  online = false,
  state,
  config,
  chosen = -1,
  dots = false,
  showImage = true,
  viewRequest = 0,
  prevTime = 0,
  drive,
  driveTimer,
  stickPointer = null;
const fmt = (x, d = 1) => (Math.abs(x) < 0.5 * 10 ** -d ? (0).toFixed(d) : x.toFixed(d));
function write(id, v) {
  const e = $(id);
  if (e.textContent !== v) e.textContent = v;
}
function send(payload) {
  if (ws?.readyState === 1 && online) ws.send(JSON.stringify(payload));
}
function annotate() {
  send({ op: 'display', axis: chosen, contacts: dots });
  if (showImage && canOrbit) moveCamera();
}
function select(j) {
  chosen = chosen === j ? -1 : j;
  rows.forEach((r, i) => r.classList.toggle('selected', i === chosen));
  $('detail').hidden = chosen < 0;
  $('about').hidden = chosen >= 0;
  if (chosen >= 0) {
    const p = config.parts[chosen];
    write('name', names[chosen] + ' · ' + p.axis + '축');
    write('limits', p.limits.map((v) => v + '°').join(' ~ '));
    plot();
  }
  if (chosen >= 0 && showImage && !canOrbit) view(false);
  annotate();
}
function build() {
  names.forEach((name, i) => {
    const row = $(i < 6 ? 'arms' : 'flippers').insertRow();
    const b = document.createElement('button');
    if (i < 6) {
      const code = document.createElement('span');
      code.textContent = 'J' + (i + 1);
      b.append(code);
    }
    b.append(name);
    b.title = '회전축 보기';
    row.insertCell().append(b);
    for (let n = 0; n < 3; n++) row.insertCell().textContent = '—';
    row.onclick = () => select(i);
    rows.push(row);
  });
}
function plot() {
  if (chosen < 0 || !historyQ.length) return;
  const canvas = $('plot'),
    w = (canvas.width = canvas.clientWidth * 2),
    h = (canvas.height = 140);
  const ctx = canvas.getContext('2d');
  const now = historyQ.at(-1).time;
  const values = historyQ.flatMap((s) => [s.joints[chosen], s.target[chosen]]);
  const lo = Math.min(...values) - 0.013,
    hi = Math.max(...values) + 0.013;
  ctx.lineWidth = 1;
  ctx.strokeStyle = '#d9e3e9';
  for (let i = 0; i <= 4; i++) {
    ctx.beginPath();
    ctx.moveTo(0, (i * h) / 4);
    ctx.lineTo(w, (i * h) / 4);
    ctx.stroke();
  }
  for (const key of ['target', 'joints']) {
    ctx.beginPath();
    ctx.lineWidth = key === 'target' ? 3 : 4;
    ctx.strokeStyle = key === 'target' ? '#7991a1' : '#057972';
    ctx.setLineDash(key === 'target' ? [8, 5] : []);
    historyQ.forEach((s, i) => {
      const x = (1 - (now - s.time) / 6) * w,
        y = ((hi - s[key][chosen]) / (hi - lo)) * h;
      if (!i) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  if (state.actuation)
    write(
      'extra',
      '축 합계 ' + fmt(state.actuation[chosen], 2) + ' N·m    ' + fmt(state.joint_rates[chosen] * rad, 1) + ' °/s',
    );
  else write('extra', '');
}
function configure(data) {
  config = data.config;
  buildMotors();
  canOrbit = !!data.orbit;
  $('cams').hidden = showImage && !canOrbit;
  $('viz').dataset.url = data.viser;
  write('sceneTitle', data.terrain ? '산악 험지' : '평지');
  $('courses').hidden = !data.terrain;
  document.title = 'DROK · ' + $('sceneTitle').textContent + ' · MuJoCo';
  write('solver', config.solver + ' · ' + config.step + ' ms');
  engine();
}
function engine() {
  $('engine').replaceChildren();
  for (const [key, value] of [
    ['MuJoCo', config.version],
    ['적분기', config.integrator],
    ['로봇 질량', config.mass + ' kg'],
    ...(config.scene_mass
      ? [
          ['전체 질량', config.scene_mass + ' kg'],
          ['자유도 / 지오메트리', config.nv + ' / ' + config.ng],
        ]
      : []),
    ['독립 구동 / 연동 제약', config.inputs + ' / ' + config.neq],
    ['중력', config.gravity[2] + ' m/s²'],
  ]) {
    const r = document.createElement('div');
    r.className = 'row';
    for (const v of [key, value]) {
      const el = document.createElement('span');
      el.textContent = v;
      r.append(el);
    }
    $('engine').append(r);
  }
}
function connection(b, error) {
  if (online === b && b) return;
  online = b;
  $('network').classList.toggle('ok', b);
  write('status', b ? '시뮬레이터 연결됨' : error || '재연결 중');
  $('offline').hidden = b;
  write('offline', b ? '' : error || '상태 수신 대기 중');
  document
    .querySelectorAll('[data-op],[data-course],[data-cam],#dots,#front,#rear')
    .forEach((btn) => (btn.disabled = !b));
  if (b) {
    annotate();
    if (showImage && (!videoSocket || videoSocket.readyState >= 2)) startViewer();
  } else {
    stopDrive();
  }
}
function display(s) {
  state = s;
  updatePanel(s);
  updateMotors(s);
  if (s.time < prevTime) historyQ.length = 0;
  if (prevTime === 0 || s.time !== prevTime)
    historyQ.push({ time: s.time, target: s.target, joints: s.joints });
  prevTime = s.time;
  while (historyQ.length > 240 || (historyQ.length && s.time - historyQ[0].time > 6)) historyQ.shift();
  write('mode', modes[s.mode] || s.mode);
  write('simtime', fmt(s.time, 2) + ' s');
  write('gap', fmt(s.gap));
  write('demo', s.mode === 'demo' ? '시연 중지 □' : '자동 시연 ▷');
  $('demo').dataset.op = s.mode === 'demo' ? 'hold' : 'demo';
  const paused = s.mode === 'pause';
  if (paused && (drive || stickPointer !== null)) stopDrive();
  $('pause').querySelector('span').textContent = paused ? '재생' : '일시정지';
  $('pause')
    .querySelector('path')
    .setAttribute('d', paused ? 'M7 4l12 8-12 8z' : 'M8 5v14M16 5v14');
  s.tcp.forEach((v, i) => write('xyz'[i], fmt(v * 1000)));
  const bad = s.goal != null && (s.residual > 0.004 || s.angle > 1);
  write(
    'error',
    s.distance === null
      ? '월드 좌표'
      : (bad ? '도달 한계 · ' : '오차 ') + fmt(1000 * s.distance, 2) + ' mm',
  );
  $('error').classList.toggle('warn', bad);
  $('goalrow').hidden = !s.goal;
  if (s.goal) write('goal', s.goal.map((v) => fmt(1000 * v)).join('  '));
  rows.forEach((r, i) => {
    const current = s.joints[i] * rad,
      target = s.target[i] * rad;
    [target, current, target - current].forEach((v, k) => {
      const out = fmt(v, k === 2 ? 2 : 1);
      if (r.cells[k + 1].textContent !== out) r.cells[k + 1].textContent = out;
    });
    r.title = '목표 − 현재 · ' + config.parts[i].axis + ' 회전';
  });
  write('ncon', String(s.contacts.length));
  write('roll', fmt(s.rpy[0]) + '°');
  write('pitch', fmt(s.rpy[1]) + '°');
  const warnings = s.warnings.reduce((a, b) => a + b, 0);
  write('warnings', String(warnings));
  $('warnings').classList.toggle('warn', warnings > 0);
  write(
    'tracks',
    s.joints
      .slice(11)
      .map((v) => fmt(v, 2))
      .join(' / '),
  );
  write(
    'base',
    s.q
      .slice(0, 3)
      .map((v) => fmt(v, 3))
      .join('  '),
  );
  write('seq', s.seq < 0 ? '대기' : String(s.seq));
  write('contactsrc', s.contact_pts ? 'MuJoCo 실시간' : '수신 자세로 재계산');
  write(
    'pairs',
    Array.from(
      new Set(s.contacts.map((pair) => pair.map((x) => x.replace(/^col_|_0$/g, '')).join(' ↔ '))),
    ).join(' · '),
  );
  plot();
}
function connect() {
  ws = new WebSocket('ws://' + location.host + '/ws');
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.config) {
      configure(msg);
      return;
    }
    connection(msg.online, msg.error);
    if (msg.online) display(msg);
  };
  ws.onclose = () => {
    connection(false);
    setTimeout(connect, 1250);
  };
}

let canOrbit = false,
  orbit = null,
  homeEye = null,
  camDrag = null,
  sendFrame = 0;
let videoSocket = null,
  dimensions = null,
  nativeDrag = null,
  anim = false;
const film = $('film'),
  screenCanvas = $('picture'),
  ctx = screenCanvas.getContext('2d', { alpha: false });
const editing = { front: 0, rear: 0 },
  keys = new Set();
function resize() {
  if (!dimensions) return;
  const w = $('view').clientWidth,
    h = $('view').clientHeight;
  const k = Math.min(w / dimensions.w, h / dimensions.h);
  film.style.width = Math.floor(k * dimensions.w) + 'px';
  film.style.height = Math.floor(k * dimensions.h) + 'px';
}
new ResizeObserver(resize).observe($('view'));
function paint(img, m) {
  if (!showImage) return;
  if (screenCanvas.width !== m.w || screenCanvas.height !== m.h) {
    screenCanvas.width = m.w;
    screenCanvas.height = m.h;
  }
  ctx.drawImage(img, 0, 0, m.w, m.h);
  if (m.orbit && (!orbit || orbit.course !== m.course)) {
    homeEye = [m.az, m.el, m.dist, ...m.offset];
    orbit = { course: m.course, eye: [...homeEye] };
    camDrag = null;
    if (chosen >= 0 || dots) moveCamera();
  }
  if (m.model && config && (config.ng !== m.model.ng || config.neq !== m.model.neq)) {
    Object.assign(config, m.model);
    engine();
  }
  dimensions = m;
  resize();
  film.style.display = 'block';
  $('wait').hidden = true;
  const [x, y] = m.center;
  $('handle').hidden = x < 0 || x > m.w || y < 0 || y > m.h;
  $('handle').style.left = (x * 100) / m.w + '%';
  $('handle').style.top = (y * 100) / m.h + '%';
  write('imgstat', m.orbit ? '드래그 회전 · 휠 확대 · 우클릭 이동' : 'Ubuntu · 실시간');
}
function stopViewer() {
  ++viewRequest;
  if (videoSocket) {
    videoSocket.onclose = null;
    videoSocket.close();
    videoSocket = null;
  }
}
function startViewer() {
  stopViewer();
  if (!showImage || !online || document.hidden) return;
  const id = viewRequest;
  let current = null, sequence = 0, painted = 0;
  const socket = new WebSocket('ws://' + location.host + '/video');
  videoSocket = socket;
  socket.binaryType = 'arraybuffer';
  socket.onmessage = async (e) => {
    if (id !== viewRequest) return;
    if (typeof e.data === 'string') {
      const first = !current;
      current = JSON.parse(e.data);
      if (first && orbit?.course === current.course) moveCamera();
      return;
    }
    if (!current) return;
    const m = current, index = ++sequence;
    try {
      const bitmap = await createImageBitmap(new Blob([e.data], { type: 'image/jpeg' }));
      if (id === viewRequest && index > painted) {
        paint(bitmap, m);
        painted = index;
      }
      bitmap.close();
    } catch {
      socket.close();
    } finally {
      if (socket.readyState === 1) socket.send('+');
    }
  };
  socket.onclose = () => {
    if (id !== viewRequest) return;
    stopDrive();
    write('imgstat', '카메라 재연결 중');
    setTimeout(() => {
      if (id === viewRequest) startViewer();
    }, 1000);
  };
}
function view(native) {
  showImage = native;
  $('view').hidden = !native;
  $('viz').hidden = native;
  $('cams').hidden = native && !canOrbit;
  $('imgstat').hidden = !native;
  for (const id of ['simple', 'native']) {
    const active = native === (id === 'native');
    $(id).classList.toggle('active', active);
    $(id).setAttribute('aria-pressed', String(active));
  }
  if (native) {
    startViewer();
    $('viz').removeAttribute('src');
  } else {
    stopViewer();
    if (!$('viz').getAttribute('src')) $('viz').src = $('viz').dataset.url;
  }
}
function pointer(e, m) {
  const rect = film.getBoundingClientRect();
  return [((e.clientX - rect.x) * m.w) / rect.width, ((e.clientY - rect.y) * m.h) / rect.height];
}
function hit(e) {
  const m = dimensions;
  if (!m || m.visible === false) return null;
  const [x, y] = pointer(e, m),
    r = (15 * m.w) / film.clientWidth;
  if (Math.hypot(x - m.center[0], y - m.center[1]) < Math.max(r, 0.027 / m.scale)) return '/grab';
  for (const [k, pts] of m.points.entries()) {
    const xs = pts.map((p) => p[0]),
      ys = pts.map((p) => p[1]);
    if (
      x >= Math.min(...xs) - r * 0.45 &&
      x <= Math.max(...xs) + r * 0.45 &&
      y >= Math.min(...ys) - r * 0.45 &&
      y <= Math.max(...ys) + r * 0.45
    )
      return k ? '/drok/jaw_b/finger_b' : '/drok/jaw_a/finger_a';
  }
  return null;
}
function motion(e, phase) {
  if (!nativeDrag || e.pointerId !== nativeDrag.id) return;
  const { m, name, origin } = nativeDrag,
    [x, y] = pointer(e, m);
  const b = m.tcp.map(
    (v, i) => v + m.scale * ((x - origin[0]) * m.right[i] - (y - origin[1]) * m.up[i]),
  );
  send({ op: 'drag', phase, name, a: m.tcp, b });
  nativeDrag.last = performance.now();
}
function moveCamera() {
  if (sendFrame) return;
  sendFrame = requestAnimationFrame(() => {
    sendFrame = 0;
    if (orbit && videoSocket?.readyState === 1 && showImage && canOrbit) {
      videoSocket.send(JSON.stringify({ ...orbit, axis: chosen, contacts: dots }));
    }
  });
}
const clamp = (x, lo, hi) => Math.max(lo, Math.min(x, hi));
function setView(name) {
  if (!showImage) {
    send({ op: 'camera', name });
    return;
  }
  const m = dimensions;
  if (!m?.orbit || nativeDrag) return;
  const center = [0.1, 0, 0.245];
  if (name === '전체') {
    orbit = { course: m.course, eye: [...homeEye] };
    moveCamera();
    return;
  }
  const eye =
    name === '측면'
      ? [90, -8, 2.26, ...center]
      : name === '상단'
        ? [90, -89.9, 2.3, ...center]
        : [m.az, Math.min(-10, m.el), 0.67, ...m.tcp.map((v, i) => v - m.base[i])];
  orbit = { course: m.course, eye };
  moveCamera();
}
function startCamera(e) {
  if (!dimensions?.orbit || !orbit) return;
  const pan = e.button !== 0 || e.shiftKey;
  camDrag = {
    id: e.pointerId,
    x: e.clientX,
    y: e.clientY,
    eye: [...orbit.eye],
    pan,
    right: dimensions.right,
    up: dimensions.up,
  };
  film.style.cursor = pan ? 'move' : 'grabbing';
  $('view').setPointerCapture(e.pointerId);
}
function cameraMotion(e) {
  if (!camDrag || e.pointerId !== camDrag.id || !orbit) return;
  const { x, y, eye, pan, right, up } = camDrag,
    dx = e.clientX - x,
    dy = e.clientY - y;
  const h = film.clientHeight;
  if (pan) {
    const a = (eye[2] * 2 * Math.tan(Math.PI / 10)) / h;
    for (let i = 0; i < 3; i++)
      orbit.eye[3 + i] = clamp(eye[3 + i] + a * (-dx * right[i] + dy * up[i]), -15, 15);
  } else {
    orbit.eye[0] = eye[0] - (dx * 186) / h;
    orbit.eye[1] = clamp(eye[1] - (dy * 155) / h, -89.9, 65);
  }
  moveCamera();
}
const viewport = $('view');
viewport.oncontextmenu = (e) => e.preventDefault();
viewport.onpointerdown = (e) => {
  if (!online || nativeDrag || camDrag || !dimensions || e.button > 2) return;
  const name = e.button === 0 && !e.shiftKey && film.contains(e.target) && hit(e);
  e.preventDefault();
  if (!name) {
    startCamera(e);
    return;
  }
  nativeDrag = { id: e.pointerId, m: dimensions, name, origin: pointer(e, dimensions) };
  film.setPointerCapture(e.pointerId);
  film.classList.add('grab');
  film.style.cursor = 'grabbing';
  motion(e, 'start');
};
viewport.onpointermove = (e) => {
  if (camDrag) {
    cameraMotion(e);
    return;
  }
  if (!nativeDrag) {
    film.style.cursor = hit(e) ? 'grab' : canOrbit ? 'grab' : 'default';
    film.classList.toggle('near', !!hit(e));
    return;
  }
  if (performance.now() - nativeDrag.last > 35) motion(e, 'update');
};
viewport.onpointerup =
  viewport.onpointercancel =
  viewport.onlostpointercapture =
    (e) => {
      if (camDrag?.id === e.pointerId) {
        if (e.type === 'pointerup') cameraMotion(e);
        camDrag = null;
        film.style.cursor = 'grab';
        return;
      }
      if (!nativeDrag || nativeDrag.id !== e.pointerId) return;
      motion(e, 'end');
      nativeDrag = null;
      film.classList.remove('grab');
      film.style.cursor = 'grab';
    };
viewport.addEventListener(
  'wheel',
  (e) => {
    if (!orbit || nativeDrag || camDrag || !online) return;
    e.preventDefault();
    const delta = e.deltaY * (e.deltaMode === 1 ? 18 : e.deltaMode === 2 ? film.clientHeight : 1);
    orbit.eye[2] = clamp(
      orbit.eye[2] * Math.exp(clamp(delta * (e.ctrlKey ? 0.009 : 0.00165), -0.7, 0.7)),
      0.18,
      21,
    );
    moveCamera();
  },
  { passive: false },
);
viewport.ondblclick = (e) => {
  if (!hit(e)) setView('전체');
};
function updatePanel(s) {
  for (const [side, j] of [
    ['front', 6],
    ['rear', 8],
  ]) {
    const a = (s.joints[j] + s.joints[j + 1]) * 0.5 * rad;
    if (performance.now() > editing[side]) {
      $(side).value = Math.round((s.target[j] + s.target[j + 1]) * 0.5 * rad);
      write(side + 'Value', fmt(a) + '°');
    }
  }
  const speed = 0.5 * (s.joints[11] + s.joints[12]) * 0.0974;
  write(
    'speed',
    Math.abs(speed) > 0.008
      ? fmt(speed, 2) + ' m/s'
      : Math.abs(s.joints[11] - s.joints[12]) > 0.3
        ? '회전 중'
        : '정지',
  );
  document
    .querySelectorAll('[data-course]')
    .forEach((b) => b.classList.toggle('active', s.course === b.dataset.course));
}
for (const side of ['front', 'rear']) {
  let last = 0;
  function adjust(done) {
    const now = performance.now(),
      v = Number($(side).value);
    editing[side] = now + 550;
    write(side + 'Value', v + '°');
    if (now - last > 55 || done) {
      send({ op: 'flipper', side, v });
      last = now;
    }
  }
  $(side).oninput = () => adjust(false);
  $(side).onchange = () => adjust(true);
}
const stick = $('stick'),
  thumb = $('thumb');
function stopDrive(release = true) {
  if (release && stickPointer !== null) {
    if (stick.hasPointerCapture(stickPointer)) stick.releasePointerCapture(stickPointer);
    stickPointer = null;
  }
  keys.clear();
  if (drive) send({ op: 'stop' });
  clearInterval(driveTimer);
  driveTimer = null;
  drive = null;
  stick.classList.remove('moving');
  thumb.style.left = thumb.style.top = '50%';
}
function steer(x, y) {
  if (!online || state?.mode === 'pause') return;
  const mag = Math.hypot(x, y),
    div = Math.max(mag, 1);
  if (mag < 0.09) {
    stopDrive(false);
    return;
  }
  x /= div;
  y /= div;
  drive = { op: 'stick', x: +x.toFixed(3), y: +y.toFixed(3) };
  stick.classList.add('moving');
  thumb.style.left = 50 + 33 * x + '%';
  thumb.style.top = 50 - 33 * y + '%';
  if (!driveTimer || !anim) {
    send(drive);
    anim = true;
    setTimeout(() => {
      anim = false;
    }, 52);
  }
  clearInterval(driveTimer);
  driveTimer = setInterval(() => {
    if (drive) send(drive);
  }, 145);
}
function dragStick(e) {
  const r = stick.getBoundingClientRect();
  steer(
    (e.clientX - r.left - r.width * 0.5) / (0.34 * r.width),
    (r.top + r.height * 0.5 - e.clientY) / (0.34 * r.height),
  );
}
stick.onpointerdown = (e) => {
  if (e.isPrimary && e.button === 0 && online && state?.mode !== 'pause') {
    stickPointer = e.pointerId;
    stick.setPointerCapture(e.pointerId);
    dragStick(e);
  }
};
stick.onpointermove = (e) => {
  if (e.pointerId === stickPointer && stick.hasPointerCapture(e.pointerId)) dragStick(e);
};
stick.onpointerup = stick.onlostpointercapture = stick.onpointercancel = (e) => {
  if (e.pointerId === stickPointer) stopDrive();
};
function keyboard(e) {
  if (
    !online ||
    state?.mode === 'pause' ||
    stickPointer !== null ||
    !['KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(e.code) ||
    (e.type === 'keydown' && (e.repeat || e.ctrlKey || e.metaKey || e.altKey)) ||
    (e.type === 'keyup' && !keys.has(e.code))
  )
    return;
  e.preventDefault();
  if (e.type === 'keydown') keys.add(e.code);
  else keys.delete(e.code);
  steer(
    Number(keys.has('KeyD')) - Number(keys.has('KeyA')),
    Number(keys.has('KeyW')) - Number(keys.has('KeyS')),
  );
}
window.addEventListener('keydown', keyboard);
window.addEventListener('keyup', keyboard);
window.addEventListener('blur', () => stopDrive());
window.addEventListener('pagehide', () => stopDrive());
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopDrive();
    stopViewer();
  } else if (showImage) startViewer();
});
document.querySelectorAll('[data-op]').forEach(
  (b) =>
    (b.onclick = () => {
      stopDrive();
      send({ op: b.dataset.op });
    }),
);
document.querySelectorAll('[data-course]').forEach(
  (b) =>
    (b.onclick = () => {
      stopDrive();
      send({ op: b.dataset.course });
    }),
);
document.querySelectorAll('[data-cam]').forEach((b) => (b.onclick = () => setView(b.dataset.cam)));
$('native').onclick = () => view(true);
$('simple').onclick = () => view(false);
$('dots').onclick = () => {
  dots = !dots;
  $('dots').setAttribute('aria-pressed', String(dots));
  write('dots', dots ? '접촉점 숨기기' : '접촉점 표시');
  if (showImage && !canOrbit) view(false);
  annotate();
};
let selectedMotor = 1;
function selectMotor(i) {
  selectedMotor = i;
  const motor = config.motors[i], spec = config.ratings[motor.model];
  const rack = motor.actuator === 'jaw_open_m';
  for (const row of $('motors').rows) {
    const active = row.sectionRowIndex === i;
    row.classList.toggle('selected', active);
    row.querySelector('button').setAttribute('aria-pressed', String(active));
  }
  write('motorTitle', motor.id + '  ' + motor.name + ' · ' + motor.model + ' ' + spec.version);
  $('motorSource').href = spec.url;
  $('peakSource').hidden = !spec.sheet;
  if (spec.sheet) $('peakSource').href = spec.sheet;
  else $('peakSource').removeAttribute('href');
  write('motorSpecs', spec.volts + ' V · ' + spec.watts + ' W · ' + spec.grams +
    ' g · 내부 감속 ' + spec.reduction + '∶1 · 정격 ' + spec.rpm + ' rpm');
  const output = rack ? '피니언 반경 ' + fmt(1000 / motor.ratio, 2) + ' mm'
    : motor.ratio === 2 ? '기어 18 → 36치'
    : motor.efficiency === 1 ? '직결' : '풀리 22 → 22치';
  write('transmission', output + ' · 외부 효율 ' + Math.round(100 * motor.efficiency) +
    '% · ' + (motor.count === 2 ? '2대 균등 분담' : '단독 구동') + ' 가정');
  write('axisLimit', (rack ? '랙 합계 제한 ' : '축 합산 피크 ') + motor.limit +
    (rack ? ' N' : ' N·m') + ' · 무부하 ' + spec.free_rpm + ' rpm' +
    (motor.model === 'X4-36' ? '' : ' 추정'));
}
function buildMotors() {
  const body = $('motors');
  body.replaceChildren();
  config.motors.forEach((motor, i) => {
    const row = body.insertRow(), spec = config.ratings[motor.model];
    const btn = document.createElement('button');
    btn.textContent = motor.name;
    btn.title = motor.id + ' · ' + motor.model + ' ' + spec.version;
    const code = document.createElement('small');
    code.textContent = motor.model;
    btn.append(code);
    row.insertCell().append(btn);
    for (let j = 0; j < 3; ++j) row.insertCell().textContent = '—';
    row.insertCell().textContent = spec.rated + ' / ' + spec.peak;
    row.onclick = () => selectMotor(i);
  });
  selectMotor(selectedMotor);
}
function updateMotors(s) {
  if (!s?.motors || $('diagnostics').hidden || $('motorInfo').hidden) return;
  const { torque_nm, speed_rpm, limit_nm } = s.motors;
  let over = 0;
  config.motors.forEach((motor, i) => {
    const row = $('motors').rows[i], spec = config.ratings[motor.model];
    const values = [fmt(speed_rpm[i], 1), fmt(torque_nm[i], 3), fmt(limit_nm[i], 2)];
    values.forEach((v, j) => {
      if (row.cells[j + 1].textContent !== v) row.cells[j + 1].textContent = v;
    });
    const high = Math.abs(torque_nm[i]) > spec.rated;
    row.classList.toggle('above', high);
    if (high) over++;
  });
  write('motorStatus', 'N·m  ·  정격 초과 ' + over + '대');
  $('motorStatus').classList.toggle('warn', over > 0);
}
function physicsTab(motors) {
  $('diagnostics').classList.toggle('motor-view', motors);
  $('jointInfo').hidden = motors;
  $('motorInfo').hidden = !motors;
  for (const id of ['jointTab', 'motorTab']) {
    const active = (id === 'motorTab') === motors;
    $(id).classList.toggle('active', active);
    $(id).setAttribute('aria-pressed', String(active));
  }
  $('diagnostics').scrollTop = 0;
  updateMotors(state);
}
$('motorTab').onclick = () => physicsTab(true);
$('jointTab').onclick = () => physicsTab(false);
$('info').onclick = () => {
  $('diagnostics').hidden = !$('diagnostics').hidden;
  $('info').setAttribute('aria-expanded', String(!$('diagnostics').hidden));
  updateMotors(state);
};
$('hideInfo').onclick = () => $('info').click();
build();
connect();
